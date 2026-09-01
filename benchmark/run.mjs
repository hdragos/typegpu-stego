// Benchmark runner: measures the CPU and GPU backends across a sweep of carrier
// sizes and codec options, and writes a JSON result file plus a Markdown report.
//
//   pnpm benchmark                 # quick profile
//   pnpm benchmark -- --profile full --out benchmark/results/full.json
//
// Run through the package script rather than `node` directly: it builds first (the
// kernels need their compiled metadata) and passes --expose-gc, without which the
// memory figures are much noisier.

import { mkdirSync, writeFileSync, readFileSync } from 'node:fs';
import { dirname } from 'node:path';
import { createLsbCodec, LsbCodec } from '../dist/index.js';
import { getDawnDevice, releaseDawnDevice, formatIdentity } from './device.mjs';
import { buildCases, makeCarrierImage, makePayload } from './cases.mjs';
import { timeInterleaved, measureAllocation, fitCost, crossoverBytes } from './measure.mjs';
import { renderMarkdown } from './report.mjs';

/** Bumped whenever the result shape changes, so a comparison can refuse stale files. */
const SCHEMA_VERSION = 1;

function parseArguments(argv) {
  const options = { profile: 'quick', out: null };
  for (let index = 0; index < argv.length; index++) {
    if (argv[index] === '--profile') options.profile = argv[++index];
    else if (argv[index] === '--out') options.out = argv[++index];
  }
  options.out ??= `benchmark/results/${options.profile}.json`;
  return options;
}

function installedVersion(packageName) {
  try {
    const path = new URL(`../node_modules/${packageName}/package.json`, import.meta.url);
    return JSON.parse(readFileSync(path, 'utf8')).version;
  } catch {
    return 'unknown';
  }
}

/**
 * Everything needed to decide whether two result files may be compared at all.
 * A number measured on different hardware, or against a different Dawn, is not a
 * regression — it is a different experiment.
 */
function describeEnvironment(identity) {
  return {
    adapter: identity,
    adapterSummary: formatIdentity(identity),
    node: process.version,
    platform: `${process.platform}/${process.arch}`,
    packages: {
      typegpu: installedVersion('typegpu'),
      webgpu: installedVersion('webgpu'),
    },
  };
}

const equalBytes = (left, right) =>
  left.length === right.length && left.every((value, index) => value === right[index]);

/**
 * Prepare one case: the codecs, the fixtures, and the two operations to time.
 *
 * Also returns a correctness check. A fast wrong answer is worth nothing, so every
 * case verifies GPU output against the CPU reference before its timings are kept.
 */
async function prepareCase(testCase, device) {
  const options = { channelMasks: testCase.channelMasks };
  const cpuCodec = new LsbCodec(options);
  const gpuCodec = await createLsbCodec({ ...options, gpu: device, minGpuBytes: 0 });

  const carrierImage = makeCarrierImage(testCase.side, testCase.side, testCase.channels);
  const capacity = cpuCodec.capacity(carrierImage);
  const payloadBytes = Math.max(1, Math.floor(capacity * testCase.payloadFraction));
  const payload = makePayload(Math.min(payloadBytes, capacity));

  if (testCase.operation === 'encode') {
    const cpuEncoded = await cpuCodec.encode(carrierImage, payload);
    const gpuEncoded = await gpuCodec.encode(carrierImage, payload);
    return {
      payloadBytes: payload.length,
      backendChosen: gpuCodec.backendFor(carrierImage),
      correct: equalBytes(gpuEncoded.data, cpuEncoded.data),
      operations: {
        cpu: () => cpuCodec.encode(carrierImage, payload),
        gpu: () => gpuCodec.encode(carrierImage, payload),
      },
    };
  }

  const encoded = await cpuCodec.encode(carrierImage, payload);
  const cpuDecoded = await cpuCodec.decode(encoded);
  const gpuDecoded = await gpuCodec.decode(encoded);
  return {
    payloadBytes: payload.length,
    backendChosen: gpuCodec.backendFor(encoded),
    correct: equalBytes(gpuDecoded, cpuDecoded) && equalBytes(cpuDecoded, payload),
    operations: {
      cpu: () => cpuCodec.decode(encoded),
      gpu: () => gpuCodec.decode(encoded),
    },
  };
}

/**
 * Fit each backend's cost against carrier size within a group of cases that differ
 * only by size, and derive the crossover from the two fits.
 */
function summariseGroups(results) {
  const groups = new Map();
  for (const result of results) {
    const key = `${result.operation}/ch${result.channels}/slots${result.slotsPerPixel}/${result.payloadLabel}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(result);
  }

  return [...groups.entries()].map(([key, members]) => {
    const points = (backend) =>
      members.map((member) => ({
        bytes: member.carrierBytes,
        milliseconds: member.timings[backend].median,
      }));
    const cpuFit = fitCost(points('cpu'));
    const gpuFit = fitCost(points('gpu'));
    return {
      group: key,
      cases: members.length,
      cpuFit,
      gpuFit,
      crossoverBytes: crossoverBytes(cpuFit, gpuFit),
    };
  });
}

async function main() {
  const options = parseArguments(process.argv.slice(2).filter((arg) => arg !== '--'));
  const cases = buildCases(options.profile);
  const { device, identity } = await getDawnDevice();

  console.log(`adapter: ${formatIdentity(identity)}`);
  console.log(`profile: ${options.profile} (${cases.length} cases)\n`);

  const results = [];
  let failures = 0;

  for (const testCase of cases) {
    const prepared = await prepareCase(testCase, device);
    if (!prepared.correct) {
      failures++;
      console.log(`  FAIL ${testCase.id} — GPU output does not match the CPU reference`);
      continue;
    }

    const timings = await timeInterleaved(prepared.operations);
    const memory = {
      cpu: await measureAllocation(prepared.operations.cpu),
      gpu: await measureAllocation(prepared.operations.gpu),
    };

    const speedup = timings.cpu.median / timings.gpu.median;
    results.push({
      id: testCase.id,
      operation: testCase.operation,
      channels: testCase.channels,
      slotsPerPixel: testCase.slotsPerPixel,
      payloadLabel: testCase.payloadLabel,
      carrierBytes: testCase.carrierBytes,
      payloadBytes: prepared.payloadBytes,
      backendChosen: prepared.backendChosen,
      timings,
      memory,
      // Bytes allocated per byte of carrier. The metric that exposes redundant
      // copying: a backend that works in place sits near zero, one that
      // materialises intermediates climbs with every extra pass.
      memoryAmplification: {
        cpu: (memory.cpu.arrayBufferBytes + memory.cpu.heapBytes) / testCase.carrierBytes,
        gpu: (memory.gpu.arrayBufferBytes + memory.gpu.heapBytes) / testCase.carrierBytes,
      },
      speedup,
    });

    console.log(
      `  ${testCase.id.padEnd(38)} cpu ${timings.cpu.median.toFixed(2)}ms  ` +
        `gpu ${timings.gpu.median.toFixed(2)}ms  ${speedup.toFixed(2)}x`,
    );
  }

  const report = {
    schemaVersion: SCHEMA_VERSION,
    profile: options.profile,
    generatedAt: new Date().toISOString(),
    environment: describeEnvironment(identity),
    results,
    groups: summariseGroups(results),
  };

  mkdirSync(dirname(options.out), { recursive: true });
  // Two spaces and insertion-ordered keys keep the diff between two runs readable.
  writeFileSync(options.out, `${JSON.stringify(report, null, 2)}\n`);
  const markdownPath = options.out.replace(/\.json$/, '.md');
  writeFileSync(markdownPath, renderMarkdown(report));
  console.log(`\nwrote ${options.out} and ${markdownPath}`);

  if (failures > 0) {
    console.log(`${failures} case(s) failed the correctness check — timings not recorded`);
  }

  releaseDawnDevice();
  process.exitCode = failures === 0 ? 0 : 1;
}

await main();
