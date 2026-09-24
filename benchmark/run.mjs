// Benchmark runner: measures the CPU and GPU backends across a sweep of carrier
// sizes and codec options, and writes a JSON result file plus a Markdown report.
//
//   pnpm benchmark                 # quick profile
//   pnpm benchmark -- --profile full --out benchmark/results/full.json
//
// Run through the package script rather than `node` directly: it builds first (the
// kernels need their compiled metadata) and passes --expose-gc, which the memory
// measurement needs.

import { mkdirSync, writeFileSync, readFileSync } from 'node:fs';
import { dirname } from 'node:path';
import { createLsbCodec, LsbCodec, Backend } from '../dist/index.js';
import { getDawnDevice, releaseDawnDevice, formatIdentity } from './device.mjs';
import { buildCases, makeCarrierImage, makePayload, Operation, Profile } from './cases.mjs';
import {
  timeInterleaved,
  timeOnce,
  measureAllocation,
  fitCost,
  crossoverBytes,
} from './measure.mjs';
import { renderMarkdown } from './report.mjs';

/** Bumped whenever the result shape changes, so a comparison can refuse stale files. */
const SCHEMA_VERSION = 2;

/** Why a case was left out of the timings. Recorded in the result file. */
const FailureReason = Object.freeze({
  FELL_BACK_TO_CPU: 'the GPU codec fell back to the CPU',
  GPU_MISMATCH: 'GPU output differs from the CPU reference',
  CPU_MISMATCH: 'the CPU reference does not round-trip the payload',
});

function parseArguments(argv) {
  const options = { profile: Profile.QUICK, out: null };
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
 * Prepare one case: the codecs, the fixtures, and the two calls to time.
 *
 * The case is checked before anything is timed, because a fast wrong answer is worth
 * nothing: the GPU output must match the CPU reference byte for byte. When it
 * doesn't, `failure` says why and the case is left out of the timings.
 */
async function prepareCase(testCase, device) {
  const options = { channelMasks: testCase.channelMasks };
  const cpuCodec = new LsbCodec(options);
  const gpuCodec = await createLsbCodec({ ...options, gpu: device, minGpuBytes: 0 });

  const carrierImage = makeCarrierImage(testCase.side, testCase.side, testCase.channels);
  const capacity = cpuCodec.capacity(carrierImage);
  const payloadBytes = Math.max(1, Math.floor(capacity * testCase.payloadFraction));
  const payload = makePayload(Math.min(payloadBytes, capacity));

  // A codec that fell back hands back the CPU's own bytes, so the byte check below
  // could never catch it, and its timings would be reported as the GPU's.
  if (gpuCodec.backendFor(carrierImage) !== Backend.GPU) {
    return { failure: FailureReason.FELL_BACK_TO_CPU };
  }

  switch (testCase.operation) {
    case Operation.ENCODE: {
      const expected = await cpuCodec.encode(carrierImage, payload);
      const firstGpuCall = await timeOnce(() => gpuCodec.encode(carrierImage, payload));
      let failure;
      if (!equalBytes(firstGpuCall.result.data, expected.data)) {
        failure = FailureReason.GPU_MISMATCH;
      }
      return {
        payloadBytes: payload.length,
        firstGpuCallMs: firstGpuCall.milliseconds,
        failure,
        calls: {
          [Backend.CPU]: () => cpuCodec.encode(carrierImage, payload),
          [Backend.GPU]: () => gpuCodec.encode(carrierImage, payload),
        },
      };
    }
    case Operation.DECODE: {
      const encoded = await cpuCodec.encode(carrierImage, payload);
      const expected = await cpuCodec.decode(encoded);
      const firstGpuCall = await timeOnce(() => gpuCodec.decode(encoded));
      let failure;
      if (!equalBytes(expected, payload)) {
        failure = FailureReason.CPU_MISMATCH;
      } else if (!equalBytes(firstGpuCall.result, expected)) {
        failure = FailureReason.GPU_MISMATCH;
      }
      return {
        payloadBytes: payload.length,
        firstGpuCallMs: firstGpuCall.milliseconds,
        failure,
        calls: {
          [Backend.CPU]: () => cpuCodec.decode(encoded),
          [Backend.GPU]: () => gpuCodec.decode(encoded),
        },
      };
    }
    default:
      throw new Error(`Unknown operation "${testCase.operation}"`);
  }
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
    const cpuFit = fitCost(points(Backend.CPU));
    const gpuFit = fitCost(points(Backend.GPU));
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
  // Memory is measured from a settled start, which needs a forced collection.
  // Without --expose-gc the figures would be wrong, so refuse to write them.
  if (typeof globalThis.gc !== 'function') {
    throw new Error('Run through `pnpm benchmark`: measuring memory needs --expose-gc.');
  }

  const options = parseArguments(process.argv.slice(2).filter((arg) => arg !== '--'));
  const cases = buildCases(options.profile);
  const { device, identity } = await getDawnDevice();

  console.log(`adapter: ${formatIdentity(identity)}`);
  console.log(`profile: ${options.profile} (${cases.length} cases)\n`);

  const results = [];
  const failures = [];
  const coldStartMs = {};

  for (const testCase of cases) {
    const prepared = await prepareCase(testCase, device);

    // Only the first GPU call of each operation in the process pays shader
    // compilation and pipeline creation; Dawn reuses both after that, even for a new
    // codec. The first case of each operation makes that call while being checked.
    if (prepared.firstGpuCallMs !== undefined) {
      coldStartMs[testCase.operation] ??= prepared.firstGpuCallMs;
    }

    if (prepared.failure) {
      failures.push({ id: testCase.id, reason: prepared.failure });
      console.log(`  FAIL ${testCase.id} — ${prepared.failure}`);
      continue;
    }

    const timings = await timeInterleaved(prepared.calls);
    const memory = {
      [Backend.CPU]: await measureAllocation(prepared.calls[Backend.CPU]),
      [Backend.GPU]: await measureAllocation(prepared.calls[Backend.GPU]),
    };

    const speedup = timings[Backend.CPU].median / timings[Backend.GPU].median;
    results.push({
      id: testCase.id,
      operation: testCase.operation,
      channels: testCase.channels,
      slotsPerPixel: testCase.slotsPerPixel,
      payloadLabel: testCase.payloadLabel,
      carrierBytes: testCase.carrierBytes,
      payloadBytes: prepared.payloadBytes,
      timings,
      memory,
      // Bytes allocated per byte of carrier, roughly how many copies of the image a
      // call makes. Encode never mutates its input, so about 1.0 is its floor.
      memoryAmplification: {
        [Backend.CPU]: memory[Backend.CPU].totalBytes.median / testCase.carrierBytes,
        [Backend.GPU]: memory[Backend.GPU].totalBytes.median / testCase.carrierBytes,
      },
      speedup,
    });

    console.log(
      `  ${testCase.id.padEnd(38)} cpu ${timings[Backend.CPU].median.toFixed(2)}ms  ` +
        `gpu ${timings[Backend.GPU].median.toFixed(2)}ms  ${speedup.toFixed(2)}x`,
    );
  }

  const report = {
    schemaVersion: SCHEMA_VERSION,
    profile: options.profile,
    generatedAt: new Date().toISOString(),
    environment: describeEnvironment(identity),
    coldStartMs,
    failures,
    results,
    groups: summariseGroups(results),
  };

  mkdirSync(dirname(options.out), { recursive: true });
  // Two spaces and insertion-ordered keys keep the diff between two runs readable.
  writeFileSync(options.out, `${JSON.stringify(report, null, 2)}\n`);
  const markdownPath = options.out.replace(/\.json$/, '.md');
  writeFileSync(markdownPath, renderMarkdown(report));
  console.log(`\nwrote ${options.out} and ${markdownPath}`);

  if (failures.length > 0) {
    console.log(`${failures.length} case(s) failed the correctness check and were not timed`);
  }

  releaseDawnDevice();
  process.exitCode = failures.length === 0 ? 0 : 1;
}

await main();
