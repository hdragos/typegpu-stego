// Runs the benchmarks: for every case, checks the GPU output against the CPU, then
// measures speed and memory on both, and writes a JSON result file plus a Markdown
// report. What each benchmark measures, and why, is in docs/benchmarking.md.
//
//   pnpm benchmark                     # quick profile
//   pnpm benchmark -- --profile full   # every combination
//
// Run through the package script rather than `node` directly: it builds first (the
// kernels need their compiled metadata) and passes --expose-gc, which the memory
// benchmark needs.

import { mkdirSync, writeFileSync, readFileSync } from 'node:fs';
import { dirname } from 'node:path';
import { createLsbCodec, LsbCodec, CodecBackend } from '../dist/index.js';
import { getDawnDevice, releaseDawnDevice, formatIdentity } from './device.mjs';
import { buildCases, Operation, Profile } from './cases.mjs';
import { makeCarrierImage, makePayload, equalBytes } from './fixtures.mjs';
import { measureSpeed, measureMemory } from './measure.mjs';
import { findGpuFasterFrom, speedup } from './analysis.mjs';
import { renderMarkdown } from './report.mjs';
import { scriptArguments } from './cli.mjs';

/** Bumped whenever the result shape changes, so a comparison can refuse stale files. */
const SCHEMA_VERSION = 3;

/** Why a case was left out of the measurements. Recorded in the result file. */
const FailureReason = Object.freeze({
  FELL_BACK_TO_CPU: 'the GPU codec fell back to the CPU',
  GPU_MISMATCH: 'GPU output differs from the CPU reference',
  CPU_MISMATCH: 'the CPU reference does not round-trip the payload',
});

/** The flags `pnpm benchmark` accepts, each followed by its value. */
const Flag = Object.freeze({ PROFILE: '--profile', OUT: '--out' });

function parseArguments(argv) {
  const options = { profile: Profile.QUICK, out: null };
  for (let index = 0; index < argv.length; index++) {
    if (argv[index] === Flag.PROFILE) options.profile = argv[++index];
    else if (argv[index] === Flag.OUT) options.out = argv[++index];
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

/**
 * Prepare one case: the codecs, the fixtures, and the two calls to measure.
 *
 * The case is checked before anything is measured, because a fast wrong answer is
 * worth nothing: the GPU output must match the CPU reference byte for byte. When it
 * doesn't, `failure` says why and the case is left out.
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
  // could never catch it, and its numbers would be reported as the GPU's.
  if (gpuCodec.backendFor(carrierImage) !== CodecBackend.GPU) {
    return { failure: FailureReason.FELL_BACK_TO_CPU };
  }

  switch (testCase.operation) {
    case Operation.ENCODE: {
      const expected = await cpuCodec.encode(carrierImage, payload);
      const actual = await gpuCodec.encode(carrierImage, payload);
      let failure;
      if (!equalBytes(actual.data, expected.data)) {
        failure = FailureReason.GPU_MISMATCH;
      }
      return {
        payloadBytes: payload.length,
        failure,
        calls: {
          [CodecBackend.CPU]: () => cpuCodec.encode(carrierImage, payload),
          [CodecBackend.GPU]: () => gpuCodec.encode(carrierImage, payload),
        },
      };
    }
    case Operation.DECODE: {
      const encoded = await cpuCodec.encode(carrierImage, payload);
      const expected = await cpuCodec.decode(encoded);
      const actual = await gpuCodec.decode(encoded);
      let failure;
      if (!equalBytes(expected, payload)) {
        failure = FailureReason.CPU_MISMATCH;
      } else if (!equalBytes(actual, expected)) {
        failure = FailureReason.GPU_MISMATCH;
      }
      return {
        payloadBytes: payload.length,
        failure,
        calls: {
          [CodecBackend.CPU]: () => cpuCodec.decode(encoded),
          [CodecBackend.GPU]: () => gpuCodec.decode(encoded),
        },
      };
    }
    default:
      throw new Error(`Unknown operation "${testCase.operation}"`);
  }
}

async function main() {
  // The memory benchmark collects garbage before every measurement. Without
  // --expose-gc it can't, and its figures would be wrong, so refuse to start.
  if (typeof globalThis.gc !== 'function') {
    throw new Error('Run through `pnpm benchmark`: the memory benchmark needs --expose-gc.');
  }

  const options = parseArguments(scriptArguments());
  const cases = buildCases(options.profile);
  const { device, identity } = await getDawnDevice();

  console.log(`adapter: ${formatIdentity(identity)}`);
  console.log(`profile: ${options.profile} (${cases.length} cases)\n`);

  const results = [];
  const failures = [];

  for (const testCase of cases) {
    const prepared = await prepareCase(testCase, device);
    if (prepared.failure) {
      failures.push({ id: testCase.id, reason: prepared.failure });
      console.log(`  FAIL ${testCase.id} — ${prepared.failure}`);
      continue;
    }

    const result = {
      id: testCase.id,
      group: testCase.group,
      operation: testCase.operation,
      channels: testCase.channels,
      slotsPerPixel: testCase.slotsPerPixel,
      payloadLabel: testCase.payloadLabel,
      carrierBytes: testCase.carrierBytes,
      payloadBytes: prepared.payloadBytes,
      speed: await measureSpeed(prepared.calls),
      memory: {
        [CodecBackend.CPU]: await measureMemory(prepared.calls[CodecBackend.CPU]),
        [CodecBackend.GPU]: await measureMemory(prepared.calls[CodecBackend.GPU]),
      },
    };
    results.push(result);

    console.log(
      `  ${result.id.padEnd(38)} cpu ${result.speed[CodecBackend.CPU].median.toFixed(2)}ms  ` +
        `gpu ${result.speed[CodecBackend.GPU].median.toFixed(2)}ms  ${speedup(result).toFixed(2)}x`,
    );
  }

  const resultFile = {
    schemaVersion: SCHEMA_VERSION,
    profile: options.profile,
    generatedAt: new Date().toISOString(),
    environment: describeEnvironment(identity),
    failures,
    results,
    gpuFasterFrom: findGpuFasterFrom(results),
  };

  mkdirSync(dirname(options.out), { recursive: true });
  // Two spaces and insertion-ordered keys keep the diff between two runs readable.
  writeFileSync(options.out, `${JSON.stringify(resultFile, null, 2)}\n`);
  const markdownPath = `${options.out.replace(/\.json$/, '')}.md`;
  writeFileSync(markdownPath, renderMarkdown(resultFile));
  console.log(`\nwrote ${options.out} and ${markdownPath}`);

  if (failures.length > 0) {
    console.log(`${failures.length} case(s) failed the correctness check and were not measured`);
  }

  releaseDawnDevice();
  process.exitCode = failures.length === 0 ? 0 : 1;
}

await main();
