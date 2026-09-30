// The maths on measured numbers: summarising samples, reading off where the GPU
// starts to win, and judging a run against a baseline. Pure functions that never
// touch the GPU, so each rule can be checked on its own.

import { CodecBackend } from '../dist/index.js';

// ---------------------------------------------------------------------------
// Summaries
// ---------------------------------------------------------------------------

/**
 * Median and standard deviation of a set of samples, in the samples' own units.
 *
 * Median rather than mean, because one garbage-collection pause skews a mean. The
 * standard deviation is kept so a comparison can tell a real change from noise.
 */
export function summarise(samples) {
  const sorted = [...samples].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  const median =
    sorted.length % 2 === 1 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
  const mean = sorted.reduce((total, value) => total + value, 0) / sorted.length;
  const variance = sorted.reduce((total, value) => total + (value - mean) ** 2, 0) / sorted.length;
  return { median, stdDev: Math.sqrt(variance), samples: sorted.length };
}

/** How many times faster the GPU ran than the CPU in one result; below 1, slower. */
export function speedup(result) {
  return result.speed[CodecBackend.CPU].median / result.speed[CodecBackend.GPU].median;
}

// ---------------------------------------------------------------------------
// Where the GPU starts to win
// ---------------------------------------------------------------------------

/**
 * For each group of cases that differ only in carrier size: the smallest carrier from
 * which the GPU is faster at every larger measured size, or `null` when the GPU is
 * not faster even at the largest. This is the value `DEFAULT_MIN_GPU_BYTES` should
 * be set from, and it is only as precise as the step between sizes.
 */
export function findGpuFasterFrom(results) {
  const groups = new Map();
  for (const result of results) {
    if (!groups.has(result.group)) {
      groups.set(result.group, []);
    }
    groups.get(result.group).push(result);
  }

  return [...groups.entries()].map(([group, members]) => {
    const bySize = [...members].sort((a, b) => a.carrierBytes - b.carrierBytes);
    // Walk down from the largest carrier for as long as the GPU keeps winning; the
    // last size reached is where its winning run starts.
    let fromBytes = null;
    for (let index = bySize.length - 1; index >= 0 && speedup(bySize[index]) > 1; index--) {
      fromBytes = bySize[index].carrierBytes;
    }
    return { group, fromBytes };
  });
}

// ---------------------------------------------------------------------------
// Comparing a run against a baseline
// ---------------------------------------------------------------------------

/** What a comparison concludes about one metric. */
export const Verdict = Object.freeze({
  IMPROVED: 'improved',
  REGRESSED: 'regressed',
  UNCHANGED: 'unchanged',
});

/** What is compared for each backend: the two benchmarks. */
export const Metric = Object.freeze({ SPEED: 'speed', MEMORY: 'memory' });

/**
 * A change smaller than this is never called a regression, however tight the
 * measurements look. Guards against a run that happens to be unusually stable
 * reporting sub-percent jitter as a real change.
 */
const MINIMUM_MEANINGFUL_CHANGE = 0.05;

/**
 * How many standard deviations a change must clear to count. The threshold for a
 * case is derived from that case's own measured spread, so a noisy case has to
 * move further than a stable one before anything is claimed about it.
 */
const NOISE_MULTIPLIER = 2;

/** Which parts of the environment must match before two runs may be compared. */
function environmentMismatches(baseline, current) {
  const fields = {
    adapter: (run) => run.environment.adapterSummary,
    platform: (run) => run.environment.platform,
    typegpu: (run) => run.environment.packages.typegpu,
    webgpu: (run) => run.environment.packages.webgpu,
  };
  return Object.entries(fields)
    .filter(([, read]) => read(baseline) !== read(current))
    .map(([name, read]) => `${name}: ${read(baseline)} -> ${read(current)}`);
}

/** A summary with a positive, finite median and a finite spread. */
const isUsable = (summary) =>
  Number.isFinite(summary?.median) && summary.median > 0 && Number.isFinite(summary?.stdDev);

/**
 * Verdict for one metric, from the baseline's and the current run's summaries.
 * `relativeChange` is negative when the current run is faster or lighter, because
 * lower is better for every metric here.
 */
function judge(before, after) {
  const relativeChange = (after.median - before.median) / before.median;
  // Spread relative to the measurement itself, taken from whichever run is noisier:
  // the comparison is only as trustworthy as its shakier half.
  const relativeNoise = Math.max(before.stdDev / before.median, after.stdDev / after.median);
  const threshold = Math.max(MINIMUM_MEANINGFUL_CHANGE, NOISE_MULTIPLIER * relativeNoise);
  if (Math.abs(relativeChange) <= threshold) {
    return { verdict: Verdict.UNCHANGED, relativeChange };
  }
  return {
    verdict: relativeChange < 0 ? Verdict.IMPROVED : Verdict.REGRESSED,
    relativeChange,
  };
}

/**
 * Judge both benchmarks for one case, on each backend. Each is measured against its
 * own noise: speed against the spread of its timed rounds, memory against the spread
 * of its memory samples.
 */
function compareResult(baselineResult, currentResult) {
  const judgements = [];
  for (const backend of Object.values(CodecBackend)) {
    const summaries = {
      [Metric.SPEED]: [baselineResult.speed[backend], currentResult.speed[backend]],
      [Metric.MEMORY]: [
        baselineResult.memory[backend]?.totalBytes,
        currentResult.memory[backend]?.totalBytes,
      ],
    };
    for (const [metric, [before, after]] of Object.entries(summaries)) {
      // A missing or malformed number would otherwise fall through to "regressed".
      if (!isUsable(before) || !isUsable(after)) {
        throw new Error(`${currentResult.id} has no usable ${backend} ${metric} measurement`);
      }
      judgements.push({ metric: `${backend} ${metric}`, ...judge(before, after) });
    }
  }
  return judgements;
}

/**
 * Compare a run against a baseline, case by case. Throws when the two can't be
 * compared at all: a different result format, a different environment, or a
 * missing or malformed number.
 */
export function compareRuns(baseline, current) {
  if (baseline.schemaVersion !== current.schemaVersion) {
    throw new Error(
      `schema ${baseline.schemaVersion} vs ${current.schemaVersion}; regenerate the baseline`,
    );
  }
  const mismatches = environmentMismatches(baseline, current);
  if (mismatches.length > 0) {
    // A number measured on other hardware is a different experiment, not a change.
    throw new Error(`the environments differ:\n  ${mismatches.join('\n  ')}`);
  }

  const baselineIds = new Set(baseline.results.map((result) => result.id));
  const currentById = new Map(current.results.map((result) => [result.id, result]));
  const failedIds = new Set(current.failures.map((failure) => failure.id));

  const changes = [];
  let compared = 0;
  for (const baselineResult of baseline.results) {
    const currentResult = currentById.get(baselineResult.id);
    if (!currentResult) {
      continue;
    }
    compared++;
    for (const judgement of compareResult(baselineResult, currentResult)) {
      if (judgement.verdict !== Verdict.UNCHANGED) {
        changes.push({ id: baselineResult.id, ...judgement });
      }
    }
  }

  const count = (verdict) => changes.filter((change) => change.verdict === verdict).length;
  return {
    compared,
    changes,
    newIds: [...currentById.keys()].filter((id) => !baselineIds.has(id)),
    // A failed case is also absent from the results; it is reported once, as a failure.
    missingIds: [...baselineIds].filter((id) => !currentById.has(id) && !failedIds.has(id)),
    failures: current.failures,
    improvements: count(Verdict.IMPROVED),
    regressions: count(Verdict.REGRESSED),
  };
}
