// Measurement primitives shared by the benchmark: timing statistics, peak-memory
// sampling, and the linear fit that separates fixed per-call overhead from
// marginal per-byte cost. Kept in one place so every case is measured identically.

/** Sample the resident/heap footprint this often while an operation runs. */
const MEMORY_SAMPLE_INTERVAL_MS = 1;

/**
 * Median, p95, min and standard deviation of a sample set, in the input's units.
 *
 * Median rather than mean because a single garbage-collection pause skews a mean;
 * stdDev is carried so a caller can tell a real change from measurement noise.
 */
export function summarise(samples) {
  const sorted = [...samples].sort((a, b) => a - b);
  const quantile = (q) => sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))];
  const mean = sorted.reduce((total, value) => total + value, 0) / sorted.length;
  const variance = sorted.reduce((total, value) => total + (value - mean) ** 2, 0) / sorted.length;
  return {
    median: quantile(0.5),
    p95: quantile(0.95),
    min: sorted[0],
    stdDev: Math.sqrt(variance),
    samples: sorted.length,
  };
}

/**
 * Time each labelled operation, interleaving them sample by sample.
 *
 * Interleaving matters: running every CPU sample and then every GPU sample lets
 * thermal drift land entirely on the second one. Alternating cancels it.
 *
 * The first call of each operation is timed separately as `cold`, before any
 * warmup, because the first GPU call also pays shader compilation and pipeline
 * creation — averaging that into the steady-state figure would hide both.
 */
export async function timeInterleaved(operations, { warmup = 2, samples = 7 } = {}) {
  const labels = Object.keys(operations);

  const cold = {};
  for (const label of labels) {
    const started = performance.now();
    await operations[label]();
    cold[label] = performance.now() - started;
  }

  for (let round = 0; round < warmup; round++) {
    for (const label of labels) {
      await operations[label]();
    }
  }

  const timings = Object.fromEntries(labels.map((label) => [label, []]));
  for (let round = 0; round < samples; round++) {
    for (const label of labels) {
      const started = performance.now();
      await operations[label]();
      timings[label].push(performance.now() - started);
    }
  }

  return Object.fromEntries(
    labels.map((label) => [label, { coldMs: cold[label], ...summarise(timings[label]) }]),
  );
}

/**
 * Peak heap and RSS growth while `operation` runs.
 *
 * Sampled on an interval rather than read before and after: a transient
 * allocation that is collected before the operation returns is invisible to a
 * before/after delta, and transients are exactly what this is meant to catch.
 * Still approximate — the sampler only sees what it happens to catch, and the
 * numbers are far more stable when Node is run with `--expose-gc`.
 */
export async function measurePeakMemory(operation) {
  globalThis.gc?.();
  const baseline = process.memoryUsage();
  let peakHeap = baseline.heapUsed;
  let peakResident = baseline.rss;

  const sampler = setInterval(() => {
    const current = process.memoryUsage();
    peakHeap = Math.max(peakHeap, current.heapUsed);
    peakResident = Math.max(peakResident, current.rss);
  }, MEMORY_SAMPLE_INTERVAL_MS);

  try {
    await operation();
  } finally {
    clearInterval(sampler);
  }

  const after = process.memoryUsage();
  return {
    peakHeapDeltaBytes: Math.max(0, Math.max(peakHeap, after.heapUsed) - baseline.heapUsed),
    peakResidentDeltaBytes: Math.max(0, Math.max(peakResident, after.rss) - baseline.rss),
    forcedGcAvailable: typeof globalThis.gc === 'function',
  };
}

/**
 * Least-squares fit of `milliseconds = fixedMs + perByteMs * carrierBytes` across a
 * size sweep.
 *
 * This is how the fixed per-call overhead is separated from the marginal cost
 * without instrumenting the library's internals: the intercept is the overhead a
 * call pays regardless of size, the slope is the cost per byte. Needs at least two
 * distinct sizes.
 */
export function fitCost(points) {
  const distinct = new Set(points.map((point) => point.bytes));
  if (points.length < 2 || distinct.size < 2) {
    return null;
  }
  const count = points.length;
  const sumX = points.reduce((total, point) => total + point.bytes, 0);
  const sumY = points.reduce((total, point) => total + point.milliseconds, 0);
  const sumXY = points.reduce((total, point) => total + point.bytes * point.milliseconds, 0);
  const sumXX = points.reduce((total, point) => total + point.bytes * point.bytes, 0);

  const perByteMs = (count * sumXY - sumX * sumY) / (count * sumXX - sumX * sumX);
  const fixedMs = (sumY - perByteMs * sumX) / count;
  return {
    fixedMs,
    perByteMs,
    throughputMBps: perByteMs > 0 ? 1000 / (perByteMs * 1024 * 1024) : null,
  };
}

/**
 * Carrier size, in bytes, at which the GPU fit overtakes the CPU fit — the number
 * `DEFAULT_MIN_GPU_BYTES` should be set from. Null when the GPU never wins (its
 * marginal cost is no better than the CPU's).
 */
export function crossoverBytes(cpuFit, gpuFit) {
  if (!cpuFit || !gpuFit) {
    return null;
  }
  const marginalGain = cpuFit.perByteMs - gpuFit.perByteMs;
  if (marginalGain <= 0) {
    return null;
  }
  const bytes = (gpuFit.fixedMs - cpuFit.fixedMs) / marginalGain;
  return bytes > 0 ? Math.round(bytes) : 0;
}
