// How the benchmark measures a call: timing statistics, bytes allocated, and the
// straight-line cost fit that splits fixed per-call overhead from per-byte cost.
// Kept in one place so every case is measured the same way.

/** Settled allocation measurements taken per call; the median is reported. */
const ALLOCATION_SAMPLES = 5;

/** Most collect-and-wait rounds `settleMemory` tries before giving up. */
const MAX_SETTLE_ROUNDS = 10;

const nextTick = () => new Promise((resolve) => setImmediate(resolve));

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

/** Run `call` once and return its result together with how long it took. */
export async function timeOnce(call) {
  const started = performance.now();
  const result = await call();
  return { result, milliseconds: performance.now() - started };
}

/**
 * Time each labelled call, interleaving them sample by sample.
 *
 * Interleaving matters: running every CPU sample and then every GPU sample lets
 * thermal drift land entirely on the second one. Alternating cancels it.
 */
export async function timeInterleaved(calls, { warmup = 2, samples = 7 } = {}) {
  const labels = Object.keys(calls);

  for (let round = 0; round < warmup; round++) {
    for (const label of labels) {
      await calls[label]();
    }
  }

  const timings = Object.fromEntries(labels.map((label) => [label, []]));
  for (let round = 0; round < samples; round++) {
    for (const label of labels) {
      const { milliseconds } = await timeOnce(calls[label]);
      timings[label].push(milliseconds);
    }
  }

  return Object.fromEntries(labels.map((label) => [label, summarise(timings[label])]));
}

/**
 * Collect garbage until `arrayBuffers` stops changing.
 *
 * `gc()` returns before typed-array memory is handed back: the drop only shows up a
 * tick later, sometimes after a second collection. Measuring from an unsettled start
 * lets that late drop cancel out part of the call's own allocations.
 */
async function settleMemory() {
  let previous = -1;
  for (let round = 0; round < MAX_SETTLE_ROUNDS; round++) {
    globalThis.gc();
    await nextTick();
    const current = process.memoryUsage().arrayBuffers;
    if (current === previous) {
      return;
    }
    previous = current;
  }
}

/**
 * Bytes allocated while `call` runs, measured `ALLOCATION_SAMPLES` times from a
 * settled start.
 *
 * Typed arrays keep their data outside the JS heap, so copying an image shows up in
 * `arrayBuffers`, not `heapUsed`; heap growth is added on top for boxed `number[]`
 * intermediates. A large call usually triggers a collection partway through, which
 * trims the heap part — but the same way on every run, so the total still compares
 * cleanly. Its spread across samples is memory's own noise estimate.
 *
 * Needs Node's `--expose-gc` flag.
 */
export async function measureAllocation(call) {
  const arrayBufferBytes = [];
  const heapBytes = [];
  for (let sample = 0; sample < ALLOCATION_SAMPLES; sample++) {
    await settleMemory();
    const before = process.memoryUsage();
    await call();
    const after = process.memoryUsage();
    arrayBufferBytes.push(after.arrayBuffers - before.arrayBuffers);
    heapBytes.push(after.heapUsed - before.heapUsed);
  }
  return {
    totalBytes: summarise(arrayBufferBytes.map((bytes, index) => bytes + heapBytes[index])),
    arrayBufferBytes: summarise(arrayBufferBytes).median,
    heapBytes: summarise(heapBytes).median,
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

  // Coefficient of determination. Reported so a crossover derived from a poor fit
  // can be distrusted rather than quoted: a straight line through scattered points
  // still produces a confident-looking intercept.
  const meanY = sumY / count;
  const residual = points.reduce(
    (total, point) => total + (point.milliseconds - (fixedMs + perByteMs * point.bytes)) ** 2,
    0,
  );
  const spread = points.reduce((total, point) => total + (point.milliseconds - meanY) ** 2, 0);

  return {
    fixedMs,
    perByteMs,
    throughputMBps: perByteMs > 0 ? 1000 / (perByteMs * 1024 * 1024) : null,
    rSquared: spread > 0 ? 1 - residual / spread : null,
    points: count,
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
