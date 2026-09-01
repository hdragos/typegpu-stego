// Measurement primitives shared by the benchmark: timing statistics, peak-memory
// sampling, and the linear fit that separates fixed per-call overhead from
// marginal per-byte cost. Kept in one place so every case is measured identically.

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
 * Bytes allocated while `operation` runs.
 *
 * Measured as the growth in `arrayBuffers`, which is where this library's memory
 * actually lives: `Uint8ClampedArray`, `Uint32Array` and friends keep their backing
 * stores outside the JS heap, so `heapUsed` barely moves however many buffers a
 * call copies. A 64 MiB churn of typed arrays shows up as 0.01 MiB of `heapUsed`
 * and 64 MiB of `arrayBuffers`.
 *
 * A plain before/after delta is enough, and is deliberately preferred to sampling
 * on a timer. Backing stores are not reclaimed until garbage collection, so an
 * intermediate buffer that was allocated and dropped is still counted when the call
 * returns — including inside a *synchronous* operation, where no timer could ever
 * have fired. That blind spot is why the CPU codec, whose inner loop never yields,
 * was previously unmeasurable.
 *
 * `heapUsed` is kept alongside it because boxed `number[]` intermediates do live on
 * the JS heap, and those are worth seeing separately.
 *
 * The one case this misses is a collection running mid-operation, which would
 * undercount; `collectionRan` reports when that is known to have happened.
 */
export async function measureAllocation(operation) {
  globalThis.gc?.();
  const before = process.memoryUsage();
  await operation();
  const after = process.memoryUsage();

  const arrayBufferBytes = after.arrayBuffers - before.arrayBuffers;
  return {
    // Typed-array backing stores: the bulk of what this library allocates.
    arrayBufferBytes: Math.max(0, arrayBufferBytes),
    // Boxed JS objects, e.g. a `number[]` materialised from a readback.
    heapBytes: Math.max(0, after.heapUsed - before.heapUsed),
    collectionRan: arrayBufferBytes < 0,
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
