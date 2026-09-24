// How the two benchmarks measure a call: speed, by timing it, and memory, by
// counting what it allocates. The maths on the resulting numbers is in analysis.mjs.

import { summarise } from './analysis.mjs';

/** Untimed rounds first, so the timed ones measure a warmed-up call. */
const WARMUP_ROUNDS = 2;

/** Timed rounds per call; the median is kept. */
const TIMED_ROUNDS = 7;

/** Settled memory measurements per call; the median is kept. */
const MEMORY_SAMPLES = 5;

/** Most collect-and-wait rounds `settleMemory` tries before giving up. */
const MAX_SETTLE_ROUNDS = 10;

const nextTick = () => new Promise((resolve) => setImmediate(resolve));

/**
 * Speed: time each labelled call, alternating between them round by round.
 *
 * Running every CPU call and then every GPU call would let a change in the machine's
 * speed (heat, background work) land entirely on the second. Alternating spreads it
 * over both.
 */
export async function measureSpeed(calls) {
  const labels = Object.keys(calls);

  for (let round = 0; round < WARMUP_ROUNDS; round++) {
    for (const label of labels) {
      await calls[label]();
    }
  }

  const milliseconds = Object.fromEntries(labels.map((label) => [label, []]));
  for (let round = 0; round < TIMED_ROUNDS; round++) {
    for (const label of labels) {
      const started = performance.now();
      await calls[label]();
      milliseconds[label].push(performance.now() - started);
    }
  }

  return Object.fromEntries(labels.map((label) => [label, summarise(milliseconds[label])]));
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
 * Memory: bytes allocated while `call` runs, measured `MEMORY_SAMPLES` times from a
 * settled start.
 *
 * Typed arrays keep their data outside the JS heap, so copying an image shows up in
 * `arrayBuffers`, not `heapUsed`; heap growth is added on top for plain `number[]`
 * intermediates. A large call usually triggers a collection partway through, which
 * trims the heap part, but the same way on every run, so the total still compares
 * cleanly. Its spread across samples is memory's own noise estimate.
 *
 * Needs Node's `--expose-gc` flag.
 */
export async function measureMemory(call) {
  const arrayBufferBytes = [];
  const heapBytes = [];
  for (let sample = 0; sample < MEMORY_SAMPLES; sample++) {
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
