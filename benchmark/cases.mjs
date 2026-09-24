// The benchmark matrix: which workloads are measured, and the deterministic
// fixtures they run against.

import { createPixelBuffer } from '../dist/index.js';

/** What a case times: hiding a payload in a carrier, or reading it back out. */
export const Operation = Object.freeze({ ENCODE: 'encode', DECODE: 'decode' });

/** Named sets of cases, picked with `--profile`. */
export const Profile = Object.freeze({ QUICK: 'quick', FULL: 'full' });

/** How much payload a case embeds. */
const PayloadSize = Object.freeze({ TINY: 'tiny', FULL: 'full' });

/** Payload sizes, as a fraction of what the carrier can hold. */
const PAYLOAD_FRACTIONS = { [PayloadSize.TINY]: 0, [PayloadSize.FULL]: 1 };

/**
 * Two profiles. `quick` is for repeated runs — an agent checking whether a change
 * helped — and stays within a few seconds. `full` sweeps the whole matrix for a
 * release and takes minutes.
 *
 * Sizes step by roughly root-2 rather than doubling. The cost fit needs several
 * points to mean anything, and three would let a single noisy measurement swing the
 * derived crossover; the intermediate sides add points where they are cheap.
 */
export const PROFILES = {
  [Profile.QUICK]: {
    operations: [Operation.ENCODE, Operation.DECODE],
    channelCounts: [4],
    channelMaskSets: [[1, 1, 1]],
    sides: [128, 181, 256, 362, 512],
    payloads: [PayloadSize.FULL],
  },
  [Profile.FULL]: {
    operations: [Operation.ENCODE, Operation.DECODE],
    channelCounts: [3, 4],
    channelMaskSets: [
      [1, 1, 1],
      [255, 255, 255],
    ],
    sides: [128, 181, 256, 362, 512, 724, 1024],
    payloads: [PayloadSize.TINY, PayloadSize.FULL],
  },
};

/** Bit-planes a mask set selects per pixel — the codec's `slotsPerPixel`. */
function countSlots(channelMasks) {
  let slots = 0;
  for (const mask of channelMasks) {
    for (let plane = 0; plane < 8; plane++) {
      if ((mask >> plane) & 1) {
        slots++;
      }
    }
  }
  return slots;
}

/**
 * A carrier with deterministic, non-uniform content. The same formula as the
 * verification fixtures: identical bytes on every run and every machine, so two
 * benchmark results are always comparable.
 */
export function makeCarrierImage(width, height, channels) {
  const data = new Uint8ClampedArray(width * height * channels);
  for (let index = 0; index < data.length; index++) {
    data[index] = (index * 37 + 11) & 0xff;
  }
  return createPixelBuffer(data, width, height, channels);
}

/** A deterministic payload of `length` bytes. */
export function makePayload(length) {
  const payload = new Uint8Array(length);
  for (let index = 0; index < length; index++) {
    payload[index] = (index * 13 + 7) & 0xff;
  }
  return payload;
}

/**
 * Expand a profile into individual cases.
 *
 * Every case carries a stable `id` so results can be diffed against a baseline
 * across runs, and the workload descriptors (`carrierBytes`, `slotsPerPixel`, ...)
 * that turn a duration into a throughput and act as invariants — if `slotsPerPixel`
 * changes for a given id, the workload changed, not just its speed.
 */
export function buildCases(profileName) {
  const profile = PROFILES[profileName];
  if (!profile) {
    throw new Error(
      `Unknown profile "${profileName}". Available: ${Object.keys(PROFILES).join(', ')}`,
    );
  }

  const cases = [];
  for (const operation of profile.operations) {
    for (const channels of profile.channelCounts) {
      for (const channelMasks of profile.channelMaskSets) {
        for (const side of profile.sides) {
          for (const payload of profile.payloads) {
            const slotsPerPixel = countSlots(channelMasks);
            const carrierBytes = side * side * channels;
            cases.push({
              id: `${operation}/ch${channels}/slots${slotsPerPixel}/${side}x${side}/${payload}`,
              operation,
              channels,
              channelMasks,
              slotsPerPixel,
              side,
              carrierBytes,
              payloadFraction: PAYLOAD_FRACTIONS[payload],
              payloadLabel: payload,
            });
          }
        }
      }
    }
  }
  return cases;
}
