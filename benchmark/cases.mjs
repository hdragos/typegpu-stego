// What the benchmark runs: a list of cases, each one operation on one carrier size
// with one codec setting.

/** What a case measures: hiding a payload in a carrier, or reading it back out. */
export const Operation = Object.freeze({ ENCODE: 'encode', DECODE: 'decode' });

/** Named sets of cases, picked with `--profile`. */
export const Profile = Object.freeze({ QUICK: 'quick', FULL: 'full' });

/** How much payload a case embeds. */
const PayloadSize = Object.freeze({ TINY: 'tiny', FULL: 'full' });

/** Payload sizes, as a fraction of what the carrier can hold. */
const PAYLOAD_FRACTIONS = { [PayloadSize.TINY]: 0, [PayloadSize.FULL]: 1 };

/**
 * Two profiles. `quick` is for repeated runs, such as an agent checking whether a
 * change helped, and takes seconds. `full` covers every combination, for a release.
 *
 * Carrier sides grow by about √2, so each step doubles the carrier's size. More
 * steps pin down more precisely the size from which the GPU starts to win.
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
 * Expand a profile into individual cases.
 *
 * Each case has a stable `id`, so a run can be compared against a baseline, and a
 * `group`: the same settings without the carrier size, so all sizes of one setting
 * can be read together.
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
        const slotsPerPixel = countSlots(channelMasks);
        for (const side of profile.sides) {
          for (const payload of profile.payloads) {
            const settings = `${operation}/ch${channels}/slots${slotsPerPixel}`;
            cases.push({
              id: `${settings}/${side}x${side}/${payload}`,
              group: `${settings}/${payload}`,
              operation,
              channels,
              channelMasks,
              slotsPerPixel,
              side,
              carrierBytes: side * side * channels,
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
