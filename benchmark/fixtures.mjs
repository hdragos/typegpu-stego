// The fixed inputs every benchmark and verification run uses. The bytes never
// change, so two runs on any machine measure exactly the same work.

import { createPixelBuffer } from '../dist/index.js';

/** A carrier image with fixed, non-uniform content. */
export function makeCarrierImage(width, height, channels) {
  const data = new Uint8ClampedArray(width * height * channels);
  for (let index = 0; index < data.length; index++) {
    data[index] = (index * 37 + 11) & 0xff;
  }
  return createPixelBuffer(data, width, height, channels);
}

/** A payload of `length` fixed bytes. */
export function makePayload(length) {
  const payload = new Uint8Array(length);
  for (let index = 0; index < length; index++) {
    payload[index] = (index * 13 + 7) & 0xff;
  }
  return payload;
}

/** Whether two byte arrays hold exactly the same bytes. */
export const equalBytes = (left, right) =>
  left.length === right.length && left.every((value, index) => value === right[index]);
