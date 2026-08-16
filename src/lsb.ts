import { assertValidPixelBuffer, EMBEDDABLE_CHANNELS, type PixelBuffer } from './pixel-buffer';
import { CapacityExceededError, MalformedStegoError, type Payload, type StegoCodec } from './codec';
import { addFraming, HEADER_SIZES, readFramedLength, Framing } from './framing';

/** Bits (and therefore bit-planes) in a byte. */
export const BITS_PER_BYTE = 8;
/** Largest valid per-channel mask: every one of the byte's bit-planes selected. */
const MAX_MASK = (1 << BITS_PER_BYTE) - 1;

/**
 * Default per-channel masks: the single least-significant bit of R, G, and B.
 * Shared by the CPU codec and the GPU backend so both default identically.
 */
export const DEFAULT_CHANNEL_MASKS: readonly number[] = [1, 1, 1];

/** Configuration for {@link LsbCodec}. Every field has a sensible default. */
export interface LsbOptions {
  /**
   * Per-channel bit-plane selection: one bitmask for each of R, G, B, in that
   * order. Within a mask, setting bit _i_ selects bit-plane _i_ of that channel
   * (0 = least-significant … 7 = most-significant).
   *
   * Examples:
   * - `[1, 1, 1]` (default) — bit 0 (the LSB) of every channel; least perceptible.
   * - `[1, 2, 3]` — bit 0 of R, bit 1 of G, bits 0 and 1 of B.
   * - `[0b11000, 0b11000, 0b11000]` — bits 3 and 4 of every channel.
   * - `[7, 0, 0]` — the three lowest bits of red only; green and blue untouched.
   *
   * Capacity is the total number of selected planes across the three channels
   * (per pixel). A mask of `0` leaves that channel entirely alone; at least one
   * plane must be selected overall. Encoding and decoding must use the same masks.
   *
   * Typed as `readonly number[]` rather than a fixed 3-tuple, and required to
   * have exactly `EMBEDDABLE_CHANNELS` entries (currently 3 — one per embeddable
   * channel), checked at construction. The runtime length check is the single
   * source of truth, so the arity stays in lockstep with `EMBEDDABLE_CHANNELS`.
   */
  readonly channelMasks?: readonly number[];
  /** How the payload is delimited in the embedded stream; see {@link Framing}. Default `Framing.FULL`. */
  readonly framing?: Framing;
}

/**
 * The slot model.
 *
 * A "slot" is one place a single payload bit can live: a (channel, bit-plane)
 * pair within a pixel — e.g. "red, bit 0" or "blue, bit 1". Which slots a pixel
 * offers is fixed by the channel masks: `[1, 2, 3]` yields four slots per pixel
 * — R/bit0, G/bit1, B/bit0, B/bit1. One slot holds exactly one bit, so the slot
 * count per pixel (`slotsPerPixel`) is also the bits-per-pixel used for capacity.
 *
 * An `EmbedPlan` is the ordered list of those slots for ONE pixel — a template
 * stamped onto every pixel in turn. `slotChannel[j]` / `slotPlane[j]` give the
 * channel (0=R, 1=G, 2=B) and bit-plane of the j-th slot. Payload bits fill the
 * global sequence pixel by pixel: all of pixel 0's slots, then pixel 1's, etc.
 *
 * Worked example — masks `[1, 2, 3]` on an RGBA image (4 bytes/pixel), giving
 * four slots per pixel (R/bit0, G/bit1, B/bit0, B/bit1):
 *
 * payload bit:      0     1     2     3   │  4     5     6     7   │ 8 …
 * pixel:            0     0     0     0   │  1     1     1     1   │ 2
 * slot:             0     1     2     3   │  0     1     2     3   │ 0
 * pixelByteOffset:  0     0     0     0   │  4     4     4     4   │ 8
 * → data byte:      0     1     2     2   │  4     5     6     6   │ 8
 * → bit-plane:      0     1     0     1   │  0     1     0     1   │ 0
 *
 * Egg-carton analogy: each pixel is a small carton with `slotsPerPixel` cups,
 * and the plan is the blueprint of one carton (which cup maps to which channel
 * and bit-plane). You drop payload bits into the cups left-to-right, carton
 * after carton; when a carton is full you move to the next. In the embed/extract
 * loops, `slot` is which cup in the current carton, and `pixelByteOffset` is
 * where that carton begins in `data`.
 */
export interface EmbedPlan {
  readonly slotChannel: number[];
  readonly slotPlane: number[];
}

/**
 * Least-significant-bit steganography — CPU implementation.
 *
 * Embeds payload bits into the selected bit-planes of each pixel's R/G/B bytes
 * (row-major; within a pixel, red's planes then green's then blue's, each in
 * ascending bit order). Alpha is never read or written, so it passes through
 * byte-exact — embedding into alpha would be an obvious steganalysis tell (see
 * the pixel-buffer notes).
 *
 * Encoding and decoding must use matching options (`channelMasks`, `framing`).
 * Framing lives in a shared module, separate from the raw bit loop, so the
 * forthcoming GPU backend can reuse it and only swap out the per-sample work.
 */
export class LsbCodec implements StegoCodec {
  readonly name = 'lsb';
  private readonly plan: EmbedPlan;
  private readonly framing: Framing;

  constructor(options: LsbOptions = {}) {
    const masks = options.channelMasks ?? DEFAULT_CHANNEL_MASKS;
    validateMasks(masks);

    const framing = options.framing ?? Framing.FULL;
    const validFramings = Object.values(Framing);
    if (!validFramings.includes(framing)) {
      throw new RangeError(
        `framing must be one of ${validFramings.join(', ')}; got ${String(framing)}`,
      );
    }

    this.plan = buildPlan(masks);
    this.framing = framing;
  }

  /** Usable payload capacity of `carrierImage`, in bytes, net of the framing header. */
  capacity(carrierImage: PixelBuffer): number {
    assertValidPixelBuffer(carrierImage);
    return Math.max(
      0,
      storableBytes(carrierImage, this.plan.slotChannel.length) - HEADER_SIZES[this.framing],
    );
  }

  async encode(carrierImage: PixelBuffer, payload: Payload): Promise<PixelBuffer> {
    assertValidPixelBuffer(carrierImage);

    // The full framed stream (header + payload) must fit in the carrier, not
    // just the payload. Checking the stream — rather than `payload.length` vs.
    // `capacity()` — also rejects carriers too small to hold even the header,
    // which `capacity()` clamps to 0 and would otherwise let an empty payload
    // slip through (mirrors decode's `storable < header` guard).
    const stream = addFraming(payload, this.framing);
    if (stream.length > storableBytes(carrierImage, this.plan.slotChannel.length)) {
      throw new CapacityExceededError(payload.length, this.capacity(carrierImage));
    }

    // Copy first: the caller's buffer is never mutated, and copying the whole
    // array preserves the alpha bytes byte-exact for free.
    const data = new Uint8ClampedArray(carrierImage.data);
    embedBytes(data, carrierImage.channels, this.plan, stream);

    return { ...carrierImage, data };
  }

  async decode(carrierImage: PixelBuffer): Promise<Payload> {
    assertValidPixelBuffer(carrierImage);

    const { startByte, count } = readPayloadExtent(carrierImage, this.plan, this.framing);
    return extractBytes(carrierImage.data, carrierImage.channels, this.plan, startByte, count);
  }
}

/** Validate the three per-channel masks: integers in [0, 255], at least one plane selected. */
function validateMasks(masks: readonly number[]): void {
  if (masks.length !== EMBEDDABLE_CHANNELS) {
    throw new RangeError(`channelMasks must have exactly ${EMBEDDABLE_CHANNELS} entries (R, G, B)`);
  }
  let anySelected = false;
  for (const mask of masks) {
    if (!Number.isInteger(mask) || mask < 0 || mask > MAX_MASK) {
      throw new RangeError(`each channel mask must be an integer in [0, 255], got ${mask}`);
    }
    if (mask !== 0) {
      anySelected = true;
    }
  }
  if (!anySelected) {
    throw new RangeError('at least one channel mask must select a bit-plane');
  }
}

/**
 * Total bytes embeddable in `carrierImage` across all selected bit-planes, before any
 * framing header. `slotsPerPixel` is the number of payload bits carried per
 * pixel (a plan's slot count). A free function so the CPU codec and the GPU
 * backend derive capacity from the exact same formula.
 */
export function storableBytes(carrierImage: PixelBuffer, slotsPerPixel: number): number {
  return Math.floor((carrierImage.width * carrierImage.height * slotsPerPixel) / BITS_PER_BYTE);
}

/**
 * Where the payload sits inside a carrier's embedded byte stream: the offset to
 * start reading at, and how many bytes to read.
 */
export interface PayloadExtent {
  /** Bytes of framing header to skip before the payload begins. */
  readonly startByte: number;
  /** Payload length in bytes. */
  readonly count: number;
}

/**
 * Read the framing header out of `carrierImage` and return the payload's extent.
 *
 * This is the whole of decode's header handling: the {@link Framing.RAW} case,
 * the too-small-for-a-header guard, the magic/version check (via
 * {@link readFramedLength}), and the declared-length range check. Both backends
 * call it, so `MalformedStegoError` behaviour cannot drift between them — the GPU
 * path parses the header on the CPU precisely because it is a handful of bytes and
 * not worth a dispatch.
 *
 * Throws {@link MalformedStegoError} if the image is too small to hold a header,
 * if the magic or version is wrong, or if the declared length runs past the end of
 * the embeddable planes.
 */
export function readPayloadExtent(
  carrierImage: PixelBuffer,
  plan: EmbedPlan,
  framing: Framing,
): PayloadExtent {
  const storable = storableBytes(carrierImage, plan.slotChannel.length);

  if (framing === Framing.RAW) {
    // No length is embedded, so every selected plane is part of the payload.
    return { startByte: 0, count: storable };
  }

  const header = HEADER_SIZES[framing];
  if (storable < header) {
    throw new MalformedStegoError('carrierImage too small to contain a header');
  }

  const headerBytes = extractBytes(carrierImage.data, carrierImage.channels, plan, 0, header);
  const length = readFramedLength(headerBytes, framing);
  if (length > storable - header) {
    throw new MalformedStegoError('declared payload length is out of range');
  }

  return { startByte: header, count: length };
}

/**
 * Expand the per-channel masks into per-pixel bit slots: for each pixel, red's
 * selected planes first, then green's, then blue's, each in ascending bit order.
 */
export function buildPlan(masks: readonly number[]): EmbedPlan {
  const slotChannel: number[] = [];
  const slotPlane: number[] = [];
  for (let channel = 0; channel < EMBEDDABLE_CHANNELS; channel++) {
    const mask = masks[channel]!;
    for (let plane = 0; plane < BITS_PER_BYTE; plane++) {
      if ((mask >> plane) & 1) {
        slotChannel.push(channel);
        slotPlane.push(plane);
      }
    }
  }
  return { slotChannel, slotPlane };
}

/**
 * Embed `bytesToEmbed` into the plan's per-pixel bit slots — one byte at a time,
 * most-significant bit first. Walks the slot sequence (see {@link EmbedPlan}):
 * `slot` and `pixelByteOffset` are advanced incrementally, rolling to the next
 * pixel once the current pixel's slots are full, so the hot loop needs no
 * per-bit division or modulo.
 */
function embedBytes(
  data: Uint8ClampedArray,
  carrierChannels: number,
  plan: EmbedPlan,
  bytesToEmbed: Uint8Array,
): void {
  const slotsPerPixel = plan.slotChannel.length;
  let slot = 0; // current slot (cup) within the pixel
  let pixelByteOffset = 0; // byte offset of the current pixel's first channel

  for (let k = 0; k < bytesToEmbed.length; k++) {
    const byte = bytesToEmbed[k]!;
    for (let b = BITS_PER_BYTE - 1; b >= 0; b--) {
      const value = (byte >> b) & 1;
      const plane = plan.slotPlane[slot]!;
      // Target byte in `data`: pixel start + the channel within it (0=R, 1=G, 2=B).
      // These are byte offsets, not bits — the bit inside the byte is chosen by `plane`.
      const offset = pixelByteOffset + plan.slotChannel[slot]!;
      // Write `value` (0 or 1) into bit-plane `plane` of this byte, leaving the
      // other seven bits untouched. This is a "clear-then-set":
      //
      //   1 << plane             a mask with only the target bit set
      //                            (plane 2  ->  0b00000100)
      //   ~(1 << plane) & 0xff   that inverted, kept to one byte: every bit
      //                            EXCEPT the target  (->  0b11111011)
      //   data[offset] & <that>  zeroes the target bit, preserves the other 7
      //   value << plane         our bit shifted up to the target position
      //   <cleared> | <that>     ORs it in, so the target bit becomes `value`
      //
      // Clearing first is required: OR alone can only turn a bit ON (to 1); it
      // could never bring a previously-1 bit back down to 0.
      data[offset] = (data[offset]! & (~(1 << plane) & 0xff)) | (value << plane);
      if (++slot === slotsPerPixel) {
        slot = 0;
        pixelByteOffset += carrierChannels;
      }
    }
  }
}

/**
 * Extract `count` bytes starting at byte `startByte` of the embedded stream —
 * one byte at a time, most-significant bit first. The exact inverse of
 * {@link embedBytes}, walking the same slot sequence; its starting position is
 * derived once from `startByte`, not per bit.
 */
export function extractBytes(
  data: Uint8ClampedArray,
  carrierChannels: number,
  plan: EmbedPlan,
  startByte: number,
  count: number,
): Uint8Array {
  const slotsPerPixel = plan.slotChannel.length;
  const out = new Uint8Array(count);

  const startBit = startByte * BITS_PER_BYTE;
  let slot = startBit % slotsPerPixel;
  let pixelByteOffset = Math.floor(startBit / slotsPerPixel) * carrierChannels;

  for (let j = 0; j < count; j++) {
    let byte = 0;
    for (let b = BITS_PER_BYTE - 1; b >= 0; b--) {
      const plane = plan.slotPlane[slot]!;
      // Target byte in `data`: pixel start + the channel within it (0=R, 1=G, 2=B).
      // These are byte offsets, not bits — the bit inside the byte is chosen by `plane`.
      const offset = pixelByteOffset + plan.slotChannel[slot]!;
      byte |= ((data[offset]! >> plane) & 1) << b;
      if (++slot === slotsPerPixel) {
        slot = 0;
        pixelByteOffset += carrierChannels;
      }
    }
    out[j] = byte;
  }

  return out;
}
