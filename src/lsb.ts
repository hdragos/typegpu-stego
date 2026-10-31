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

/**
 * Default pixel stride: every pixel carries data, in order, as before strides existed.
 * Shared by the CPU codec and the GPU backend so both default identically.
 */
export const DEFAULT_PIXEL_STRIDE = 1;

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
  /**
   * Which pixels carry the stream: every `pixelStride`-th pixel, in row-major order,
   * starting with pixel 0. The default, 1, uses every pixel, so a short payload
   * changes only the top rows of the image. A larger stride spreads it out:
   * {@link pixelStrideToFill} gives the largest stride a payload fits at.
   *
   * Only `ceil(width * height / pixelStride)` pixels carry data, so capacity shrinks
   * as the stride grows. Must be a whole number of at least 1. Encoding and decoding
   * must use the same stride.
   */
  readonly pixelStride?: number;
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
 * stamped onto every pixel in the order, in turn. `slotChannel[slot]` /
 * `slotPlane[slot]` give the channel (0=R, 1=G, 2=B) and bit-plane of that slot.
 * Stream bits fill the slots pixel by pixel: all of the first pixel's slots, then
 * the next pixel's, and so on.
 *
 * Which pixels are in the order is set by `pixelStride`: every `pixelStride`-th
 * pixel, in row-major order, starting with pixel 0. The stream's `orderIndex`-th
 * pixel is image pixel `orderIndex * pixelStride`. With the default stride of 1,
 * every pixel is in the order, and a pixel's `orderIndex` is its own index.
 *
 * Worked example — masks `[1, 2, 3]` on an RGBA image (4 bytes/pixel), giving
 * four slots per pixel (R/bit0, G/bit1, B/bit0, B/bit1):
 *
 * streamBitIndex:      0     1     2     3   │  4     5     6     7   │ 8 …
 * globalPixelIndex:    0     0     0     0   │  1     1     1     1   │ 2
 * slot:                0     1     2     3   │  0     1     2     3   │ 0
 * pixelFirstByteIndex: 0     0     0     0   │  4     4     4     4   │ 8
 * → carrier byte:      0     1     2     2   │  4     5     6     6   │ 8
 * → bit-plane:         0     1     0     1   │  0     1     0     1   │ 0
 *
 * With `pixelStride: 2`, the same stream skips every other pixel, so the cursor
 * moves 2 × 4 = 8 bytes from one pixel in the order to the next:
 *
 * streamBitIndex:      0     1     2     3   │  4     5     6     7   │ 8 …
 * orderIndex:          0     0     0     0   │  1     1     1     1   │ 2
 * globalPixelIndex:    0     0     0     0   │  2     2     2     2   │ 4
 * pixelFirstByteIndex: 0     0     0     0   │  8     8     8     8   │ 16
 * → carrier byte:      0     1     2     2   │  8     9    10    10   │ 16
 *
 * The embed and extract loops walk this sequence with a cursor: `slot` is the
 * current slot, and `pixelFirstByteIndex` is where the current pixel starts. When
 * a pixel's slots run out, the cursor moves `pixelStride * carrierChannels` bytes
 * on, to the next pixel in the order.
 */
export interface EmbedPlan {
  readonly slotChannel: number[];
  readonly slotPlane: number[];
  /** Which pixels the slots are stamped onto: every `pixelStride`-th, from pixel 0. */
  readonly pixelStride: number;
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
 * Encoding and decoding must use matching options (`channelMasks`, `framing`,
 * `pixelStride`).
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

    const pixelStride = options.pixelStride ?? DEFAULT_PIXEL_STRIDE;
    validatePixelStride(pixelStride);

    this.plan = buildPlan(masks, pixelStride);
    this.framing = framing;
  }

  /** Usable payload capacity of `carrierImage`, in bytes, net of the framing header. */
  capacity(carrierImage: PixelBuffer): number {
    assertValidPixelBuffer(carrierImage);
    return Math.max(0, storableBytes(carrierImage, this.plan) - HEADER_SIZES[this.framing]);
  }

  async encode(carrierImage: PixelBuffer, payload: Payload): Promise<PixelBuffer> {
    assertValidPixelBuffer(carrierImage);

    // The full framed stream (header + payload) must fit in the carrier, not
    // just the payload. Checking the stream — rather than `payload.length` vs.
    // `capacity()` — also rejects carriers too small to hold even the header,
    // which `capacity()` clamps to 0 and would otherwise let an empty payload
    // slip through (mirrors decode's `storable < headerSize` guard).
    const stream = addFraming(payload, this.framing);
    if (stream.length > storableBytes(carrierImage, this.plan)) {
      throw new CapacityExceededError(payload.length, this.capacity(carrierImage));
    }

    // Copy first: the caller's buffer is never mutated, and copying the whole
    // array preserves the alpha bytes byte-exact for free.
    const output = new Uint8ClampedArray(carrierImage.data);
    embedBytes(output, carrierImage.channels, this.plan, stream);

    return { ...carrierImage, data: output };
  }

  async decode(carrierImage: PixelBuffer): Promise<Payload> {
    assertValidPixelBuffer(carrierImage);

    const { startByte, count } = readPayloadExtent(carrierImage, this.plan, this.framing);
    return extractBytes(carrierImage.data, carrierImage.channels, this.plan, startByte, count);
  }
}

/**
 * The largest pixel stride at which a payload of `payloadLength` bytes still fits in
 * `carrierImage`, with the given masks and framing. At that stride the payload's
 * pixels spread over the image, as far as a whole-number stride can reach, instead of
 * filling its top rows. Pass the result as `pixelStride` to the encoder, and give the
 * decoder the same stride: it can't work the stride out for itself, because it doesn't
 * know the payload's length.
 *
 * Returns 1 when the whole stream fits in pixel 0, since there's nothing to spread.
 * Throws {@link CapacityExceededError} if the payload doesn't fit even at stride 1.
 *
 * Worked example — a 100 × 100 image (10,000 pixels), the default masks (3 slots per
 * pixel) and FULL framing (a 7-byte header). A 1,000-byte payload makes a stream of
 * 1,007 bytes, or 8,056 bits, which needs ceil(8,056 / 3) = 2,686 pixels. The stream's
 * last pixel, (2,686 − 1) × stride, must be inside the image, so the stride is
 * floor(9,999 / 2,685) = 3, and the last pixel is 8,055.
 */
export function pixelStrideToFill(
  carrierImage: PixelBuffer,
  payloadLength: number,
  options: Pick<LsbOptions, 'channelMasks' | 'framing'> = {},
): number {
  assertValidPixelBuffer(carrierImage);
  if (!Number.isSafeInteger(payloadLength) || payloadLength < 0) {
    throw new RangeError(`payloadLength must be a whole number of bytes, got ${payloadLength}`);
  }
  // Checks the masks and framing, and knows the capacity the error below reports.
  const codec = new LsbCodec({ ...options, pixelStride: DEFAULT_PIXEL_STRIDE });
  const masks = options.channelMasks ?? DEFAULT_CHANNEL_MASKS;
  const slotsPerPixel = buildPlan(masks, DEFAULT_PIXEL_STRIDE).slotChannel.length;
  const headerSize = HEADER_SIZES[options.framing ?? Framing.FULL];
  const streamBits = (headerSize + payloadLength) * BITS_PER_BYTE;
  const pixelsNeeded = Math.ceil(streamBits / slotsPerPixel);
  const pixelCount = carrierImage.width * carrierImage.height;
  if (pixelsNeeded > pixelCount) {
    throw new CapacityExceededError(payloadLength, codec.capacity(carrierImage));
  }
  if (pixelsNeeded <= 1) {
    // The whole stream fits in pixel 0, so there's nothing to spread.
    return DEFAULT_PIXEL_STRIDE;
  }
  // The stream's last pixel, (pixelsNeeded - 1) * pixelStride, must be inside the image.
  return Math.floor((pixelCount - 1) / (pixelsNeeded - 1));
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

/** Validate the pixel stride: a whole number of pixels, at least 1. */
function validatePixelStride(pixelStride: number): void {
  if (!Number.isSafeInteger(pixelStride) || pixelStride < 1) {
    throw new RangeError(`pixelStride must be a whole number of at least 1, got ${pixelStride}`);
  }
}

/**
 * Total bytes embeddable in `carrierImage` with `plan`, before any framing header:
 * one bit per slot, in every pixel in the order. A free function so the CPU codec
 * and the GPU backend derive capacity from the exact same formula.
 */
export function storableBytes(carrierImage: PixelBuffer, plan: EmbedPlan): number {
  const slotsPerPixel = plan.slotChannel.length;
  return Math.floor(
    (pixelsInOrder(carrierImage, plan.pixelStride) * slotsPerPixel) / BITS_PER_BYTE,
  );
}

/** How many pixels are in the order: every `pixelStride`-th one, starting with pixel 0. */
function pixelsInOrder(carrierImage: PixelBuffer, pixelStride: number): number {
  return Math.ceil((carrierImage.width * carrierImage.height) / pixelStride);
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
  const storable = storableBytes(carrierImage, plan);

  if (framing === Framing.RAW) {
    // No length is embedded, so every selected plane is part of the payload.
    return { startByte: 0, count: storable };
  }

  const headerSize = HEADER_SIZES[framing];
  if (storable < headerSize) {
    throw new MalformedStegoError('image too small to contain a header');
  }

  const headerBytes = extractBytes(carrierImage.data, carrierImage.channels, plan, 0, headerSize);
  const payloadLength = readFramedLength(headerBytes, framing);
  if (payloadLength > storable - headerSize) {
    throw new MalformedStegoError('declared payload length is out of range');
  }

  return { startByte: headerSize, count: payloadLength };
}

/**
 * Expand the per-channel masks into per-pixel bit slots: for each pixel, red's
 * selected planes first, then green's, then blue's, each in ascending bit order.
 * The slots are stamped onto every `pixelStride`-th pixel.
 */
export function buildPlan(masks: readonly number[], pixelStride: number): EmbedPlan {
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
  return { slotChannel, slotPlane, pixelStride };
}

/**
 * Embed `stream` into the plan's slots, one byte at a time, most significant bit
 * first, writing into `output`, a copy of the carrier. A cursor walks the slot
 * sequence (see {@link EmbedPlan}): `slot` and `pixelFirstByteIndex` advance one
 * step per bit, rolling on to the next pixel in the order when the current pixel's
 * slots are full, so the loop needs no multiplication, division or modulo per bit.
 */
function embedBytes(
  output: Uint8ClampedArray,
  carrierChannels: number,
  plan: EmbedPlan,
  stream: Uint8Array,
): void {
  const slotsPerPixel = plan.slotChannel.length;
  // How far apart, in bytes, the pixels in the order are.
  const pixelStrideBytes = plan.pixelStride * carrierChannels;
  let pixelFirstByteIndex = 0;
  let slot = 0;

  for (let streamByteIndex = 0; streamByteIndex < stream.length; streamByteIndex++) {
    const streamByte = stream[streamByteIndex]!;
    for (let bitFromMsb = 0; bitFromMsb < BITS_PER_BYTE; bitFromMsb++) {
      const streamBit = (streamByte >> (BITS_PER_BYTE - 1 - bitFromMsb)) & 1;
      const channel = plan.slotChannel[slot]!;
      const plane = plan.slotPlane[slot]!;
      // The byte to change: the current pixel's first byte plus the channel (0=R,
      // 1=G, 2=B). These are byte positions, not bits; `plane` picks the bit.
      const globalByteIndex = pixelFirstByteIndex + channel;
      const byte = output[globalByteIndex]!;
      // Write `streamBit` (0 or 1) into bit-plane `plane` of `byte`, leaving the
      // other seven bits untouched. This is a "clear-then-set":
      //
      //   1 << plane             a mask with only the target bit set
      //                            (plane 2  ->  0b00000100)
      //   ~(1 << plane) & 0xff   that inverted, kept to one byte: every bit
      //                            EXCEPT the target  (->  0b11111011)
      //   byte & <that>          zeroes the target bit, preserves the other 7
      //   streamBit << plane     our bit shifted up to the target position
      //   <cleared> | <that>     ORs it in, so the target bit becomes `streamBit`
      //
      // Clearing first is required: OR alone can only turn a bit ON (to 1); it
      // could never bring a previously-1 bit back down to 0.
      output[globalByteIndex] = (byte & (~(1 << plane) & 0xff)) | (streamBit << plane);
      if (++slot === slotsPerPixel) {
        slot = 0;
        pixelFirstByteIndex += pixelStrideBytes;
      }
    }
  }
}

/**
 * Extract `count` bytes, starting at byte `startByte` of the embedded stream, one
 * byte at a time, most significant bit first. The exact inverse of
 * {@link embedBytes}: it walks the same slot sequence, and works out its starting
 * pixel and slot once, from `startByte`.
 */
export function extractBytes(
  carrier: Uint8ClampedArray,
  carrierChannels: number,
  plan: EmbedPlan,
  startByte: number,
  count: number,
): Uint8Array {
  const slotsPerPixel = plan.slotChannel.length;
  const pixelStrideBytes = plan.pixelStride * carrierChannels;
  const output = new Uint8Array(count);

  // The only division: where the first bit to read sits.
  const startBit = startByte * BITS_PER_BYTE;
  let pixelFirstByteIndex = Math.floor(startBit / slotsPerPixel) * pixelStrideBytes;
  let slot = startBit % slotsPerPixel;

  for (let outputByteIndex = 0; outputByteIndex < count; outputByteIndex++) {
    let byte = 0;
    for (let bitFromMsb = 0; bitFromMsb < BITS_PER_BYTE; bitFromMsb++) {
      const channel = plan.slotChannel[slot]!;
      const plane = plan.slotPlane[slot]!;
      // The byte to read: the current pixel's first byte plus the channel (0=R,
      // 1=G, 2=B). These are byte positions, not bits; `plane` picks the bit.
      const carrierByteIndex = pixelFirstByteIndex + channel;
      const carrierByte = carrier[carrierByteIndex]!;
      const carrierBit = (carrierByte >> plane) & 1;
      byte |= carrierBit << (BITS_PER_BYTE - 1 - bitFromMsb);
      if (++slot === slotsPerPixel) {
        slot = 0;
        pixelFirstByteIndex += pixelStrideBytes;
      }
    }
    output[outputByteIndex] = byte;
  }

  return output;
}
