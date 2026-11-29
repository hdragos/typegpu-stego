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
 * Default slot stride: 1, so the stream uses every slot in order, the layout images
 * had before the option existed. Shared by the CPU codec and the GPU backend.
 */
export const DEFAULT_SLOT_STRIDE = 1;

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
   * The distance between the slots the stream uses, so that a payload smaller than
   * the capacity spreads over the whole image instead of filling its top rows.
   *
   * The carrier's slots form one sequence: pixels in row-major order, and within a
   * pixel, the slots in plan order. A slot's position in it is its global slot
   * index, `globalPixelIndex * slotsPerPixel + slot`. Stream bit `j` goes into
   * global slot `j * slotStride`.
   *
   * Examples, with the default masks (three slots per pixel: R, G, B):
   * - `1` (default) — every slot in order: p0 R, p0 G, p0 B, p1 R, …
   * - `2` — p0 R, p0 B, p1 G, p2 R, …: one or two bits per pixel.
   * - `4` — p0 R, p1 G, p2 B, p4 R, …: at most one bit per pixel.
   * - `3` — p0 R, p1 R, p2 R, …: red only, because 3 shares a factor with the three
   *   slots per pixel. Allowed, but it amounts to a narrower mask;
   *   {@link slotStrideToFill} never picks such a value.
   *
   * Capacity shrinks with it: only `ceil(totalSlots / slotStride)` slots carry data.
   * Like the masks, it applies to the whole stream, header included, and the image
   * doesn't record it, so encoding and decoding must use the same value. A whole
   * number of at least 1.
   */
  readonly slotStride?: number;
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
 * An `EmbedPlan` holds the ordered list of those slots for ONE pixel — a template
 * stamped onto every pixel in turn. `slotChannel[slot]` / `slotPlane[slot]` give
 * the channel (0=R, 1=G, 2=B) and bit-plane of that slot. Laid end to end, the
 * pixels' slots form one sequence, and a slot's position in it is its global slot
 * index, `globalPixelIndex * slotsPerPixel + slot`. Stream bit `j` goes into global
 * slot `j * slotStride`, so with the default `slotStride` of 1 the bits fill the
 * slots pixel by pixel: all of pixel 0's slots, then pixel 1's, and so on.
 *
 * Worked example — masks `[1, 2, 3]` on an RGBA image (4 bytes/pixel), giving
 * four slots per pixel (R/bit0, G/bit1, B/bit0, B/bit1), and `slotStride` 1:
 *
 * streamBitIndex:      0     1     2     3   │  4     5     6     7   │ 8 …
 * globalPixelIndex:    0     0     0     0   │  1     1     1     1   │ 2
 * slot:                0     1     2     3   │  0     1     2     3   │ 0
 * pixelFirstByteIndex: 0     0     0     0   │  4     4     4     4   │ 8
 * → carrier byte:      0     1     2     2   │  4     5     6     6   │ 8
 * → bit-plane:         0     1     0     1   │  0     1     0     1   │ 0
 *
 * The same masks with `slotStride` 3 skip two slots after each bit:
 *
 * streamBitIndex:      0     1     2     3     4     5 …
 * globalSlotIndex:     0     3     6     9    12    15
 * globalPixelIndex:    0     0     1     2     3     3
 * slot:                0     3     2     1     0     3
 * → carrier byte:      0     2     6     9    12    14
 * → bit-plane:         0     1     0     1     0     1
 *
 * The embed and extract loops walk this sequence with a cursor: `slot` is the
 * current slot, and `pixelFirstByteIndex` is where the current pixel starts. Each
 * bit moves the cursor `slotStride` slots on (see {@link splitSlotStride}), into the
 * next pixels when the current pixel's slots run out.
 */
export interface EmbedPlan {
  readonly slotChannel: number[];
  readonly slotPlane: number[];
  /** The distance between the slots the stream uses; see {@link LsbOptions.slotStride}. */
  readonly slotStride: number;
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
 * `slotStride`). Framing lives in a shared module, separate from the raw bit loop,
 * so the GPU backend can reuse it and only swap out the per-sample work.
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

    const slotStride = options.slotStride ?? DEFAULT_SLOT_STRIDE;
    validateSlotStride(slotStride);

    this.plan = buildPlan(masks, slotStride);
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
 * Validate a slot stride: a whole number of at least 1. A slot stride that shares a
 * factor with `slotsPerPixel` is allowed, though it only ever reaches some of each
 * pixel's slots; see {@link LsbOptions.slotStride}. Safe integers only, so the
 * cursor arithmetic stays exact.
 */
function validateSlotStride(slotStride: number): void {
  if (!Number.isSafeInteger(slotStride) || slotStride < 1) {
    // String(), not a template literal: a template throws a TypeError on a Symbol,
    // which would hide this RangeError.
    throw new RangeError(
      `slotStride must be a whole number of at least 1, got ${String(slotStride)}`,
    );
  }
}

/**
 * Total bytes embeddable in `carrierImage` across the slots the stream uses, before
 * any framing header. A free function so the CPU codec and the GPU backend derive
 * capacity from the exact same formula.
 *
 * Stream bit `j` goes into global slot `j * slotStride`, which has to be below
 * `totalSlots`, so `ceil(totalSlots / slotStride)` slots carry data. Worked example:
 * 8x8 pixels with the default masks have 192 slots; a `slotStride` of 5 uses slots 0,
 * 5, …, 190, which is ceil(192 / 5) = 39 of them, and that's floor(39 / 8) = 4 bytes.
 */
export function storableBytes(carrierImage: PixelBuffer, plan: EmbedPlan): number {
  const totalSlots = carrierImage.width * carrierImage.height * plan.slotChannel.length;
  return Math.floor(Math.ceil(totalSlots / plan.slotStride) / BITS_PER_BYTE);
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
 * The plan also carries the `slotStride` the stream is laid out with.
 */
export function buildPlan(masks: readonly number[], slotStride: number): EmbedPlan {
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
  return { slotChannel, slotPlane, slotStride };
}

/** A slot stride, split into whole pixels and the slots left over; see {@link splitSlotStride}. */
export interface SlotStrideSplit {
  /** Whole pixels the cursor moves on per stream bit. */
  readonly slotStrideWholePixels: number;
  /** Slots it moves on after those whole pixels, always below `slotsPerPixel`. */
  readonly slotStrideLeftoverSlots: number;
}

/**
 * Split `slotStride` into whole pixels and leftover slots:
 *
 * ```
 * slotStride = slotStrideWholePixels * slotsPerPixel + slotStrideLeftoverSlots
 * ```
 *
 * Done once per call, so a cursor can move `slotStride` slots on with two additions
 * and at most one carry, instead of a division per bit. The carry happens when the
 * slot passes the end of its pixel; since both the slot and the leftover are below
 * `slotsPerPixel`, one carry is always enough.
 *
 * | slotsPerPixel | slotStride | whole pixels | leftover slots |
 * | ------------- | ---------- | ------------ | -------------- |
 * | 3             | 1          | 0            | 1              |
 * | 3             | 7          | 2            | 1              |
 * | 4             | 3          | 0            | 3              |
 * | 1             | 5          | 5            | 0              |
 */
export function splitSlotStride(slotStride: number, slotsPerPixel: number): SlotStrideSplit {
  return {
    slotStrideWholePixels: Math.floor(slotStride / slotsPerPixel),
    slotStrideLeftoverSlots: slotStride % slotsPerPixel,
  };
}

/**
 * Embed `stream` into the plan's slots, one byte at a time, most significant bit
 * first, writing into `output`, a copy of the carrier. A cursor walks the slot
 * sequence (see {@link EmbedPlan}): `slot` and `pixelFirstByteIndex` move
 * `slotStride` slots on per bit, carrying into the next pixel when the slot passes
 * the end of the current one, so the loop needs no division or modulo per bit.
 */
function embedBytes(
  output: Uint8ClampedArray,
  carrierChannels: number,
  plan: EmbedPlan,
  stream: Uint8Array,
): void {
  const slotsPerPixel = plan.slotChannel.length;
  const { slotStrideWholePixels, slotStrideLeftoverSlots } = splitSlotStride(
    plan.slotStride,
    slotsPerPixel,
  );
  const slotStrideWholePixelBytes = slotStrideWholePixels * carrierChannels;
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
      // Move the cursor `slotStride` slots on: the whole pixels, then the leftover
      // slots, carrying into the next pixel if the slot passes the end of this one.
      pixelFirstByteIndex += slotStrideWholePixelBytes;
      slot += slotStrideLeftoverSlots;
      if (slot >= slotsPerPixel) {
        slot -= slotsPerPixel;
        pixelFirstByteIndex += carrierChannels;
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
  const { slotStrideWholePixels, slotStrideLeftoverSlots } = splitSlotStride(
    plan.slotStride,
    slotsPerPixel,
  );
  const slotStrideWholePixelBytes = slotStrideWholePixels * carrierChannels;
  const output = new Uint8Array(count);

  // The only division: where the first bit to read sits. Stream bit `startBit`
  // lives in global slot `startBit * slotStride`.
  const startBit = startByte * BITS_PER_BYTE;
  const startGlobalSlotIndex = startBit * plan.slotStride;
  let pixelFirstByteIndex = Math.floor(startGlobalSlotIndex / slotsPerPixel) * carrierChannels;
  let slot = startGlobalSlotIndex % slotsPerPixel;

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
      // The same cursor step as embedBytes.
      pixelFirstByteIndex += slotStrideWholePixelBytes;
      slot += slotStrideLeftoverSlots;
      if (slot >= slotsPerPixel) {
        slot -= slotsPerPixel;
        pixelFirstByteIndex += carrierChannels;
      }
    }
    output[outputByteIndex] = byte;
  }

  return output;
}

/** Greatest common divisor, via the Euclidean algorithm. */
export function gcd(first: number, second: number): number {
  while (second !== 0) {
    [first, second] = [second, first % second];
  }
  return first;
}

/** Options for {@link slotStrideToFill}: the ones that decide how many slots there are. */
export type SlotStrideToFillOptions = Pick<LsbOptions, 'channelMasks' | 'framing'>;

/**
 * The slot stride that spreads a payload of `payloadLength` bytes over the whole of
 * `carrierImage`: the largest one at which the payload still fits, and that shares
 * no factor with `slotsPerPixel`. Encode and decode with it, like the masks: the
 * decoder can't work it out for itself, because it doesn't know the payload's
 * length before it reads the header, and the header uses the slot stride too.
 *
 * The stream's last bit lands in global slot `(totalBits - 1) * slotStride`, which
 * must be inside the image:
 *
 * ```
 * totalBits  = (headerBytes + payloadLength) * 8
 * largestFit = floor((totalSlots - 1) / (totalBits - 1))
 * slotStride = the largest value <= largestFit with gcd(slotStride, slotsPerPixel) = 1
 * ```
 *
 * A slot stride that shares a factor `g` with `slotsPerPixel` only ever reaches every
 * `g`-th slot of each pixel (with the default masks, 3 uses red only), which is a
 * statistical giveaway, so the search skips it. Since `gcd(1, n) = 1`, it always ends.
 *
 * Worked example: 100x100 pixels with the default masks have 30,000 slots, and FULL
 * framing adds a 7-byte header. A 500-byte payload needs 4,056 bits, so `largestFit`
 * is floor(29,999 / 4,055) = 7, which shares no factor with 3: the answer is 7. A
 * 1,000-byte payload gives `largestFit` 3, which does, so the answer is 2.
 *
 * Returns 1 when the stream fits in one slot (an empty payload with RAW framing).
 * Throws {@link CapacityExceededError} when the payload doesn't fit even at a slot
 * stride of 1, `RangeError` for invalid options or a `payloadLength` that isn't a
 * whole number of at least 0, and `PixelBufferError` for an invalid image.
 */
export function slotStrideToFill(
  carrierImage: PixelBuffer,
  payloadLength: number,
  options: SlotStrideToFillOptions = {},
): number {
  // The codec validates the image, the masks and the framing exactly as encode will.
  const codec = new LsbCodec({ channelMasks: options.channelMasks, framing: options.framing });
  const capacity = codec.capacity(carrierImage);
  if (!Number.isSafeInteger(payloadLength) || payloadLength < 0) {
    throw new RangeError(
      `payloadLength must be a whole number of at least 0, got ${payloadLength}`,
    );
  }

  const framing = options.framing ?? Framing.FULL;
  const slotsPerPixel = buildPlan(
    options.channelMasks ?? DEFAULT_CHANNEL_MASKS,
    DEFAULT_SLOT_STRIDE,
  ).slotChannel.length;
  const totalSlots = carrierImage.width * carrierImage.height * slotsPerPixel;
  const totalBits = (HEADER_SIZES[framing] + payloadLength) * BITS_PER_BYTE;
  if (totalBits > totalSlots) {
    throw new CapacityExceededError(payloadLength, capacity);
  }
  if (totalBits <= 1) {
    return DEFAULT_SLOT_STRIDE;
  }

  let slotStride = Math.floor((totalSlots - 1) / (totalBits - 1));
  while (gcd(slotStride, slotsPerPixel) !== 1) {
    slotStride--;
  }
  return slotStride;
}
