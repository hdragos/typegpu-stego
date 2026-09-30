/**
 * Core pixel buffer type and helpers.
 *
 * The whole library operates on this one small, dependency-free contract rather
 * than on image files. It mirrors the browser's `ImageData` (`data`, `width`,
 * `height`) and adds a `channels` count, so a `getImageData()` result converts
 * with `createPixelBuffer(image.data, image.width, image.height, 4)`. On the
 * server, wrap a decoded buffer (e.g. from `sharp` or `pngjs`) the same way.
 * Image decode/encode is the consumer's job.
 */

/** Number of interleaved colour channels in a pixel buffer. */
export type ChannelCount = 3 | 4;

/**
 * A raw, interleaved pixel buffer.
 *
 * `data` is laid out row-major with `channels` bytes per pixel — e.g. RGBA is
 * `[R, G, B, A, R, G, B, A, ...]`. Values are 0–255. Using `Uint8ClampedArray`
 * means writes outside that range saturate (clamp) instead of overflowing,
 * which is exactly the behaviour we want for pixel maths.
 */
export interface PixelBuffer {
  readonly data: Uint8ClampedArray;
  readonly width: number;
  readonly height: number;
  readonly channels: ChannelCount;
}

/** Channel offsets within a single pixel. */
export const CHANNEL = { R: 0, G: 1, B: 2, A: 3 } as const;

/**
 * Number of channels the library is currently allowed to embed data into.
 *
 * Embedding is restricted to the RGB planes; the alpha channel is never
 * touched. Real images have near-uniform alpha, so LSB noise there is an
 * obvious steganalysis tell — whereas RGB planes carry natural high-frequency
 * noise that hides low-bit perturbations. Widening this to include alpha later
 * is a policy change only and must not require touching the buffer type.
 */
export const EMBEDDABLE_CHANNELS = 3;

/** Thrown when a pixel buffer is malformed or accessed out of bounds. */
export class PixelBufferError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'PixelBufferError';
  }
}

/** Type guard: is `value` a supported channel count (3 or 4)? */
export function isChannelCount(value: number): value is ChannelCount {
  return value === 3 || value === 4;
}

/**
 * Validate that a pixel buffer is internally consistent. Throws
 * `PixelBufferError` if the dimensions, channel count, or backing-array length
 * disagree.
 */
export function assertValidPixelBuffer(buffer: PixelBuffer): void {
  const { data, width, height, channels } = buffer;

  if (!Number.isInteger(width) || width <= 0) {
    throw new PixelBufferError(`width must be a positive integer, got ${width}`);
  }
  if (!Number.isInteger(height) || height <= 0) {
    throw new PixelBufferError(`height must be a positive integer, got ${height}`);
  }
  if (!isChannelCount(channels)) {
    throw new PixelBufferError(`channels must be 3 or 4, got ${channels}`);
  }

  const expected = width * height * channels;
  if (data.length !== expected) {
    throw new PixelBufferError(
      `data length mismatch: expected ${expected} bytes ` +
        `(${width}x${height}x${channels}), got ${data.length}`,
    );
  }
}

/**
 * Construct a validated pixel buffer. Prefer this over a bare object literal so
 * the invariants are checked up front.
 */
export function createPixelBuffer(
  data: Uint8ClampedArray,
  width: number,
  height: number,
  channels: ChannelCount,
): PixelBuffer {
  const buffer: PixelBuffer = { data, width, height, channels };
  assertValidPixelBuffer(buffer);
  return buffer;
}

/**
 * Byte offset of the first channel of pixel `(x, y)`.
 *
 * All indexing goes through this stride-based helper — never hardcode a `* 4`.
 * Deriving the stride from `channels` is what lets 3-channel input and (later)
 * alpha embedding work without a multi-file refactor, GPU shaders included.
 */
export function pixelOffset(buffer: PixelBuffer, x: number, y: number): number {
  return (y * buffer.width + x) * buffer.channels;
}

function assertInBounds(buffer: PixelBuffer, x: number, y: number): void {
  if (!Number.isInteger(x) || x < 0 || x >= buffer.width) {
    throw new PixelBufferError(`x out of bounds: ${x} (width ${buffer.width})`);
  }
  if (!Number.isInteger(y) || y < 0 || y >= buffer.height) {
    throw new PixelBufferError(`y out of bounds: ${y} (height ${buffer.height})`);
  }
}

function assertChannel(buffer: PixelBuffer, channel: number): void {
  if (!Number.isInteger(channel) || channel < 0 || channel >= buffer.channels) {
    throw new PixelBufferError(
      `channel out of range: ${channel} (buffer has ${buffer.channels} channels)`,
    );
  }
}

/** Read a single channel value of pixel `(x, y)`. */
export function getChannel(buffer: PixelBuffer, x: number, y: number, channel: number): number {
  assertInBounds(buffer, x, y);
  assertChannel(buffer, channel);
  // The index is provably in range after the assertions above.
  return buffer.data[pixelOffset(buffer, x, y) + channel]!;
}

/**
 * Write a single channel value of pixel `(x, y)`. The value is clamped to
 * 0–255 automatically by the underlying `Uint8ClampedArray`.
 */
export function setChannel(
  buffer: PixelBuffer,
  x: number,
  y: number,
  channel: number,
  value: number,
): void {
  assertInBounds(buffer, x, y);
  assertChannel(buffer, channel);
  buffer.data[pixelOffset(buffer, x, y) + channel] = value;
}

/**
 * Total number of channel samples available for embedding across the whole
 * image (RGB only). Algorithms multiply this by their bits-per-channel to
 * derive capacity; note it is independent of whether the input is RGB or RGBA.
 */
export function embeddableSampleCount(buffer: PixelBuffer): number {
  return buffer.width * buffer.height * EMBEDDABLE_CHANNELS;
}
