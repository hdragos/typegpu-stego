import { describe, expect, it } from 'vitest';
import {
  CHANNEL,
  EMBEDDABLE_CHANNELS,
  PixelBufferError,
  assertValidPixelBuffer,
  createPixelBuffer,
  embeddableSampleCount,
  getChannel,
  isChannelCount,
  pixelOffset,
  setChannel,
} from './pixel-buffer';

function rgba(width: number, height: number): Uint8ClampedArray {
  return new Uint8ClampedArray(width * height * 4);
}

function rgb(width: number, height: number): Uint8ClampedArray {
  return new Uint8ClampedArray(width * height * 3);
}

describe('createPixelBuffer / assertValidPixelBuffer', () => {
  it('accepts a well-formed RGBA buffer', () => {
    const buf = createPixelBuffer(rgba(2, 3), 2, 3, 4);
    expect(buf.width).toBe(2);
    expect(buf.height).toBe(3);
    expect(buf.channels).toBe(4);
  });

  it('accepts a well-formed RGB buffer', () => {
    const buf = createPixelBuffer(rgb(2, 3), 2, 3, 3);
    expect(buf.channels).toBe(3);
  });

  it('rejects a data length that disagrees with the dimensions', () => {
    expect(() => createPixelBuffer(new Uint8ClampedArray(10), 2, 3, 4)).toThrow(PixelBufferError);
  });

  it('rejects an unsupported channel count', () => {
    // 2 channels is not allowed; cast past the compile-time guard to test the runtime check.
    expect(() => createPixelBuffer(new Uint8ClampedArray(12), 2, 3, 2 as unknown as 3)).toThrow(
      PixelBufferError,
    );
  });

  it('rejects non-positive or non-integer dimensions', () => {
    expect(() => createPixelBuffer(rgba(1, 1), 0, 1, 4)).toThrow(PixelBufferError);
    expect(() => createPixelBuffer(new Uint8ClampedArray(0), -1, 1, 4)).toThrow(PixelBufferError);
    expect(() => createPixelBuffer(rgba(1, 1), 1.5, 1, 4)).toThrow(PixelBufferError);
  });

  it('is a no-op for an already-valid buffer', () => {
    const buf = createPixelBuffer(rgba(2, 2), 2, 2, 4);
    expect(() => assertValidPixelBuffer(buf)).not.toThrow();
  });
});

describe('isChannelCount', () => {
  it('recognises 3 and 4 only', () => {
    expect(isChannelCount(3)).toBe(true);
    expect(isChannelCount(4)).toBe(true);
    expect(isChannelCount(0)).toBe(false);
    expect(isChannelCount(1)).toBe(false);
    expect(isChannelCount(2)).toBe(false);
  });
});

describe('pixelOffset', () => {
  it('computes a row-major, stride-aware offset for RGBA', () => {
    const buf = createPixelBuffer(rgba(4, 4), 4, 4, 4);
    expect(pixelOffset(buf, 0, 0)).toBe(0);
    expect(pixelOffset(buf, 1, 0)).toBe(4);
    expect(pixelOffset(buf, 0, 1)).toBe(16);
    expect(pixelOffset(buf, 2, 1)).toBe(24);
  });

  it('uses the channel count as stride (RGB differs from RGBA)', () => {
    const buf = createPixelBuffer(rgb(4, 4), 4, 4, 3);
    expect(pixelOffset(buf, 1, 0)).toBe(3);
    expect(pixelOffset(buf, 0, 1)).toBe(12);
  });
});

describe('getChannel / setChannel', () => {
  it('round-trips a written value', () => {
    const buf = createPixelBuffer(rgba(3, 3), 3, 3, 4);
    setChannel(buf, 1, 2, CHANNEL.G, 200);
    expect(getChannel(buf, 1, 2, CHANNEL.G)).toBe(200);
  });

  it('clamps out-of-range writes to 0..255', () => {
    const buf = createPixelBuffer(rgba(1, 1), 1, 1, 4);
    setChannel(buf, 0, 0, CHANNEL.R, 300);
    expect(getChannel(buf, 0, 0, CHANNEL.R)).toBe(255);
    setChannel(buf, 0, 0, CHANNEL.R, -5);
    expect(getChannel(buf, 0, 0, CHANNEL.R)).toBe(0);
  });

  it('throws when x or y is out of bounds', () => {
    const buf = createPixelBuffer(rgba(2, 2), 2, 2, 4);
    expect(() => getChannel(buf, 2, 0, CHANNEL.R)).toThrow(PixelBufferError);
    expect(() => getChannel(buf, 0, -1, CHANNEL.R)).toThrow(PixelBufferError);
  });

  it('throws when the channel index exceeds the buffer channels', () => {
    const buf = createPixelBuffer(rgb(1, 1), 1, 1, 3);
    // Alpha does not exist on a 3-channel buffer.
    expect(() => getChannel(buf, 0, 0, CHANNEL.A)).toThrow(PixelBufferError);
    expect(() => setChannel(buf, 0, 0, CHANNEL.A, 1)).toThrow(PixelBufferError);
  });
});

describe('embeddableSampleCount', () => {
  it('counts RGB samples only, independent of input channel count', () => {
    const asRgba = createPixelBuffer(rgba(10, 10), 10, 10, 4);
    const asRgb = createPixelBuffer(rgb(10, 10), 10, 10, 3);
    expect(embeddableSampleCount(asRgba)).toBe(300);
    expect(embeddableSampleCount(asRgb)).toBe(300);
    expect(EMBEDDABLE_CHANNELS).toBe(3);
  });
});
