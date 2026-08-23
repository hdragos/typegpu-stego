import { describe, expect, it } from 'vitest';
import { createPixelBuffer, embeddableSampleCount, type PixelBuffer } from './pixel-buffer';
import {
  CapacityExceededError,
  MalformedStegoError,
  StegoError,
  type Payload,
  type StegoCodec,
} from './codec';

/**
 * A throwaway codec used only to prove the interface is implementable and to
 * exercise the shared error paths. Real algorithms live in their own modules.
 */
class MockCodec implements StegoCodec {
  readonly name = 'mock';

  capacity(carrierImage: PixelBuffer): number {
    return Math.floor(embeddableSampleCount(carrierImage) / 8);
  }

  async encode(carrierImage: PixelBuffer, payload: Payload): Promise<PixelBuffer> {
    const available = this.capacity(carrierImage);
    if (payload.length > available) {
      throw new CapacityExceededError(payload.length, available);
    }
    // Immutable: operate on a copy, never the caller's buffer.
    return { ...carrierImage, data: new Uint8ClampedArray(carrierImage.data) };
  }

  async decode(carrierImage: PixelBuffer): Promise<Payload> {
    if (carrierImage.channels < 3) {
      throw new MalformedStegoError();
    }
    return new Uint8Array();
  }
}

function carrierImage(w: number, h: number, channels: 3 | 4 = 4): PixelBuffer {
  return createPixelBuffer(new Uint8ClampedArray(w * h * channels), w, h, channels);
}

describe('StegoCodec interface (via MockCodec)', () => {
  it('is implementable and exposes a stable name', () => {
    const codec: StegoCodec = new MockCodec();
    expect(codec.name).toBe('mock');
  });

  it('encode returns a new buffer without mutating the input', async () => {
    const codec = new MockCodec();
    const carrier = carrierImage(4, 4);
    const result = await codec.encode(carrier, new Uint8Array([1, 2, 3]));
    expect(result.data).not.toBe(carrier.data);
    expect(result.width).toBe(carrier.width);
    expect(result.height).toBe(carrier.height);
    expect(result.channels).toBe(carrier.channels);
  });

  it('encode rejects when the payload exceeds capacity', async () => {
    const codec = new MockCodec();
    const carrier = carrierImage(2, 2); // capacity = floor(2 * 2 * 3 / 8) = 1 byte
    await expect(codec.encode(carrier, new Uint8Array(2))).rejects.toBeInstanceOf(
      CapacityExceededError,
    );
  });

  it('decode resolves to a payload', async () => {
    const codec = new MockCodec();
    const out = await codec.decode(carrierImage(2, 2));
    expect(out).toBeInstanceOf(Uint8Array);
  });
});

describe('error hierarchy', () => {
  it('CapacityExceededError carries the sizes and extends StegoError', () => {
    const err = new CapacityExceededError(10, 4);
    expect(err.requiredBytes).toBe(10);
    expect(err.availableBytes).toBe(4);
    expect(err).toBeInstanceOf(StegoError);
    expect(err).toBeInstanceOf(Error);
    expect(err.name).toBe('CapacityExceededError');
    expect(err.message).toContain('10');
    expect(err.message).toContain('4');
  });

  it('MalformedStegoError has a default message and extends StegoError', () => {
    const err = new MalformedStegoError();
    expect(err).toBeInstanceOf(StegoError);
    expect(err.name).toBe('MalformedStegoError');
    expect(err.message).toMatch(/no valid embedded payload/);
  });
});
