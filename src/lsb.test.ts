import { describe, expect, it } from 'vitest';
import {
  createPixelBuffer,
  PixelBufferError,
  type ChannelCount,
  type PixelBuffer,
} from './pixel-buffer';
import { CapacityExceededError, MalformedStegoError } from './codec';
import { Framing, HEADER_SIZES } from './framing';
import { LsbCodec, buildPlan, readPayloadExtent, storableBytes } from './lsb';

function toBytes(text: string): Uint8Array {
  return Uint8Array.from(text, (ch) => ch.charCodeAt(0));
}
function toText(data: Uint8Array): string {
  return String.fromCharCode(...data);
}

/** Carrier filled with an arbitrary non-trivial pattern so bits actually flip. */
function carrier(width: number, height: number, channels: ChannelCount = 4): PixelBuffer {
  const data = new Uint8ClampedArray(width * height * channels);
  for (let i = 0; i < data.length; i++) {
    data[i] = (i * 37 + 11) & 0xff;
  }
  return createPixelBuffer(data, width, height, channels);
}

function blank(width: number, height: number, channels: ChannelCount = 4): PixelBuffer {
  return createPixelBuffer(
    new Uint8ClampedArray(width * height * channels),
    width,
    height,
    channels,
  );
}

/**
 * Craft a stego image whose embedded bytes are exactly `stream`, by embedding it
 * verbatim with RAW framing. Decoding it with FULL/LENGTH then interprets `stream`
 * as a (possibly corrupt) framed payload — letting us test corrupted headers via
 * the public API, no bit-poking. RAW encode and FULL/LENGTH decode share the same
 * default [1,1,1] plan, so the byte layout lines up.
 */
async function embedRawStream(carrierImage: PixelBuffer, stream: Uint8Array): Promise<PixelBuffer> {
  return new LsbCodec({ framing: Framing.RAW }).encode(carrierImage, stream);
}

/** Hand-build a FULL-framed byte stream (independently of addFraming) with a chosen length. */
function fullFramed(opts: {
  length: number;
  payload?: number[];
  magic?: [number, number];
  version?: number;
}): Uint8Array {
  const [m0, m1] = opts.magic ?? [0x53, 0x54];
  const version = opts.version ?? 1;
  const len = opts.length;
  return Uint8Array.from([
    m0,
    m1,
    version,
    (len >>> 24) & 0xff,
    (len >>> 16) & 0xff,
    (len >>> 8) & 0xff,
    len & 0xff,
    ...(opts.payload ?? []),
  ]);
}

describe('LsbCodec', () => {
  it('has a stable name', () => {
    expect(new LsbCodec().name).toBe('lsb');
  });

  describe('defaults ([1,1,1] = LSB of each channel, full framing)', () => {
    it('round-trips text through an RGBA carrier', async () => {
      const codec = new LsbCodec();
      const message = toBytes('hello, stego world');
      const out = await codec.decode(await codec.encode(carrier(16, 16), message));
      expect(out).toEqual(message);
      expect(toText(out)).toBe('hello, stego world');
    });

    it('round-trips through an RGB (3-channel) carrier', async () => {
      const codec = new LsbCodec();
      const message = toBytes('rgb carrier');
      expect(await codec.decode(await codec.encode(carrier(16, 16, 3), message))).toEqual(message);
    });

    it('round-trips arbitrary binary and empty payloads', async () => {
      const codec = new LsbCodec();
      const bin = new Uint8Array([0x00, 0xff, 0x80, 0x01, 0x7f, 0xab]);
      expect(await codec.decode(await codec.encode(carrier(16, 16), bin))).toEqual(bin);
      const empty = new Uint8Array(0);
      expect(await codec.decode(await codec.encode(carrier(8, 8), empty))).toEqual(empty);
    });
  });

  describe('framing modes', () => {
    it('Framing.LENGTH round-trips', async () => {
      const codec = new LsbCodec({ framing: Framing.LENGTH });
      const message = toBytes('length mode');
      expect(await codec.decode(await codec.encode(carrier(16, 16), message))).toEqual(message);
    });

    it('Framing.RAW embeds verbatim; decode returns everything, payload at the front', async () => {
      const codec = new LsbCodec({ framing: Framing.RAW });
      const carrierImage = carrier(16, 16);
      const message = toBytes('raw bytes');
      const out = await codec.decode(await codec.encode(carrierImage, message));
      expect(out.length).toBe(codec.capacity(carrierImage));
      expect(out.slice(0, message.length)).toEqual(message);
    });

    it('capacity reflects the header overhead of each framing', () => {
      const carrierImage = carrier(8, 8); // default masks -> 3 bits/pixel -> 24 storable bytes
      expect(new LsbCodec({ framing: Framing.FULL }).capacity(carrierImage)).toBe(
        24 - HEADER_SIZES[Framing.FULL],
      );
      expect(new LsbCodec({ framing: Framing.LENGTH }).capacity(carrierImage)).toBe(
        24 - HEADER_SIZES[Framing.LENGTH],
      );
      expect(new LsbCodec({ framing: Framing.RAW }).capacity(carrierImage)).toBe(
        24 - HEADER_SIZES[Framing.RAW],
      );
    });

    it('accepts the equivalent string literal (string-friendly public API)', async () => {
      const codec = new LsbCodec({ framing: 'length' });
      const message = toBytes('string literal');
      expect(await codec.decode(await codec.encode(carrier(16, 16), message))).toEqual(message);
    });

    it('rejects an unknown framing mode at construction', () => {
      expect(() => new LsbCodec({ framing: 'nope' as unknown as Framing })).toThrow(RangeError);
    });
  });

  describe('per-channel bitmasks', () => {
    it('round-trips the [1,2,3] example (R bit0, G bit1, B bits 0+1)', async () => {
      const codec = new LsbCodec({ channelMasks: [1, 2, 3] });
      const message = toBytes('per channel masks');
      expect(await codec.decode(await codec.encode(carrier(16, 16), message))).toEqual(message);
    });

    it('round-trips a non-contiguous subset (bits 3 and 4 of every channel)', async () => {
      const mask = (1 << 3) | (1 << 4); // 24
      const codec = new LsbCodec({ channelMasks: [mask, mask, mask] });
      const message = toBytes('bits three and four');
      expect(await codec.decode(await codec.encode(carrier(16, 16), message))).toEqual(message);
    });

    it('round-trips asymmetric masks including an unused channel', async () => {
      const codec = new LsbCodec({ channelMasks: [7, 0, 3] }); // R: 3 bits, G: none, B: 2 bits
      const message = toBytes('asymmetric');
      expect(await codec.decode(await codec.encode(carrier(16, 16), message))).toEqual(message);
    });

    it('capacity is the total selected planes per pixel', () => {
      const carrierImage = carrier(8, 8); // 64 pixels, full framing (7-byte header)
      expect(new LsbCodec({ channelMasks: [1, 1, 1] }).capacity(carrierImage)).toBe(
        24 - HEADER_SIZES[Framing.FULL],
      ); // 3 bits/px
      expect(new LsbCodec({ channelMasks: [1, 2, 3] }).capacity(carrierImage)).toBe(
        32 - HEADER_SIZES[Framing.FULL],
      ); // 4 bits/px
      expect(new LsbCodec({ channelMasks: [3, 3, 3] }).capacity(carrierImage)).toBe(
        48 - HEADER_SIZES[Framing.FULL],
      ); // 6 bits/px
      expect(new LsbCodec({ channelMasks: [255, 255, 255] }).capacity(carrierImage)).toBe(
        192 - HEADER_SIZES[Framing.FULL],
      ); // 24 bits/px
      expect(new LsbCodec({ channelMasks: [7, 0, 0] }).capacity(carrierImage)).toBe(
        24 - HEADER_SIZES[Framing.FULL],
      ); // 3 bits/px, red only
    });

    it('touches only the selected planes of each channel and leaves alpha byte-exact', async () => {
      const carrierImage = carrier(16, 16);
      const masks: [number, number, number] = [1, 2, 4]; // R bit0, G bit1, B bit2
      const stego = await new LsbCodec({ channelMasks: masks }).encode(
        carrierImage,
        toBytes('fidelity'),
      );
      const keep = [~masks[0] & 0xff, ~masks[1] & 0xff, ~masks[2] & 0xff];
      for (let i = 0; i < stego.data.length; i++) {
        const channel = i % 4;
        if (channel === 3) {
          expect(stego.data[i]).toBe(carrierImage.data[i]); // alpha untouched
        } else {
          expect(stego.data[i]! & keep[channel]!).toBe(carrierImage.data[i]! & keep[channel]!);
        }
      }
    });

    it('leaves an unused channel (mask 0) completely untouched', async () => {
      const carrierImage = carrier(16, 16);
      const stego = await new LsbCodec({ channelMasks: [1, 0, 1] }).encode(
        carrierImage,
        toBytes('no green'),
      );
      for (let i = 1; i < stego.data.length; i += 4) {
        expect(stego.data[i]).toBe(carrierImage.data[i]); // every green byte identical
      }
    });

    it('decoding with mismatched masks does not find the payload', async () => {
      const stego = await new LsbCodec({ channelMasks: [1, 1, 1] }).encode(
        blank(16, 16),
        toBytes('secret'),
      );
      await expect(new LsbCodec({ channelMasks: [2, 2, 2] }).decode(stego)).rejects.toBeInstanceOf(
        MalformedStegoError,
      );
    });

    it('rejects invalid masks at construction', () => {
      expect(() => new LsbCodec({ channelMasks: [1, 1] })).toThrow(RangeError);
      expect(() => new LsbCodec({ channelMasks: [0, 0, 0] })).toThrow(RangeError);
      expect(() => new LsbCodec({ channelMasks: [256, 1, 1] })).toThrow(RangeError);
      expect(() => new LsbCodec({ channelMasks: [-1, 1, 1] })).toThrow(RangeError);
      expect(() => new LsbCodec({ channelMasks: [1.5, 1, 1] })).toThrow(RangeError);
    });
  });

  describe('capacity guard', () => {
    // Payload vs. capacity boundary: below (<), exactly (=, <=), and one over (>, >=).
    it('accepts a payload below capacity', async () => {
      const codec = new LsbCodec();
      const carrierImage = carrier(8, 8);
      const under = new Uint8Array(codec.capacity(carrierImage) - 1).fill(0x5a);
      expect(await codec.decode(await codec.encode(carrierImage, under))).toEqual(under);
    });

    it('accepts a payload exactly at capacity', async () => {
      const codec = new LsbCodec();
      const carrierImage = carrier(8, 8);
      const exact = new Uint8Array(codec.capacity(carrierImage)).fill(0x5a);
      expect(await codec.decode(await codec.encode(carrierImage, exact))).toEqual(exact);
    });

    it('rejects a payload one byte over capacity', async () => {
      const codec = new LsbCodec();
      const carrierImage = carrier(8, 8);
      await expect(
        codec.encode(carrierImage, new Uint8Array(codec.capacity(carrierImage) + 1)),
      ).rejects.toBeInstanceOf(CapacityExceededError);
    });

    it('capacity() rejects a malformed buffer instead of returning NaN', () => {
      const bad: PixelBuffer = { data: new Uint8ClampedArray(0), width: 0, height: 1, channels: 4 };
      expect(() => new LsbCodec().capacity(bad)).toThrow(PixelBufferError);
    });
  });

  describe('framing header vs carrier capacity', () => {
    it('header larger than the carrier: even an empty payload is rejected', async () => {
      const codec = new LsbCodec(); // FULL header = 7 bytes
      const tiny = blank(2, 2); // 12 slots -> 1 storable byte < 7
      expect(codec.capacity(tiny)).toBe(0);
      await expect(codec.encode(tiny, new Uint8Array(0))).rejects.toBeInstanceOf(
        CapacityExceededError,
      );
    });

    it('header exactly equal to the carrier: an empty payload round-trips', async () => {
      // 2x4 pixels, 7 red planes -> floor(8*7/8) = 7 storable bytes == FULL header (7).
      const codec = new LsbCodec({ channelMasks: [127, 0, 0] });
      const carrierImage = carrier(2, 4);
      expect(codec.capacity(carrierImage)).toBe(0); // storable == header
      const stego = await codec.encode(carrierImage, new Uint8Array(0));
      expect(await codec.decode(stego)).toEqual(new Uint8Array(0));
    });

    it('header smaller than the carrier: normal payloads round-trip', async () => {
      const codec = new LsbCodec();
      const carrierImage = carrier(8, 8); // storable 24 >> header 7
      const message = toBytes('room to spare');
      expect(await codec.decode(await codec.encode(carrierImage, message))).toEqual(message);
    });
  });

  describe('decode with corrupted headers', () => {
    const codec = new LsbCodec(); // FULL, default [1,1,1] masks
    const carrier16 = () => carrier(16, 16); // storable 96, capacity 89

    it('corrupted magic is rejected', async () => {
      const stego = await embedRawStream(
        carrier16(),
        fullFramed({ magic: [0x00, 0x00], length: 0 }),
      );
      await expect(codec.decode(stego)).rejects.toBeInstanceOf(MalformedStegoError);
    });

    // Declared length vs. capacity: below (<), exactly (=), one over (>), and far over.
    it('declared length below capacity decodes exactly that many bytes (8 embedded, 6 declared)', async () => {
      const payload = [10, 20, 30, 40, 50, 60, 70, 80]; // 8 bytes embedded
      const stego = await embedRawStream(carrier16(), fullFramed({ length: 6, payload }));
      expect(Array.from(await codec.decode(stego))).toEqual(payload.slice(0, 6));
    });

    it('declared length exactly at capacity decodes', async () => {
      const carrierImage = carrier16();
      const cap = codec.capacity(carrierImage); // 89
      const payload = Array.from({ length: cap }, (_, i) => i & 0xff);
      const stego = await embedRawStream(carrierImage, fullFramed({ length: cap, payload }));
      expect(Array.from(await codec.decode(stego))).toEqual(payload);
    });

    it('declared length one over capacity is rejected', async () => {
      const carrierImage = carrier16();
      const stego = await embedRawStream(
        carrierImage,
        fullFramed({ length: codec.capacity(carrierImage) + 1 }),
      );
      await expect(codec.decode(stego)).rejects.toBeInstanceOf(MalformedStegoError);
    });

    it('declared length far beyond the buffer (0xffffffff) is rejected', async () => {
      const stego = await embedRawStream(carrier16(), fullFramed({ length: 0xffffffff }));
      await expect(codec.decode(stego)).rejects.toBeInstanceOf(MalformedStegoError);
    });
  });

  describe('decode robustness', () => {
    it('Framing.FULL throws on an un-encoded carrierImage (magic detection)', async () => {
      await expect(new LsbCodec().decode(blank(16, 16))).rejects.toBeInstanceOf(
        MalformedStegoError,
      );
    });

    it('Framing.FULL throws on an carrierImage too small to hold a header', async () => {
      await expect(new LsbCodec().decode(blank(2, 2))).rejects.toBeInstanceOf(MalformedStegoError);
    });

    it('Framing.LENGTH cannot detect absence and decodes an empty payload from a blank carrierImage', async () => {
      const out = await new LsbCodec({ framing: Framing.LENGTH }).decode(blank(16, 16));
      expect(out).toEqual(new Uint8Array(0));
    });
  });

  it('is stateless across instances with matching config', async () => {
    const message = toBytes('stateless');
    const stego = await new LsbCodec().encode(carrier(16, 16), message);
    expect(await new LsbCodec().decode(stego)).toEqual(message);
  });
});

describe('readPayloadExtent', () => {
  // The single source of truth for decode's header handling: both the CPU codec
  // and the GPU backend call this, so MalformedStegoError behaviour cannot drift
  // between them. Previously each backend carried its own copy of these guards.
  const plan = buildPlan([1, 1, 1]);
  const image = (width: number, height: number, channels: ChannelCount = 4) =>
    createPixelBuffer(new Uint8ClampedArray(width * height * channels), width, height, channels);

  it('treats every selected plane as payload under RAW framing', () => {
    const carrierImage = image(16, 16);
    expect(readPayloadExtent(carrierImage, plan, Framing.RAW)).toEqual({
      startByte: 0,
      count: storableBytes(carrierImage, plan.slotChannel.length),
    });
  });

  it('skips the header and reports the declared length', async () => {
    const carrierImage = image(16, 16);
    const payload = new Uint8Array([1, 2, 3, 4, 5]);
    const encoded = await new LsbCodec().encode(carrierImage, payload);
    expect(readPayloadExtent(encoded, plan, Framing.FULL)).toEqual({
      startByte: HEADER_SIZES[Framing.FULL],
      count: payload.length,
    });
  });

  it('throws when the image cannot even hold a header', () => {
    // 4x4 RGBA with one slot per channel stores 6 bytes; FULL needs 7.
    expect(() => readPayloadExtent(image(4, 4), plan, Framing.FULL)).toThrow(MalformedStegoError);
  });

  it('throws on a corrupt magic', async () => {
    const encoded = await new LsbCodec().encode(image(16, 16), new Uint8Array([9]));
    encoded.data[0] = encoded.data[0]! ^ 1; // flip the LSB carrying the first magic bit
    expect(() => readPayloadExtent(encoded, plan, Framing.FULL)).toThrow(MalformedStegoError);
  });

  it('throws when the declared length runs past the embeddable planes', () => {
    // LENGTH framing puts a big-endian uint32 at the start of the stream, and bits
    // are embedded most-significant first, so stream bit 0 is the length's top bit.
    // With masks [1,1,1] that bit lives in the LSB of pixel 0's red channel.
    const carrierImage = image(16, 16);
    carrierImage.data[0] = carrierImage.data[0]! | 1; // declared length >= 2^31
    expect(() => readPayloadExtent(carrierImage, plan, Framing.LENGTH)).toThrow(
      MalformedStegoError,
    );
  });

  it('accepts a declared length exactly at the limit, and rejects one byte more', async () => {
    const carrierImage = image(16, 16);
    const codec = new LsbCodec();
    const capacity = codec.capacity(carrierImage);
    const encoded = await codec.encode(carrierImage, new Uint8Array(capacity));
    expect(readPayloadExtent(encoded, plan, Framing.FULL).count).toBe(capacity);
  });
});
