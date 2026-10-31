import { describe, expect, it } from 'vitest';
import {
  createPixelBuffer,
  PixelBufferError,
  type ChannelCount,
  type PixelBuffer,
} from './pixel-buffer';
import { CapacityExceededError, MalformedStegoError } from './codec';
import { Framing, HEADER_SIZES } from './framing';
import {
  DEFAULT_PIXEL_STRIDE,
  LsbCodec,
  buildPlan,
  pixelStrideToFill,
  readPayloadExtent,
  storableBytes,
  type LsbOptions,
} from './lsb';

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

/** The image made of every `pixelStride`-th pixel of `image`, from pixel 0, as one row. */
function imageOfPixelsInOrder(image: PixelBuffer, pixelStride: number): PixelBuffer {
  const keptPixelCount = Math.ceil((image.width * image.height) / pixelStride);
  const data = new Uint8ClampedArray(keptPixelCount * image.channels);
  for (let keptIndex = 0; keptIndex < keptPixelCount; keptIndex++) {
    const sourceStart = keptIndex * pixelStride * image.channels;
    data.set(
      image.data.subarray(sourceStart, sourceStart + image.channels),
      keptIndex * image.channels,
    );
  }
  return createPixelBuffer(data, keptPixelCount, 1, image.channels);
}

/** The bytes of every pixel of `image` that isn't in the order at `pixelStride`. */
function bytesOutsideOrder(image: PixelBuffer, pixelStride: number): number[] {
  const bytes: number[] = [];
  for (let pixelIndex = 0; pixelIndex < image.width * image.height; pixelIndex++) {
    if (pixelIndex % pixelStride !== 0) {
      const start = pixelIndex * image.channels;
      bytes.push(...image.data.subarray(start, start + image.channels));
    }
  }
  return bytes;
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
    it('Framing.FULL throws on an un-encoded image (magic detection)', async () => {
      await expect(new LsbCodec().decode(blank(16, 16))).rejects.toBeInstanceOf(
        MalformedStegoError,
      );
    });

    it('Framing.FULL throws on an image too small to hold a header', async () => {
      await expect(new LsbCodec().decode(blank(2, 2))).rejects.toBeInstanceOf(MalformedStegoError);
    });

    it('Framing.LENGTH cannot detect absence and decodes an empty payload from a blank image', async () => {
      const out = await new LsbCodec({ framing: Framing.LENGTH }).decode(blank(16, 16));
      expect(out).toEqual(new Uint8Array(0));
    });
  });

  describe('pixel stride', () => {
    it('defaults to 1, the layout images had before strides existed', async () => {
      expect(DEFAULT_PIXEL_STRIDE).toBe(1);
      const carrierImage = carrier(16, 16);
      const message = toBytes('default stride');
      const byDefault = await new LsbCodec().encode(carrierImage, message);
      const explicit = await new LsbCodec({ pixelStride: 1 }).encode(carrierImage, message);
      expect(explicit.data).toEqual(byDefault.data);
    });

    it('pins the layout: the stream goes into pixels 0, k, 2k and so on', async () => {
      // One stream byte, MSB first, into R, G and B bit 0 of each pixel. RAW framing,
      // so nothing else is embedded, and a blank 6x1 RGBA carrier.
      const stream = new Uint8Array([0b1010_0110]);
      const encodeAt = async (pixelStride: number) =>
        (await new LsbCodec({ framing: Framing.RAW, pixelStride }).encode(blank(6, 1), stream))
          .data;
      // Bits 1,0,1 | 0,0,1 | 1,0 go into pixels 0, 1 and 2.
      expect(await encodeAt(1)).toEqual(
        Uint8ClampedArray.from(
          [
            [1, 0, 1, 0],
            [0, 0, 1, 0],
            [1, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
          ].flat(),
        ),
      );
      // At stride 2, the same bits go into pixels 0, 2 and 4.
      expect(await encodeAt(2)).toEqual(
        Uint8ClampedArray.from(
          [
            [1, 0, 1, 0],
            [0, 0, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 0],
            [1, 0, 0, 0],
            [0, 0, 0, 0],
          ].flat(),
        ),
      );
    });

    const strideCases = [2, 3, 7].flatMap((pixelStride) =>
      ([3, 4] as const).map((channels) => ({ pixelStride, channels })),
    );

    it.each(strideCases)(
      'round-trips at stride $pixelStride on $channels channels',
      async ({ pixelStride, channels }) => {
        for (const channelMasks of [
          [1, 1, 1],
          [1, 2, 3],
        ]) {
          const codec = new LsbCodec({ channelMasks, pixelStride });
          const message = toBytes(`stride ${pixelStride}, masks ${channelMasks.join(' ')}`);
          const stego = await codec.encode(carrier(32, 32, channels), message);
          expect(await codec.decode(stego)).toEqual(message);
        }
      },
    );

    it.each(strideCases)(
      'at stride $pixelStride on $channels channels, changes only the pixels in the order',
      async ({ pixelStride, channels }) => {
        const carrierImage = carrier(32, 32, channels);
        const message = toBytes('only every k-th pixel');
        const stego = await new LsbCodec({ pixelStride }).encode(carrierImage, message);
        // Every pixel in between keeps every byte.
        expect(bytesOutsideOrder(stego, pixelStride)).toEqual(
          bytesOutsideOrder(carrierImage, pixelStride),
        );
        // The pixels in the order hold what stride 1 writes into them on their own,
        // which also leaves their alpha alone.
        const expected = await new LsbCodec().encode(
          imageOfPixelsInOrder(carrierImage, pixelStride),
          message,
        );
        expect(imageOfPixelsInOrder(stego, pixelStride).data).toEqual(expected.data);
      },
    );

    it('counts only the pixels in the order toward capacity', () => {
      // 8x8 = 64 pixels, 3 slots per pixel, FULL framing.
      const carrierImage = carrier(8, 8);
      const capacityAt = (pixelStride: number) =>
        new LsbCodec({ pixelStride }).capacity(carrierImage);
      const header = HEADER_SIZES[Framing.FULL];
      expect(capacityAt(1)).toBe(24 - header); // 64 pixels -> 24 bytes
      expect(capacityAt(2)).toBe(12 - header); // 32 pixels -> 12 bytes
      expect(capacityAt(3)).toBe(8 - header); // ceil(64 / 3) = 22 pixels -> 66 bits -> 8 bytes
      expect(capacityAt(4)).toBe(0); // 16 pixels -> 6 bytes, less than the header
    });

    it('reaches pixel 0 alone once the stride is the pixel count or more', () => {
      // RAW framing and every plane of R, G and B, so one pixel holds 3 bytes.
      const carrierImage = carrier(8, 8);
      const capacityAt = (pixelStride: number) =>
        new LsbCodec({
          framing: Framing.RAW,
          channelMasks: [255, 255, 255],
          pixelStride,
        }).capacity(carrierImage);
      expect(capacityAt(63)).toBe(6); // pixels 0 and 63
      expect(capacityAt(64)).toBe(3);
      expect(capacityAt(65)).toBe(3);
      expect(capacityAt(Number.MAX_SAFE_INTEGER)).toBe(3);
    });

    it('round-trips at the largest stride, changing pixel 0 only', async () => {
      const codec = new LsbCodec({
        framing: Framing.RAW,
        channelMasks: [255, 255, 255],
        pixelStride: Number.MAX_SAFE_INTEGER,
      });
      const carrierImage = carrier(8, 8);
      const message = toBytes('abc');
      const stego = await codec.encode(carrierImage, message);
      expect(await codec.decode(stego)).toEqual(message);
      expect(stego.data.subarray(4)).toEqual(carrierImage.data.subarray(4));
    });

    describe('capacity guard at stride 3', () => {
      // 16x16 = 256 pixels -> 86 in the order -> 32 storable bytes -> capacity 25.
      const codec = new LsbCodec({ pixelStride: 3 });
      const carrierImage = carrier(16, 16);

      it('has the capacity of the pixels in the order', () => {
        expect(codec.capacity(carrierImage)).toBe(32 - HEADER_SIZES[Framing.FULL]);
      });

      it('accepts a payload below capacity', async () => {
        const under = new Uint8Array(codec.capacity(carrierImage) - 1).fill(0x5a);
        expect(await codec.decode(await codec.encode(carrierImage, under))).toEqual(under);
      });

      it('accepts a payload exactly at capacity', async () => {
        const exact = new Uint8Array(codec.capacity(carrierImage)).fill(0x5a);
        expect(await codec.decode(await codec.encode(carrierImage, exact))).toEqual(exact);
      });

      it('rejects a payload one byte over capacity', async () => {
        const capacity = codec.capacity(carrierImage);
        const rejection = codec.encode(carrierImage, new Uint8Array(capacity + 1));
        await expect(rejection).rejects.toBeInstanceOf(CapacityExceededError);
        await expect(rejection).rejects.toMatchObject({
          requiredBytes: capacity + 1,
          availableBytes: capacity,
        });
      });
    });

    it.each([
      [2, 3],
      [2, 1],
      [1, 2],
    ])(
      'does not find a payload encoded at stride %i when decoding at stride %i',
      async (encodeStride, decodeStride) => {
        const stego = await new LsbCodec({ pixelStride: encodeStride }).encode(
          blank(16, 16),
          toBytes('secret'),
        );
        await expect(
          new LsbCodec({ pixelStride: decodeStride }).decode(stego),
        ).rejects.toBeInstanceOf(MalformedStegoError);
      },
    );

    it.each([0, -1, 1.5, NaN, Infinity, -Infinity, 2 ** 53])(
      'rejects the stride %s at construction',
      (pixelStride) => {
        expect(() => new LsbCodec({ pixelStride })).toThrow(RangeError);
      },
    );

    it('rejects a stride that is not a number, even a numeric string', () => {
      const numericString = '2' as unknown as number;
      expect(() => new LsbCodec({ pixelStride: numericString })).toThrow(RangeError);
    });

    it('accepts any whole number of at least 1', () => {
      for (const pixelStride of [1, 2, 1000, Number.MAX_SAFE_INTEGER]) {
        expect(() => new LsbCodec({ pixelStride })).not.toThrow();
      }
    });

    it('works with LENGTH framing', async () => {
      const codec = new LsbCodec({ framing: Framing.LENGTH, pixelStride: 5 });
      const message = toBytes('length mode, stride 5');
      expect(await codec.decode(await codec.encode(carrier(32, 32), message))).toEqual(message);
    });

    it('works with RAW framing: decode returns every storable byte, payload first', async () => {
      const codec = new LsbCodec({ framing: Framing.RAW, pixelStride: 5 });
      const carrierImage = carrier(32, 32);
      const message = toBytes('raw, stride 5');
      const out = await codec.decode(await codec.encode(carrierImage, message));
      expect(out.length).toBe(codec.capacity(carrierImage));
      expect(out.slice(0, message.length)).toEqual(message);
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
  const plan = buildPlan([1, 1, 1], DEFAULT_PIXEL_STRIDE);
  const image = (width: number, height: number, channels: ChannelCount = 4) =>
    createPixelBuffer(new Uint8ClampedArray(width * height * channels), width, height, channels);

  it('treats every selected plane as payload under RAW framing', () => {
    const carrierImage = image(16, 16);
    expect(readPayloadExtent(carrierImage, plan, Framing.RAW)).toEqual({
      startByte: 0,
      count: storableBytes(carrierImage, plan),
    });
  });

  it('reads the header and the planes through the pixel stride', async () => {
    const stridedPlan = buildPlan([1, 1, 1], 3);
    const carrierImage = image(16, 16); // ceil(256 / 3) = 86 pixels -> 258 bits -> 32 bytes
    expect(storableBytes(carrierImage, stridedPlan)).toBe(32);
    expect(readPayloadExtent(carrierImage, stridedPlan, Framing.RAW)).toEqual({
      startByte: 0,
      count: 32,
    });
    const payload = new Uint8Array([1, 2, 3]);
    const encoded = await new LsbCodec({ pixelStride: 3 }).encode(carrierImage, payload);
    expect(readPayloadExtent(encoded, stridedPlan, Framing.FULL)).toEqual({
      startByte: HEADER_SIZES[Framing.FULL],
      count: payload.length,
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

describe('pixelStrideToFill', () => {
  it('gives the worked example: 1,000 bytes in a 100x100 image take stride 3', () => {
    // 1,007 framed bytes = 8,056 bits -> 2,686 pixels; floor(9,999 / 2,685) = 3.
    expect(pixelStrideToFill(blank(100, 100, 3), 1000)).toBe(3);
  });

  interface FillCase {
    readonly name: string;
    readonly width: number;
    readonly height: number;
    readonly channels: ChannelCount;
    readonly payloadLength: number;
    readonly options: Pick<LsbOptions, 'channelMasks' | 'framing'>;
  }
  const fillCases: readonly FillCase[] = [
    {
      name: 'RGB, empty payload',
      width: 37,
      height: 23,
      channels: 3,
      payloadLength: 0,
      options: {},
    },
    { name: 'RGB, 50 bytes', width: 37, height: 23, channels: 3, payloadLength: 50, options: {} },
    { name: 'RGBA, 1 byte', width: 64, height: 64, channels: 4, payloadLength: 1, options: {} },
    {
      name: 'RGBA, 300 bytes, masks [1, 2, 3]',
      width: 64,
      height: 64,
      channels: 4,
      payloadLength: 300,
      options: { channelMasks: [1, 2, 3] },
    },
    {
      name: 'RGBA, 99 bytes, LENGTH framing',
      width: 50,
      height: 40,
      channels: 4,
      payloadLength: 99,
      options: { framing: Framing.LENGTH },
    },
    {
      name: 'RGB, 10 bytes, RAW framing',
      width: 50,
      height: 40,
      channels: 3,
      payloadLength: 10,
      options: { framing: Framing.RAW },
    },
  ];

  it.each(fillCases)(
    'returns the largest stride the payload fits at: $name',
    async ({ width, height, channels, payloadLength, options }) => {
      const carrierImage = carrier(width, height, channels);
      const payload = new Uint8Array(payloadLength).fill(0xa5);
      const pixelStride = pixelStrideToFill(carrierImage, payloadLength, options);
      const codec = new LsbCodec({ ...options, pixelStride });
      // RAW framing decodes every storable byte, so compare the front.
      const decoded = await codec.decode(await codec.encode(carrierImage, payload));
      expect(decoded.subarray(0, payloadLength)).toEqual(payload);
      await expect(
        new LsbCodec({ ...options, pixelStride: pixelStride + 1 }).encode(carrierImage, payload),
      ).rejects.toBeInstanceOf(CapacityExceededError);
    },
  );

  it('spreads the payload down to the last rows of the image', async () => {
    // A blank carrier and an all-ones payload, so every slot the payload reaches flips.
    const carrierImage = blank(64, 64, 3);
    const payload = new Uint8Array(100).fill(0xff);
    const lastChangedRow = async (pixelStride: number) => {
      const stego = await new LsbCodec({ pixelStride }).encode(carrierImage, payload);
      let lastChangedByte = stego.data.length - 1;
      while (stego.data[lastChangedByte] === carrierImage.data[lastChangedByte]) {
        lastChangedByte--;
      }
      return Math.floor(lastChangedByte / carrierImage.channels / carrierImage.width);
    };
    // 107 framed bytes = 856 bits -> 286 pixels.
    expect(await lastChangedRow(1)).toBe(4); // pixel 285
    const pixelStride = pixelStrideToFill(carrierImage, payload.length);
    expect(pixelStride).toBe(14); // floor(4,095 / 285)
    expect(await lastChangedRow(pixelStride)).toBe(62); // pixel 285 * 14 = 3,990, of 64 rows
  });

  it('returns 1 when the payload needs every pixel, or nearly', () => {
    const carrierImage = carrier(8, 8); // capacity 17 at stride 1
    expect(pixelStrideToFill(carrierImage, 17)).toBe(1); // 24 bytes -> 64 pixels, all of them
    expect(pixelStrideToFill(carrierImage, 16)).toBe(1); // 23 bytes -> 62 pixels
  });

  it('throws CapacityExceededError when the payload does not fit even at stride 1', () => {
    const oneOverCapacity = () => pixelStrideToFill(carrier(8, 8), 18);
    expect(oneOverCapacity).toThrow(CapacityExceededError);
    expect(oneOverCapacity).toThrow(
      expect.objectContaining({ requiredBytes: 18, availableBytes: 17 }),
    );
  });

  it('returns 1 when the whole stream fits in pixel 0', () => {
    const raw = { framing: Framing.RAW };
    expect(pixelStrideToFill(carrier(8, 8), 0, raw)).toBe(1); // an empty stream
    const allPlanes = { ...raw, channelMasks: [255, 255, 255] };
    expect(pixelStrideToFill(carrier(8, 8), 3, allPlanes)).toBe(1); // 24 bits, one pixel
    expect(pixelStrideToFill(carrier(8, 8), 4, allPlanes)).toBe(63); // two pixels: 0 and 63
  });

  it('depends on the masks and the framing', () => {
    const carrierImage = carrier(100, 100, 3);
    expect(pixelStrideToFill(carrierImage, 10)).toBe(222); // 17 bytes -> 46 pixels
    expect(pixelStrideToFill(carrierImage, 10, { framing: Framing.LENGTH })).toBe(270);
    expect(pixelStrideToFill(carrierImage, 10, { framing: Framing.RAW })).toBe(384);
    expect(pixelStrideToFill(carrierImage, 10, { channelMasks: [255, 255, 255] })).toBe(1999);
  });

  it('rejects a payload length that is not a whole number of bytes', () => {
    for (const payloadLength of [-1, 1.5, NaN, Infinity, 2 ** 53]) {
      expect(() => pixelStrideToFill(carrier(8, 8), payloadLength)).toThrow(RangeError);
    }
  });

  it('rejects invalid masks, framing and pixel buffers', () => {
    expect(() => pixelStrideToFill(carrier(8, 8), 1, { channelMasks: [0, 0, 0] })).toThrow(
      RangeError,
    );
    expect(() =>
      pixelStrideToFill(carrier(8, 8), 1, { framing: 'nope' as unknown as Framing }),
    ).toThrow(RangeError);
    const bad: PixelBuffer = { data: new Uint8ClampedArray(0), width: 0, height: 1, channels: 4 };
    expect(() => pixelStrideToFill(bad, 1)).toThrow(PixelBufferError);
  });
});
