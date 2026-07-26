import { describe, expect, it } from 'vitest';
import {
  createPixelBuffer,
  PixelBufferError,
  type ChannelCount,
  type PixelBuffer,
} from './pixel-buffer';
import { CapacityExceededError, MalformedStegoError } from './codec';
import { Framing, HEADER_SIZES } from './framing';
import { LsbCodec } from './lsb';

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
      const image = carrier(16, 16);
      const message = toBytes('raw bytes');
      const out = await codec.decode(await codec.encode(image, message));
      expect(out.length).toBe(codec.capacity(image));
      expect(out.slice(0, message.length)).toEqual(message);
    });

    it('capacity reflects the header overhead of each framing', () => {
      const image = carrier(8, 8); // default masks -> 3 bits/pixel -> 24 storable bytes
      expect(new LsbCodec({ framing: Framing.FULL }).capacity(image)).toBe(
        24 - HEADER_SIZES[Framing.FULL],
      );
      expect(new LsbCodec({ framing: Framing.LENGTH }).capacity(image)).toBe(
        24 - HEADER_SIZES[Framing.LENGTH],
      );
      expect(new LsbCodec({ framing: Framing.RAW }).capacity(image)).toBe(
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
      const image = carrier(8, 8); // 64 pixels, full framing (7-byte header)
      expect(new LsbCodec({ channelMasks: [1, 1, 1] }).capacity(image)).toBe(
        24 - HEADER_SIZES[Framing.FULL],
      ); // 3 bits/px
      expect(new LsbCodec({ channelMasks: [1, 2, 3] }).capacity(image)).toBe(
        32 - HEADER_SIZES[Framing.FULL],
      ); // 4 bits/px
      expect(new LsbCodec({ channelMasks: [3, 3, 3] }).capacity(image)).toBe(
        48 - HEADER_SIZES[Framing.FULL],
      ); // 6 bits/px
      expect(new LsbCodec({ channelMasks: [255, 255, 255] }).capacity(image)).toBe(
        192 - HEADER_SIZES[Framing.FULL],
      ); // 24 bits/px
      expect(new LsbCodec({ channelMasks: [7, 0, 0] }).capacity(image)).toBe(
        24 - HEADER_SIZES[Framing.FULL],
      ); // 3 bits/px, red only
    });

    it('touches only the selected planes of each channel and leaves alpha byte-exact', async () => {
      const image = carrier(16, 16);
      const masks: [number, number, number] = [1, 2, 4]; // R bit0, G bit1, B bit2
      const stego = await new LsbCodec({ channelMasks: masks }).encode(image, toBytes('fidelity'));
      const keep = [~masks[0] & 0xff, ~masks[1] & 0xff, ~masks[2] & 0xff];
      for (let i = 0; i < stego.data.length; i++) {
        const channel = i % 4;
        if (channel === 3) {
          expect(stego.data[i]).toBe(image.data[i]); // alpha untouched
        } else {
          expect(stego.data[i]! & keep[channel]!).toBe(image.data[i]! & keep[channel]!);
        }
      }
    });

    it('leaves an unused channel (mask 0) completely untouched', async () => {
      const image = carrier(16, 16);
      const stego = await new LsbCodec({ channelMasks: [1, 0, 1] }).encode(
        image,
        toBytes('no green'),
      );
      for (let i = 1; i < stego.data.length; i += 4) {
        expect(stego.data[i]).toBe(image.data[i]); // every green byte identical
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
    it('accepts exactly capacity and rejects one byte over', async () => {
      const codec = new LsbCodec();
      const image = carrier(8, 8);
      const exact = new Uint8Array(codec.capacity(image)).fill(0x5a);
      expect(await codec.decode(await codec.encode(image, exact))).toEqual(exact);
      await expect(
        codec.encode(image, new Uint8Array(codec.capacity(image) + 1)),
      ).rejects.toBeInstanceOf(CapacityExceededError);
    });

    it('rejects even an empty payload when the carrier cannot hold the header', async () => {
      const codec = new LsbCodec(); // FULL framing -> 7-byte header
      const tiny = blank(2, 2); // 12 slots -> floor(12/8) = 1 storable byte < 7
      expect(codec.capacity(tiny)).toBe(0);
      await expect(codec.encode(tiny, new Uint8Array(0))).rejects.toBeInstanceOf(
        CapacityExceededError,
      );
    });

    it('capacity() rejects a malformed buffer instead of returning NaN', () => {
      const bad: PixelBuffer = { data: new Uint8ClampedArray(0), width: 0, height: 1, channels: 4 };
      expect(() => new LsbCodec().capacity(bad)).toThrow(PixelBufferError);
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

  it('is stateless across instances with matching config', async () => {
    const message = toBytes('stateless');
    const stego = await new LsbCodec().encode(carrier(16, 16), message);
    expect(await new LsbCodec().decode(stego)).toEqual(message);
  });
});

describe('framing header sizes (wire format)', () => {
  it('pins the byte size of each framing header', () => {
    expect(HEADER_SIZES[Framing.FULL]).toBe(7); // magic(2) + version(1) + length(4)
    expect(HEADER_SIZES[Framing.LENGTH]).toBe(4); // length(4)
    expect(HEADER_SIZES[Framing.RAW]).toBe(0);
  });
});
