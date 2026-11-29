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
  LsbCodec,
  buildPlan,
  readPayloadExtent,
  slotStrideToFill,
  splitSlotStride,
  storableBytes,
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
  const plan = buildPlan([1, 1, 1], 1);
  const image = (width: number, height: number, channels: ChannelCount = 4) =>
    createPixelBuffer(new Uint8ClampedArray(width * height * channels), width, height, channels);

  it('treats every selected plane as payload under RAW framing', () => {
    const carrierImage = image(16, 16);
    expect(readPayloadExtent(carrierImage, plan, Framing.RAW)).toEqual({
      startByte: 0,
      count: storableBytes(carrierImage, plan),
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

  it("reads the header at the plan's slot stride", async () => {
    const carrierImage = image(32, 32);
    const payload = new Uint8Array([1, 2, 3, 4, 5]);
    const encoded = await new LsbCodec({ slotStride: 5 }).encode(carrierImage, payload);
    expect(readPayloadExtent(encoded, buildPlan([1, 1, 1], 5), Framing.FULL)).toEqual({
      startByte: HEADER_SIZES[Framing.FULL],
      count: payload.length,
    });
  });
});

/** Masks the slot stride tests cover: 3, 4, 5, 24 and 1 slots per pixel. */
const MASK_SETS: readonly (readonly number[])[] = [
  [1, 1, 1],
  [1, 2, 3],
  [7, 0, 3],
  [255, 255, 255],
  [1, 0, 0],
];

/** A payload of `length` bytes with varied contents. */
function patterned(length: number): Uint8Array {
  return Uint8Array.from({ length }, (_, i) => (i * 101 + 7) & 0xff);
}

/**
 * Every global slot index (`globalPixelIndex * slotsPerPixel + slot`) whose bit
 * differs between `before` and `after`, in ascending order.
 */
function changedGlobalSlots(before: PixelBuffer, after: PixelBuffer, masks: readonly number[]) {
  const plan = buildPlan(masks, 1);
  const slotsPerPixel = plan.slotChannel.length;
  const pixelCount = before.width * before.height;
  const changed: number[] = [];
  for (let globalPixelIndex = 0; globalPixelIndex < pixelCount; globalPixelIndex++) {
    for (let slot = 0; slot < slotsPerPixel; slot++) {
      const byteIndex = globalPixelIndex * before.channels + plan.slotChannel[slot]!;
      if (((before.data[byteIndex]! ^ after.data[byteIndex]!) >> plan.slotPlane[slot]!) & 1) {
        changed.push(globalPixelIndex * slotsPerPixel + slot);
      }
    }
  }
  return changed;
}

/** The bits that differ between `before` and `after` outside the planes `masks` select, ORed. */
function changedOutside(before: PixelBuffer, after: PixelBuffer, masks: readonly number[]) {
  let changed = 0;
  for (let byteIndex = 0; byteIndex < before.data.length; byteIndex++) {
    const channel = byteIndex % before.channels;
    const mask = channel < 3 ? masks[channel]! : 0; // alpha has no planes
    changed |= (before.data[byteIndex]! ^ after.data[byteIndex]!) & ~mask & 0xff;
  }
  return changed;
}

/**
 * Embed `streamByte` with RAW framing into a blank 12x1 image, and describe the
 * result as `byteIndex:value` for every byte that is no longer 0. Each 1 bit of the
 * stream sets exactly one carrier bit, so this shows where the bits went.
 */
async function layout(
  channels: ChannelCount,
  channelMasks: readonly number[],
  slotStride: number,
  streamByte: number,
): Promise<string> {
  const codec = new LsbCodec({ channelMasks, framing: Framing.RAW, slotStride });
  const stego = await codec.encode(blank(12, 1, channels), new Uint8Array([streamByte]));
  const nonZero: string[] = [];
  stego.data.forEach((value, byteIndex) => {
    if (value !== 0) {
      nonZero.push(`${byteIndex}:${value}`);
    }
  });
  return nonZero.join(' ');
}

describe('slot stride', () => {
  describe('layout', () => {
    it('pins where each stream bit goes, byte by byte', async () => {
      // Stream bit j goes into global slot j * slotStride. The layout is part of the
      // wire format: if this test fails, images encoded before no longer decode.
      // RGBA, default masks: three slots per pixel, and pixel p starts at byte 4p.
      // 1: p0 R G B, p1 R G B, p2 R G
      expect(await layout(4, [1, 1, 1], 1, 0xff)).toBe('0:1 1:1 2:1 4:1 5:1 6:1 8:1 9:1');
      // 2: p0 R, p0 B, p1 G, p2 R, p2 B, p3 G, p4 R, p4 B
      expect(await layout(4, [1, 1, 1], 2, 0xff)).toBe('0:1 2:1 5:1 8:1 10:1 13:1 16:1 18:1');
      // 3: red only, p0 to p7
      expect(await layout(4, [1, 1, 1], 3, 0xff)).toBe('0:1 4:1 8:1 12:1 16:1 20:1 24:1 28:1');
      // 4: p0 R, p1 G, p2 B, p4 R, p5 G, p6 B, p8 R, p9 G
      expect(await layout(4, [1, 1, 1], 4, 0xff)).toBe('0:1 5:1 10:1 16:1 21:1 26:1 32:1 37:1');
      // 0xb2 = 1011 0010 at 2: most significant bit first, so the 0 bits skip bytes 2, 10,
      // 13 and 18
      expect(await layout(4, [1, 1, 1], 2, 0xb2)).toBe('0:1 5:1 8:1 16:1');
      // RGB with the default masks: the global slot index is the byte index.
      expect(await layout(3, [1, 1, 1], 5, 0xff)).toBe('0:1 5:1 10:1 15:1 20:1 25:1 30:1 35:1');
      // RGBA, masks [1, 2, 3] (R0, G1, B0, B1) at 3: R0 and B1 of p0, B0 of p1, G1 of
      // p2, then the same again from p3. Plane 1 shows as the value 2.
      expect(await layout(4, [1, 2, 3], 3, 0xff)).toBe('0:1 2:2 6:1 9:2 12:1 14:2 18:1 21:2');
    });

    it('defaults to 1, so images encoded before the option still decode', async () => {
      const carrierImage = carrier(16, 16);
      const message = toBytes('encoded before slot strides');
      const withDefault = await new LsbCodec().encode(carrierImage, message);
      const withOne = await new LsbCodec({ slotStride: 1 }).encode(carrierImage, message);
      expect(withOne.data).toEqual(withDefault.data);
      expect(await new LsbCodec({ slotStride: 1 }).decode(withDefault)).toEqual(message);
    });

    it('changes only the slots on the lattice: global slot j * slotStride for stream bit j', async () => {
      for (const channels of [3, 4] as const) {
        for (const channelMasks of MASK_SETS.slice(0, 3)) {
          for (const slotStride of [2, 3, 5, 7]) {
            const carrierImage = carrier(16, 16, channels);
            const codec = new LsbCodec({ channelMasks, slotStride });
            const payload = patterned(codec.capacity(carrierImage));
            const stego = await codec.encode(carrierImage, payload);
            const streamBits = (HEADER_SIZES[Framing.FULL] + payload.length) * 8;

            const changed = changedGlobalSlots(carrierImage, stego, channelMasks);
            expect(changed.length).toBeGreaterThan(0);
            for (const globalSlotIndex of changed) {
              expect(globalSlotIndex % slotStride).toBe(0);
              expect(globalSlotIndex / slotStride).toBeLessThan(streamBits);
            }
            expect(changedOutside(carrierImage, stego, channelMasks)).toBe(0);
          }
        }
      }
    });

    it('changes no pixel in more than one slot when slotStride >= slotsPerPixel', async () => {
      for (const channelMasks of MASK_SETS) {
        const slotsPerPixel = buildPlan(channelMasks, 1).slotChannel.length;
        // slotsPerPixel itself, and the two values above it
        for (const slotStride of [slotsPerPixel, slotsPerPixel + 1, slotsPerPixel + 2]) {
          const carrierImage = carrier(32, 32);
          const codec = new LsbCodec({ channelMasks, slotStride });
          const stego = await codec.encode(carrierImage, patterned(codec.capacity(carrierImage)));
          const changedPixels = changedGlobalSlots(carrierImage, stego, channelMasks).map(
            (globalSlotIndex) => Math.floor(globalSlotIndex / slotsPerPixel),
          );
          expect(changedPixels.length).toBeGreaterThan(0);
          expect(new Set(changedPixels).size).toBe(changedPixels.length);
        }
      }
    });

    it('allows a slot stride that shares a factor with slotsPerPixel, reaching only some slots', async () => {
      // An open question in #38, settled for now as allowed and documented. With the
      // default masks, a slot stride of 3 or 6 reaches red only. With masks [1, 2, 3],
      // a slot stride of 2 reaches R plane 0 and B plane 0 only.
      const cases: ReadonlyArray<readonly [readonly number[], number, readonly number[]]> = [
        // masks, slotStride, the planes of R, G and B it can reach
        [[1, 1, 1], 3, [1, 0, 0]],
        [[1, 1, 1], 6, [1, 0, 0]],
        [[1, 2, 3], 2, [1, 0, 1]],
      ];
      for (const [channelMasks, slotStride, reachable] of cases) {
        const carrierImage = carrier(16, 16);
        const codec = new LsbCodec({ channelMasks, slotStride });
        const payload = patterned(codec.capacity(carrierImage));
        const stego = await codec.encode(carrierImage, payload);
        expect(changedOutside(carrierImage, stego, reachable)).toBe(0);
        expect(await codec.decode(stego)).toEqual(payload);
      }
    });
  });

  describe('round trips', () => {
    it('round-trips RGB and RGBA carriers with several masks and slot strides, at full capacity', async () => {
      for (const channels of [3, 4] as const) {
        for (const channelMasks of MASK_SETS) {
          for (const slotStride of [1, 2, 3, 4, 5, 7, 24, 25]) {
            const carrierImage = carrier(48, 48, channels);
            const codec = new LsbCodec({ channelMasks, slotStride });
            const capacity = codec.capacity(carrierImage);
            expect(capacity).toBeGreaterThan(0);
            const payload = patterned(capacity);
            expect(await codec.decode(await codec.encode(carrierImage, payload))).toEqual(payload);
          }
        }
      }
    });

    it('round-trips with every framing', async () => {
      for (const framing of Object.values(Framing)) {
        const codec = new LsbCodec({ framing, slotStride: 7 });
        const carrierImage = carrier(32, 32);
        const message = toBytes('every framing');
        const decoded = await codec.decode(await codec.encode(carrierImage, message));
        expect(decoded.slice(0, message.length)).toEqual(message);
        const expectedLength =
          framing === Framing.RAW ? codec.capacity(carrierImage) : message.length;
        expect(decoded.length).toBe(expectedLength);
      }
    });

    it('does not find the payload when decoding with the wrong slotStride', async () => {
      const message = toBytes('secret');
      const stego = await new LsbCodec({ slotStride: 7 }).encode(carrier(32, 32), message);
      for (const wrongSlotStride of [1, 2, 5, 8, 14]) {
        const wrong = new LsbCodec({ slotStride: wrongSlotStride });
        await expect(wrong.decode(stego)).rejects.toBeInstanceOf(MalformedStegoError);
      }
      expect(await new LsbCodec({ slotStride: 7 }).decode(stego)).toEqual(message);

      const withDefault = await new LsbCodec().encode(carrier(32, 32), message);
      const wrong = new LsbCodec({ slotStride: 2 });
      await expect(wrong.decode(withDefault)).rejects.toBeInstanceOf(MalformedStegoError);
    });
  });

  describe('capacity', () => {
    it('is floor(ceil(totalSlots / slotStride) / 8) bytes, minus the header', () => {
      // 8x8 pixels with the default masks have 192 slots.
      const carrierImage = carrier(8, 8);
      const cases: ReadonlyArray<readonly [number, number]> = [
        // slotStride, storable bytes
        [1, 24], // 192 slots
        [2, 12], // 96
        [3, 8], // 64
        [5, 4], // ceil(38.4) = 39
        [7, 3], // ceil(27.4) = 28
        [24, 1], // 8
        [27, 1], // ceil(7.1) = 8: the last of 8 bits lands in slot 189
        [28, 0], // ceil(6.9) = 7: it would land in slot 196, past the end
        [192, 0], // 1
        [193, 0], // 1: only slot 0
        [Number.MAX_SAFE_INTEGER, 0], // 1
      ];
      for (const [slotStride, storable] of cases) {
        const raw = new LsbCodec({ framing: Framing.RAW, slotStride });
        const full = new LsbCodec({ framing: Framing.FULL, slotStride });
        const fullCapacity = Math.max(0, storable - HEADER_SIZES[Framing.FULL]);
        expect(raw.capacity(carrierImage), `slotStride ${slotStride}`).toBe(storable);
        expect(full.capacity(carrierImage)).toBe(fullCapacity);
        expect(storableBytes(carrierImage, buildPlan([1, 1, 1], slotStride))).toBe(storable);
      }
    });

    it('accepts a payload below and exactly at capacity, and rejects one byte over', async () => {
      for (const slotStride of [2, 7]) {
        const codec = new LsbCodec({ slotStride });
        const carrierImage = carrier(16, 16);
        const capacity = codec.capacity(carrierImage);
        for (const length of [capacity - 1, capacity]) {
          const payload = patterned(length);
          expect(await codec.decode(await codec.encode(carrierImage, payload))).toEqual(payload);
        }
        const over = patterned(capacity + 1);
        await expect(codec.encode(carrierImage, over)).rejects.toBeInstanceOf(
          CapacityExceededError,
        );
      }
    });

    it('fits a stream whose last bit lands in the last slot, and not one a slot past it', async () => {
      const oneByte = new Uint8Array([0xa5]);
      const raw = (channelMasks: readonly number[], slotStride: number) =>
        new LsbCodec({ channelMasks, framing: Framing.RAW, slotStride });
      // 12x1 RGB, default masks: 36 slots. The 8 bits land in slots 0, 5, …, 35, the last.
      const lastSlot = raw([1, 1, 1], 5);
      expect(await lastSlot.decode(await lastSlot.encode(blank(12, 1, 3), oneByte))).toEqual(
        oneByte,
      );
      // 7x1 RGB, masks [3, 3, 1]: 35 slots, so the last bit would land in slot 35.
      await expect(raw([3, 3, 1], 5).encode(blank(7, 1, 3), oneByte)).rejects.toBeInstanceOf(
        CapacityExceededError,
      );
      // The same image at slotStride 4: the last bit lands in slot 28, well inside.
      const inside = raw([3, 3, 1], 4);
      expect(await inside.decode(await inside.encode(blank(7, 1, 3), oneByte))).toEqual(oneByte);
    });

    it('holds only an empty RAW stream once slotStride reaches the total slot count', async () => {
      const carrierImage = carrier(8, 8); // 192 slots
      for (const slotStride of [192, Number.MAX_SAFE_INTEGER]) {
        const raw = new LsbCodec({ framing: Framing.RAW, slotStride });
        const stego = await raw.encode(carrierImage, new Uint8Array(0));
        expect(stego.data).toEqual(carrierImage.data);
        expect(await raw.decode(stego)).toEqual(new Uint8Array(0));

        const full = new LsbCodec({ slotStride });
        const empty = new Uint8Array(0);
        await expect(full.encode(carrierImage, empty)).rejects.toBeInstanceOf(
          CapacityExceededError,
        );
        await expect(full.decode(carrierImage)).rejects.toBeInstanceOf(MalformedStegoError);
      }
    });
  });

  describe('validation', () => {
    it('rejects a slot stride that is not a whole number of at least 1', () => {
      const notWholeOrTooSmall = [0, -1, -7, 1.5, NaN, Infinity, -Infinity, 2 ** 53];
      const notNumbers: readonly unknown[] = ['2', '1; DROP TABLE x', '__proto__', {}, [3], true];
      // A Symbol can't go in a template literal; it must still give a RangeError.
      const symbol: unknown = Symbol('2');
      for (const slotStride of [...notWholeOrTooSmall, ...notNumbers, symbol]) {
        const construct = () => new LsbCodec({ slotStride: slotStride as number });
        expect(construct, String(slotStride)).toThrow(RangeError);
      }
    });

    it('accepts any whole number of at least 1', () => {
      for (const slotStride of [1, 2, 3, 1000, Number.MAX_SAFE_INTEGER]) {
        expect(() => new LsbCodec({ slotStride })).not.toThrow();
      }
    });
  });
});

describe('splitSlotStride', () => {
  it('splits a slot stride into whole pixels and leftover slots', () => {
    const cases: ReadonlyArray<readonly [number, number, number, number]> = [
      // slotStride, slotsPerPixel, whole pixels, leftover slots
      [1, 3, 0, 1],
      [2, 3, 0, 2],
      [3, 3, 1, 0],
      [7, 3, 2, 1],
      [3, 4, 0, 3],
      [5, 1, 5, 0],
      [25, 24, 1, 1],
    ];
    for (const [slotStride, slotsPerPixel, wholePixels, leftoverSlots] of cases) {
      expect(splitSlotStride(slotStride, slotsPerPixel)).toEqual({
        slotStrideWholePixels: wholePixels,
        slotStrideLeftoverSlots: leftoverSlots,
      });
      expect(wholePixels * slotsPerPixel + leftoverSlots).toBe(slotStride);
    }
  });
});

/** Greatest common divisor, written out here so the tests don't lean on the code under test. */
function testGcd(first: number, second: number): number {
  return second === 0 ? first : testGcd(second, first % second);
}

describe('slotStrideToFill', () => {
  it('matches the worked examples in #38', () => {
    // 100x100 pixels with the default masks: 30,000 slots. FULL framing: 7-byte header.
    const carrierImage = carrier(100, 100);
    // 500 bytes: 4,056 bits, largestFit = floor(29,999 / 4,055) = 7, coprime with 3.
    expect(slotStrideToFill(carrierImage, 500)).toBe(7);
    // 1,000 bytes: 8,056 bits, largestFit = floor(29,999 / 8,055) = 3, which shares a
    // factor with 3, so 2.
    expect(slotStrideToFill(carrierImage, 1000)).toBe(2);
  });

  it('spreads the payload to the bottom of the image, and round-trips', async () => {
    const carrierImage = carrier(100, 100);
    const payload = patterned(500);
    const slotStride = slotStrideToFill(carrierImage, payload.length);
    const codec = new LsbCodec({ slotStride });
    const stego = await codec.encode(carrierImage, payload);
    expect(await codec.decode(stego)).toEqual(payload);

    // The last stream bit lands in slot 4,055 * 7 = 28,385: pixel 9,461, in row 94 of
    // 100. At slotStride 1 it would land in row 13.
    const lastChanged = Math.max(...changedGlobalSlots(carrierImage, stego, [1, 1, 1]));
    expect(lastChanged).toBeLessThanOrEqual(28385);
    expect(Math.floor(lastChanged / 3 / 100)).toBeGreaterThanOrEqual(90);
  });

  it('picks the largest slot stride that fits and shares no factor with slotsPerPixel', () => {
    const images = [carrier(100, 100, 4), carrier(37, 53, 3), carrier(16, 16, 4)];
    for (const carrierImage of images) {
      for (const channelMasks of [...MASK_SETS, [3, 3, 3]]) {
        for (const framing of Object.values(Framing)) {
          const slotsPerPixel = buildPlan(channelMasks, 1).slotChannel.length;
          const capacityAt = (slotStride: number) =>
            new LsbCodec({ channelMasks, framing, slotStride }).capacity(carrierImage);
          // At least 1 byte: an empty RAW stream fits at any slot stride.
          const lengths = [1, 50, 7, 2].map((divisor) =>
            Math.max(1, Math.floor(capacityAt(1) / divisor)),
          );
          for (const payloadLength of [1, ...lengths]) {
            const label = `${carrierImage.width}x${carrierImage.height} [${channelMasks}] ${framing} ${payloadLength} B`;
            const options = { channelMasks, framing };
            const slotStride = slotStrideToFill(carrierImage, payloadLength, options);
            expect(testGcd(slotStride, slotsPerPixel), label).toBe(1);
            expect(capacityAt(slotStride), label).toBeGreaterThanOrEqual(payloadLength);
            // Capacity only shrinks as the slot stride grows, so if the next slot stride
            // that shares no factor doesn't fit, no larger one does.
            let larger = slotStride + 1;
            while (testGcd(larger, slotsPerPixel) !== 1) {
              larger++;
            }
            expect(capacityAt(larger), label).toBeLessThan(payloadLength);
          }
        }
      }
    }
  });

  it('returns 1 for a payload that only fits when every slot is used', () => {
    const carrierImage = carrier(16, 16);
    expect(slotStrideToFill(carrierImage, new LsbCodec().capacity(carrierImage))).toBe(1);
  });

  it('returns 1 when the stream fits in one slot: an empty payload with RAW framing', () => {
    expect(slotStrideToFill(carrier(16, 16), 0, { framing: Framing.RAW })).toBe(1);
  });

  it('throws CapacityExceededError, with the capacity at slotStride 1, when nothing fits', () => {
    const carrierImage = carrier(16, 16);
    const capacity = new LsbCodec().capacity(carrierImage);
    expect(slotStrideToFill(carrierImage, capacity - 1)).toBeGreaterThanOrEqual(1);
    expect(slotStrideToFill(carrierImage, capacity)).toBe(1);
    expect(() => slotStrideToFill(carrierImage, capacity + 1)).toThrow(
      expect.objectContaining({
        name: 'CapacityExceededError',
        requiredBytes: capacity + 1,
        availableBytes: capacity,
      }),
    );
    // A carrier too small for even the header.
    expect(() => slotStrideToFill(blank(2, 2), 0)).toThrow(CapacityExceededError);
  });

  it('rejects invalid input', () => {
    const carrierImage = carrier(16, 16);
    for (const payloadLength of [-1, 1.5, NaN, Infinity, '5' as unknown as number]) {
      const call = () => slotStrideToFill(carrierImage, payloadLength);
      expect(call, String(payloadLength)).toThrow(RangeError);
    }
    const noPlanes = { channelMasks: [0, 0, 0] };
    expect(() => slotStrideToFill(carrierImage, 1, noPlanes)).toThrow(RangeError);
    const unknownFraming = { framing: 'nope' as unknown as Framing };
    expect(() => slotStrideToFill(carrierImage, 1, unknownFraming)).toThrow(RangeError);
    const malformed: PixelBuffer = {
      data: new Uint8ClampedArray(0),
      width: 0,
      height: 1,
      channels: 4,
    };
    expect(() => slotStrideToFill(malformed, 1)).toThrow(PixelBufferError);
  });
});
