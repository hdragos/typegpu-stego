import { describe, it, expect } from 'vitest';
import tgpu from 'typegpu';
import { createPixelBuffer, type PixelBuffer, type ChannelCount } from './pixel-buffer';
import { CapacityExceededError } from './codec';
import { GpuMode } from './gpu';
import { BYTES_PER_WORD, CodecBackend, packBytesToWords } from './gpu-codec';
import { LsbCodec, buildPlan, splitSlotStride } from './lsb';
import {
  createLsbCodec,
  GpuLsbCodec,
  blockSizing,
  cappedSlotStride,
  decodeBlockSizing,
  pixelsPerBlockUniform,
  slotStrideUniforms,
  flattenPlan,
  byteOfWord,
  bitOfByte,
  setBitPlane,
  withByte,
  kernels,
  lsbPipelinesFor,
  maxGpuCarrierBytes,
} from './lsb-gpu';

/** A deterministic, non-uniform test image so bit changes are observable. */
function makeImage(width: number, height: number, channels: ChannelCount): PixelBuffer {
  const data = new Uint8ClampedArray(width * height * channels);
  for (let i = 0; i < data.length; i++) {
    data[i] = (i * 37 + 11) & 0xff;
  }
  return createPixelBuffer(data, width, height, channels);
}

/**
 * A stand-in device. Node has no WebGPU, so this only exercises the "a device is
 * present" branch of backend selection — never an actual dispatch.
 *
 * The first codec on a device builds the device's TypeGPU root and pipelines when it's
 * created. That works with this stand-in only because TypeGPU 0.11.9 doesn't use the
 * device until the first GPU call. If an upgrade changes that, these tests fail with
 * errors from TypeGPU rather than from backend selection.
 *
 * Unless a test passes its own `lost` promise, the device is never lost.
 */
const deviceWithStorageLimit = (
  maxStorageBufferBindingSize: number,
  lost: Promise<unknown> = new Promise(() => undefined),
) =>
  ({
    label: 'fake-test-device',
    limits: { maxStorageBufferBindingSize },
    lost,
  }) as unknown as GPUDevice;

// WebGPU's default storage-buffer binding limit; comfortably above every test image.
const fakeDevice = deviceWithStorageLimit(128 * 1024 * 1024);

const payload = new Uint8Array([0x53, 0x74, 0x65, 0x67, 0x6f, 0x21]); // "Stego!"

describe('createLsbCodec', () => {
  it('resolves to a CPU-only codec when the GPU is forced off', async () => {
    const codec = await createLsbCodec({ gpu: GpuMode.CPU });
    expect(codec.hasGpu).toBe(false);
    expect(codec.name).toBe('lsb');
  });

  it('has no device under auto detection in a non-WebGPU environment (Node)', async () => {
    expect((await createLsbCodec()).hasGpu).toBe(false);
  });
});

describe('backend selection', () => {
  it('uses the CPU when there is no device, whatever the size', () => {
    const codec = new GpuLsbCodec({}, null);
    expect(codec.backendFor(makeImage(512, 512, 4))).toBe(CodecBackend.CPU);
  });

  it('uses the CPU below the size threshold even with a device', () => {
    const codec = new GpuLsbCodec({ minGpuBytes: 1024 }, fakeDevice);
    expect(codec.backendFor(makeImage(8, 8, 4))).toBe(CodecBackend.CPU); // 256 bytes
  });

  it('selects the GPU at or above the threshold when a device is present', () => {
    const codec = new GpuLsbCodec({ minGpuBytes: 1024 }, fakeDevice);
    expect(codec.backendFor(makeImage(16, 16, 4))).toBe(CodecBackend.GPU); // exactly 1024
    expect(codec.backendFor(makeImage(32, 32, 4))).toBe(CodecBackend.GPU);
  });

  it('falls back to the CPU when the carrier exceeds the device storage limit', () => {
    // A 4 KiB storage limit is smaller than a 64x64 RGBA image (16 KiB).
    const codec = new GpuLsbCodec({ minGpuBytes: 0 }, deviceWithStorageLimit(4096));
    expect(codec.backendFor(makeImage(16, 16, 4))).toBe(CodecBackend.GPU); // 1024 B, fits
    expect(codec.backendFor(makeImage(64, 64, 4))).toBe(CodecBackend.CPU); // 16 KiB, over the limit
  });
});

describe('CPU fallback parity', () => {
  it('encode output is byte-identical to LsbCodec', async () => {
    const carrierImage = makeImage(64, 64, 4);
    const gpu = await createLsbCodec({ gpu: GpuMode.CPU });
    const encoded = await gpu.encode(carrierImage, payload);
    expect(encoded.data).toEqual((await new LsbCodec().encode(carrierImage, payload)).data);
  });

  it('round-trips a payload', async () => {
    const codec = await createLsbCodec({ gpu: GpuMode.CPU });
    const encoded = await codec.encode(makeImage(64, 64, 4), payload);
    expect(await codec.decode(encoded)).toEqual(payload);
  });

  it('never mutates the input image', async () => {
    const carrierImage = makeImage(16, 16, 4);
    const before = carrierImage.data.slice();
    await (await createLsbCodec({ gpu: GpuMode.CPU })).encode(carrierImage, payload);
    expect(carrierImage.data).toEqual(before);
  });

  it('rejects an over-capacity payload', async () => {
    const codec = await createLsbCodec({ gpu: GpuMode.CPU });
    await expect(codec.encode(makeImage(2, 2, 4), new Uint8Array(64))).rejects.toBeInstanceOf(
      CapacityExceededError,
    );
  });
});

describe('block sizing (the host-side divisions)', () => {
  const gcd = (a: number, b: number): number => (b === 0 ? a : gcd(b, a % b));
  const lcm = (a: number, b: number) => (a * b) / gcd(a, b);
  const SLOT_STRIDES = [1, 2, 3, 4, 5, 6, 7, 8, 12, 24, 25, 97, 1000];

  it('keeps the embed block sizes of slotStride 1: a pixel for RGBA, 4 pixels for RGB', () => {
    expect(blockSizing(4, 3, 1)).toEqual({ bitsPerBlock: 3, wordsPerBlock: 1, pixelsPerBlock: 1 });
    expect(blockSizing(3, 3, 1)).toEqual({ bitsPerBlock: 12, wordsPerBlock: 3, pixelsPerBlock: 4 });
    expect(blockSizing(4, 4, 1)).toEqual({ bitsPerBlock: 4, wordsPerBlock: 1, pixelsPerBlock: 1 });
  });

  it('derives decode block size from the channel masks', () => {
    // Same carrier, different masks -> different block sizing.
    const cases: ReadonlyArray<readonly [readonly number[], number, number, number]> = [
      // masks, slotsPerPixel, pixelsPerBlock, wordsPerBlock
      [[1, 0, 0], 1, 32, 1],
      [[1, 1, 1], 3, 32, 3],
      [[1, 2, 3], 4, 8, 1],
      [[255, 0, 0], 8, 4, 1],
      [[255, 255, 255], 24, 4, 3],
    ];
    for (const [masks, slots, pixelsPerBlock, wordsPerBlock] of cases) {
      expect(buildPlan(masks, 1).slotChannel.length).toBe(slots);
      const bitsPerBlock = wordsPerBlock * 32;
      expect(decodeBlockSizing(slots, 1)).toEqual({ bitsPerBlock, pixelsPerBlock, wordsPerBlock });
    }
  });

  it('sizes blocks for a slot stride as the guide works them out', () => {
    // Default masks at 7, RGB: 3 bits span 7 pixels, 21 bytes; lcm(21, 4) = 84 bytes.
    expect(blockSizing(3, 3, 7)).toEqual({
      bitsPerBlock: 12,
      wordsPerBlock: 21,
      pixelsPerBlock: 28,
    });
    expect(blockSizing(4, 3, 7)).toEqual({ bitsPerBlock: 3, wordsPerBlock: 7, pixelsPerBlock: 7 });
    // 3 shares a factor with 3 slots, so 1 bit spans 1 pixel.
    expect(blockSizing(3, 3, 3)).toEqual({ bitsPerBlock: 4, wordsPerBlock: 3, pixelsPerBlock: 4 });
    expect(decodeBlockSizing(3, 7)).toEqual({
      bitsPerBlock: 96,
      wordsPerBlock: 3,
      pixelsPerBlock: 224,
    });
    // Masks [1, 2, 3] at 6: 2 bits span 3 pixels, and lcm(32, 2) = 32.
    expect(decodeBlockSizing(4, 6)).toEqual({
      bitsPerBlock: 32,
      wordsPerBlock: 1,
      pixelsPerBlock: 48,
    });
  });

  it('makes every embed block the fewest bits that span whole pixels and whole words', () => {
    for (const carrierChannels of [3, 4] as const) {
      for (let slotsPerPixel = 1; slotsPerPixel <= 24; slotsPerPixel++) {
        for (const slotStride of SLOT_STRIDES) {
          const sizing = blockSizing(carrierChannels, slotsPerPixel, slotStride);
          expect(sizing.bitsPerBlock * slotStride).toBe(sizing.pixelsPerBlock * slotsPerPixel);
          expect(sizing.pixelsPerBlock * carrierChannels).toBe(
            sizing.wordsPerBlock * BYTES_PER_WORD,
          );
          for (let fewerBits = 1; fewerBits < sizing.bitsPerBlock; fewerBits++) {
            const slots = fewerBits * slotStride;
            const wholePixels = slots % slotsPerPixel === 0;
            const wholeWords = ((slots / slotsPerPixel) * carrierChannels) % BYTES_PER_WORD === 0;
            expect(wholePixels && wholeWords).toBe(false);
          }
        }
      }
    }
  });

  it('makes every decode block lcm(32, slotsPerPixel / gcd(slotsPerPixel, slotStride)) bits', () => {
    for (let slotsPerPixel = 1; slotsPerPixel <= 24; slotsPerPixel++) {
      for (const slotStride of SLOT_STRIDES) {
        const sizing = decodeBlockSizing(slotsPerPixel, slotStride);
        const wholePixelBits = slotsPerPixel / gcd(slotsPerPixel, slotStride);
        expect(sizing.bitsPerBlock).toBe(lcm(32, wholePixelBits));
        expect(sizing.bitsPerBlock).toBe(sizing.wordsPerBlock * 32);
        expect(sizing.bitsPerBlock * slotStride).toBe(sizing.pixelsPerBlock * slotsPerPixel);
      }
    }
  });

  it('gives each embed worker words that no other worker writes', () => {
    // Follow the rule itself, stream bit j into global slot j * slotStride, for the
    // bits of the first blocks: each block starts at slot 0 of its first pixel, and
    // every bit lands in one of its own words.
    for (const carrierChannels of [3, 4] as const) {
      for (const masks of [
        [1, 1, 1],
        [1, 2, 3],
        [7, 0, 3],
        [255, 255, 255],
        [0, 0, 1],
      ]) {
        const plan = buildPlan(masks, 1);
        const slotsPerPixel = plan.slotChannel.length;
        for (const slotStride of SLOT_STRIDES) {
          const sizing = blockSizing(carrierChannels, slotsPerPixel, slotStride);
          for (let blockIndex = 0; blockIndex < 3; blockIndex++) {
            const blockFirstBitIndex = blockIndex * sizing.bitsPerBlock;
            const blockFirstSlot = blockIndex * sizing.pixelsPerBlock * slotsPerPixel;
            expect(blockFirstBitIndex * slotStride).toBe(blockFirstSlot);
            for (let bit = 0; bit < sizing.bitsPerBlock; bit++) {
              const globalSlotIndex = (blockFirstBitIndex + bit) * slotStride;
              const globalPixelIndex = Math.floor(globalSlotIndex / slotsPerPixel);
              const channel = plan.slotChannel[globalSlotIndex % slotsPerPixel]!;
              const globalByteIndex = globalPixelIndex * carrierChannels + channel;
              const globalWordIndex = Math.floor(globalByteIndex / BYTES_PER_WORD);
              expect(Math.floor(globalWordIndex / sizing.wordsPerBlock)).toBe(blockIndex);
            }
          }
        }
      }
    }
  });
});

describe('slot stride uniforms', () => {
  it('caps the slot stride at the total slot count, where it reaches only slot 0 anyway', () => {
    expect(cappedSlotStride(7, 30000)).toBe(7);
    expect(cappedSlotStride(29999, 30000)).toBe(29999);
    expect(cappedSlotStride(30000, 30000)).toBe(30000);
    expect(cappedSlotStride(30001, 30000)).toBe(30000);
    expect(cappedSlotStride(Number.MAX_SAFE_INTEGER, 30000)).toBe(30000);
  });

  it('caps pixelsPerBlock at the pixel count', () => {
    expect(pixelsPerBlockUniform(28, 10000)).toBe(28);
    expect(pixelsPerBlockUniform(10000, 10000)).toBe(10000);
    expect(pixelsPerBlockUniform(40000, 10000)).toBe(10000);
  });

  it('works out the capped slot stride and its split once, for both calls', () => {
    // 100x100 pixels with the default masks: 10,000 pixels, 30,000 slots.
    const image = makeImage(100, 100, 4);
    expect(slotStrideUniforms(image, buildPlan([1, 1, 1], 7))).toEqual({
      pixelCount: 10000,
      slotStride: 7,
      slotStrideWholePixels: 2,
      slotStrideLeftoverSlots: 1,
    });
    // Past the total slot count, the slot stride is capped there: 30,000 = 10,000 × 3.
    expect(slotStrideUniforms(image, buildPlan([1, 1, 1], Number.MAX_SAFE_INTEGER))).toEqual({
      pixelCount: 10000,
      slotStride: 30000,
      slotStrideWholePixels: 10000,
      slotStrideLeftoverSlots: 0,
    });
  });

  it('keeps every value the kernels derive from the slot stride within a u32', () => {
    // The largest GPU carrier: an RGB image just under the u32 bit bound, with all 24
    // planes selected, which is the most slots a byte can have (8).
    const maxU32 = 0xffffffff;
    const pixelCount = Math.floor(Math.floor(maxU32 / 8) / 3);
    const totalSlots = pixelCount * 24;
    for (const slotStride of [1, 7, 25, totalSlots - 1, totalSlots, Number.MAX_SAFE_INTEGER]) {
      const capped = cappedSlotStride(slotStride, totalSlots);
      const { slotStrideWholePixels, slotStrideLeftoverSlots } = splitSlotStride(capped, 24);
      expect(slotStrideWholePixels).toBeLessThanOrEqual(pixelCount);
      expect(slotStrideLeftoverSlots).toBeLessThan(24);
      // The furthest the cursor gets before a bit uses it: the last pixel, one step on,
      // and a carry.
      expect((pixelCount + slotStrideWholePixels) * 3).toBeLessThanOrEqual(maxU32);
      for (const sizing of [blockSizing(3, 24, capped), decodeBlockSizing(24, capped)]) {
        expect(pixelsPerBlockUniform(sizing.pixelsPerBlock, pixelCount)).toBeLessThanOrEqual(
          maxU32,
        );
        expect(sizing.bitsPerBlock).toBeLessThanOrEqual(32 * 24);
      }
    }
  });
});

describe('maxGpuCarrierBytes', () => {
  // The upper bound that keeps the GPU path off carriers it cannot handle: it must
  // fall back to the CPU before totalBits (a u32) would wrap, and before a storage
  // buffer would exceed the device's binding limit.
  const withLimit = (maxStorageBufferBindingSize: number) =>
    ({ limits: { maxStorageBufferBindingSize } }) as unknown as GPUDevice;

  it('is the u32 bit-bound when storage is effectively unlimited', () => {
    // totalBits = storableBytes * 8 must stay under 2^32, so carrier < 2^32 / 8.
    expect(maxGpuCarrierBytes(withLimit(2 ** 40))).toBe(Math.floor(0xffffffff / 8));
    expect(maxGpuCarrierBytes(withLimit(2 ** 40))).toBe(536870911); // ~512 MiB
  });

  it('is the storage limit when that is lower (the default 128 MiB case)', () => {
    expect(maxGpuCarrierBytes(withLimit(128 * 1024 * 1024))).toBe(128 * 1024 * 1024);
  });
});

describe('packing helpers', () => {
  it('flattenPlan interleaves channel and bit-plane per slot', () => {
    // masks [1, 2, 3] -> slots R/bit0, G/bit1, B/bit0, B/bit1
    expect(Array.from(flattenPlan(buildPlan([1, 2, 3], 1)))).toEqual([0, 0, 1, 1, 2, 0, 2, 1]);
  });
});

describe('shared bit helpers (the kernel maths, run on the CPU)', () => {
  it('byteOfWord extracts each sub-byte little-endian', () => {
    const word = packBytesToWords(new Uint8Array([0xde, 0xad, 0xbe, 0xef]))[0]!;
    expect([0, 1, 2, 3].map((i) => byteOfWord(word, i))).toEqual([0xde, 0xad, 0xbe, 0xef]);
  });

  it('bitOfByte reads bits most-significant first', () => {
    // 0xde = 1101 1110
    expect([0, 1, 2, 3, 4, 5, 6, 7].map((b) => bitOfByte(0xde, b))).toEqual([
      1, 1, 0, 1, 1, 1, 1, 0,
    ]);
  });

  it('setBitPlane sets and clears only the target plane', () => {
    expect(setBitPlane(0b0000_0000, 0, 1)).toBe(0b0000_0001);
    expect(setBitPlane(0b1111_1111, 0, 0)).toBe(0b1111_1110);
    expect(setBitPlane(0b1010_1010, 2, 1)).toBe(0b1010_1110);
    expect(setBitPlane(0b1010_1010, 7, 0)).toBe(0b0010_1010);
  });

  it('setBitPlane stays within a byte for every plane', () => {
    for (let plane = 0; plane < 8; plane++) {
      expect(setBitPlane(0xff, plane, 0)).toBeGreaterThanOrEqual(0);
      expect(setBitPlane(0x00, plane, 1)).toBeLessThanOrEqual(0xff);
    }
  });

  it('withByte replaces one sub-byte and leaves the rest', () => {
    expect(withByte(0x00000000, 0, 0xab) >>> 0).toBe(0x000000ab);
    expect(withByte(0xffffffff, 3, 0x00) >>> 0).toBe(0x00ffffff);
    expect(withByte(0x11223344, 1, 0xff) >>> 0).toBe(0x1122ff44);
  });

  it('byteOfWord and withByte round-trip', () => {
    let w = 0;
    for (let sub = 0; sub < 4; sub++) {
      w = withByte(w, sub, 0x10 + sub);
    }
    expect([0, 1, 2, 3].map((i) => byteOfWord(w, i))).toEqual([0x10, 0x11, 0x12, 0x13]);
  });
});

describe('kernels compile to WGSL', () => {
  // Resolving needs no device, so these run in CI: they prove the TypeScript
  // kernels are expressible in TGSL and pin the properties that keep the shader
  // correct, instead of discovering a break in the browser.
  const encode = tgpu.resolve([kernels.encode]);
  const decode = tgpu.resolve([kernels.decode]);

  it('both kernels resolve to a compute entry point', () => {
    for (const wgsl of [encode, decode]) {
      expect(wgsl).toContain('@compute');
      expect(wgsl).toContain('@workgroup_size(64)');
    }
  });

  it('emits no floating-point conversion', () => {
    // TGSL compiles `/` on u32 as f32 division, exact only to 2^24 — which byte
    // offsets and bit indices exceed on large carriers. All division is done on
    // the host, so no float should ever appear here.
    for (const wgsl of [encode, decode]) {
      expect(wgsl).not.toContain('f32');
    }
  });

  it('moves the cursor by the slot stride split on the host, never dividing', () => {
    for (const wgsl of [encode, decode]) {
      expect(wgsl).toContain('slotStrideWholePixels');
      expect(wgsl).toContain('slotStrideLeftoverSlots');
      expect(wgsl).not.toMatch(/ [/%] /);
    }
  });

  it('keeps every index unsigned', () => {
    // A stray i32 counter would force lossy i32(u32) casts on the params.
    for (const wgsl of [encode, decode]) {
      expect(wgsl).not.toContain('i32');
    }
  });

  it('never passes a storage array to a helper by value', () => {
    // WGSL cannot pass a runtime-sized array<u32> by value; helpers take scalars.
    for (const wgsl of [encode, decode]) {
      expect(wgsl).not.toContain('array<u32>,');
    }
  });

  it('gives every integer literal an unsigned suffix', () => {
    // Regression guard. An unsuffixed literal is an *abstract int*, which `~`
    // materialises as i32; WGSL has no implicit i32/u32 conversion, so
    // `byte & ~(1 << plane)` fails on a real device with "no matching overload
    // for operator & (u32, i32)". TypeGPU resolves it to WGSL happily — only the
    // device's shader compiler rejects it — so this check stands in for hardware.
    for (const wgsl of [encode, decode]) {
      // Strip @attr(...) first so binding/workgroup-size numbers do not count,
      // then flag any integer literal without a `u` suffix (identifiers and vecN
      // sizes are excluded by the leading lookbehind). The earlier form excluded
      // `(` in the lookbehind and so missed `~(1 << plane)` — the very case here.
      const body = wgsl.slice(wgsl.indexOf('fn ')).replace(/@\w+\([^)]*\)/g, '');
      const bare = body.match(/(?<![\w.])\d+(?![\du])/g) ?? [];
      expect(bare).toEqual([]);
    }
  });

  it('gives the embed kernel no carrier: it edits the output, an upload of the carrier', () => {
    expect(encode).not.toMatch(/var<storage[^>]*> carrier\b/);
    expect(encode).toContain('var<storage, read_write> output');
  });

  it('declares the extract carrier read-only and its output writable', () => {
    expect(decode).toMatch(/var<storage, read> carrier\b/);
    expect(decode).toContain('var<storage, read_write> output');
  });
});

describe('option validation', () => {
  it('rejects a negative or non-finite minGpuBytes', () => {
    expect(() => new GpuLsbCodec({ minGpuBytes: -1 }, null)).toThrow(RangeError);
    expect(() => new GpuLsbCodec({ minGpuBytes: NaN }, null)).toThrow(RangeError);
    expect(() => new GpuLsbCodec({ minGpuBytes: Infinity }, null)).toThrow(RangeError);
  });

  it('accepts a valid minGpuBytes', () => {
    expect(() => new GpuLsbCodec({ minGpuBytes: 0 }, null)).not.toThrow();
    expect(() => new GpuLsbCodec({ minGpuBytes: 4096 }, null)).not.toThrow();
  });
});

describe('slot stride on GpuLsbCodec', () => {
  it('uses the GPU with any slot stride', () => {
    const image = makeImage(64, 64, 4);
    for (const slotStride of [1, 2, 3, 7, 1000, Number.MAX_SAFE_INTEGER]) {
      const codec = new GpuLsbCodec({ minGpuBytes: 0, slotStride }, fakeDevice);
      expect(codec.backendFor(image)).toBe(CodecBackend.GPU);
    }
  });

  it('rejects an invalid slotStride before any GPU setup', () => {
    expect(() => new GpuLsbCodec({ slotStride: 0 }, fakeDevice)).toThrow(RangeError);
    expect(() => new GpuLsbCodec({ slotStride: 2.5 }, null)).toThrow(RangeError);
  });

  it('matches LsbCodec on the CPU fallback', async () => {
    const image = makeImage(64, 64, 4);
    const codec = new GpuLsbCodec({ slotStride: 7 }, null);
    const encoded = await codec.encode(image, payload);
    const expected = await new LsbCodec({ slotStride: 7 }).encode(image, payload);
    expect(encoded.data).toEqual(expected.data);
    expect(await codec.decode(encoded)).toEqual(payload);
  });
});

describe('pipelines per device', () => {
  // Pipelines are compared with `===`: when two objects differ, `toBe` walks them for a
  // hint, and a TypeGPU pipeline compiles itself when it's walked.

  /** The pipelines a codec runs on: a private field, read here only to see that it's shared. */
  const pipelinesOf = (codec: GpuLsbCodec) =>
    (codec as unknown as { readonly pipelines: unknown }).pipelines;

  it('shares one root and set of pipelines between the codecs on a device, whatever their options', () => {
    const device = deviceWithStorageLimit(128 * 1024 * 1024);
    const codecs = [
      new GpuLsbCodec({ slotStride: 2 }, device),
      new GpuLsbCodec({ slotStride: 7, channelMasks: [1, 2, 3] }, device),
      new GpuLsbCodec({ framing: 'raw' }, device),
    ];
    for (const codec of codecs) {
      expect(pipelinesOf(codec) === lsbPipelinesFor(device)).toBe(true);
    }
  });

  it('builds others for another device', () => {
    const first = deviceWithStorageLimit(128 * 1024 * 1024);
    const second = deviceWithStorageLimit(128 * 1024 * 1024);
    expect(lsbPipelinesFor(first) === lsbPipelinesFor(first)).toBe(true);
    expect(lsbPipelinesFor(first) === lsbPipelinesFor(second)).toBe(false);
  });

  it('gives a codec without a device none', () => {
    expect(pipelinesOf(new GpuLsbCodec({}, null))).toBeNull();
  });

  it('stops one codec using them once its device is lost, without unsharing them', async () => {
    let loseDevice: () => void = () => undefined;
    const lost = new Promise<void>((resolve) => {
      loseDevice = () => resolve();
    });
    const device = deviceWithStorageLimit(128 * 1024 * 1024, lost);
    const codec = new GpuLsbCodec({}, device);
    const shared = lsbPipelinesFor(device);
    loseDevice();
    await lost;
    expect(pipelinesOf(codec)).toBeNull();
    expect(lsbPipelinesFor(device) === shared).toBe(true);
  });
});

describe('GpuLsbCodec after its device is lost', () => {
  it('runs every later call on the CPU, with the same output', async () => {
    let loseDevice: () => void = () => undefined;
    const lost = new Promise<void>((resolve) => {
      loseDevice = () => resolve();
    });
    const codec = new GpuLsbCodec(
      { minGpuBytes: 0 },
      deviceWithStorageLimit(128 * 1024 * 1024, lost),
    );
    const image = makeImage(64, 64, 4);
    expect(codec.backendFor(image)).toBe(CodecBackend.GPU);

    loseDevice();
    await lost;
    expect(codec.hasGpu).toBe(false);
    expect(codec.backendFor(image)).toBe(CodecBackend.CPU);
    const encoded = await codec.encode(image, payload);
    expect(encoded.data).toEqual((await new LsbCodec().encode(image, payload)).data);
    expect(await codec.decode(encoded)).toEqual(payload);
  });
});
