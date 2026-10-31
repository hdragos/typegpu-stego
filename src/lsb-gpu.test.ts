import { describe, it, expect } from 'vitest';
import tgpu from 'typegpu';
import { createPixelBuffer, type PixelBuffer, type ChannelCount } from './pixel-buffer';
import { CapacityExceededError } from './codec';
import { GpuMode } from './gpu';
import { BYTES_PER_WORD, CodecBackend, packBytesToWords } from './gpu-codec';
import { DEFAULT_PIXEL_STRIDE, LsbCodec, buildPlan } from './lsb';
import {
  createLsbCodec,
  GpuLsbCodec,
  blockSizing,
  decodeBlockSizing,
  flattenPlan,
  byteOfWord,
  bitOfByte,
  setBitPlane,
  withByte,
  kernels,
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
 * A codec builds its TypeGPU root and pipelines when it's created. That works with
 * this stand-in only because TypeGPU 0.11.9 doesn't use the device until the first
 * GPU call. If an upgrade changes that, these tests fail with errors from TypeGPU
 * rather than from backend selection.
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

  it('matches LsbCodec with a pixel stride, in capacity, output and round trip', async () => {
    const carrierImage = makeImage(64, 64, 3);
    const options = { channelMasks: [1, 2, 3], pixelStride: 5 };
    const codec = await createLsbCodec({ ...options, gpu: GpuMode.CPU });
    const reference = new LsbCodec(options);
    expect(codec.capacity(carrierImage)).toBe(reference.capacity(carrierImage));
    const encoded = await codec.encode(carrierImage, payload);
    expect(encoded.data).toEqual((await reference.encode(carrierImage, payload)).data);
    expect(await codec.decode(encoded)).toEqual(payload);
  });
});

describe('a codec with a pixel stride', () => {
  it('runs on the CPU, since the kernels do not take a stride yet', () => {
    const codec = new GpuLsbCodec({ minGpuBytes: 0, pixelStride: 2 }, fakeDevice);
    const carrierImage = makeImage(64, 64, 4);
    expect(codec.hasGpu).toBe(true);
    expect(codec.backendFor(carrierImage)).toBe(CodecBackend.CPU);
    expect(
      new GpuLsbCodec({ minGpuBytes: 0, pixelStride: 1 }, fakeDevice).backendFor(carrierImage),
    ).toBe(CodecBackend.GPU);
  });

  it('encodes on the CPU with the device present, byte for byte like LsbCodec', async () => {
    // The stand-in device can't run anything, so this only passes if no call reaches it.
    const options = { pixelStride: 3 };
    const codec = new GpuLsbCodec({ ...options, minGpuBytes: 0 }, fakeDevice);
    const carrierImage = makeImage(64, 64, 4);
    const encoded = await codec.encode(carrierImage, payload);
    expect(encoded.data).toEqual((await new LsbCodec(options).encode(carrierImage, payload)).data);
    expect(await codec.decode(encoded)).toEqual(payload);
  });
});

describe('block sizing (the host-side divisions)', () => {
  it('aligns RGBA to one word per pixel', () => {
    expect(blockSizing(4)).toEqual({ wordsPerBlock: 1, pixelsPerBlock: 1 });
  });

  it('aligns RGB on the 12-byte least common multiple', () => {
    expect(blockSizing(3)).toEqual({ wordsPerBlock: 3, pixelsPerBlock: 4 });
  });

  it('always spans a whole number of words and pixels', () => {
    for (const channels of [3, 4] as const) {
      const { wordsPerBlock, pixelsPerBlock } = blockSizing(channels);
      expect(wordsPerBlock * BYTES_PER_WORD).toBe(pixelsPerBlock * channels);
      expect(Number.isInteger(wordsPerBlock)).toBe(true);
      expect(Number.isInteger(pixelsPerBlock)).toBe(true);
    }
  });

  it('sizes both blocks as a least common multiple', () => {
    // The block exists because two rulers over the same data only coincide at
    // their LCM: bytes (word vs pixel) for embed, bits (word vs pixel) for extract.
    const gcd = (a: number, b: number): number => (b === 0 ? a : gcd(b, a % b));
    const lcm = (a: number, b: number) => (a * b) / gcd(a, b);

    for (const carrierChannels of [3, 4] as const) {
      const { wordsPerBlock, pixelsPerBlock } = blockSizing(carrierChannels);
      expect(wordsPerBlock * BYTES_PER_WORD).toBe(lcm(carrierChannels, BYTES_PER_WORD));
      expect(pixelsPerBlock * carrierChannels).toBe(lcm(carrierChannels, BYTES_PER_WORD));
    }

    // slotsPerPixel is set by the channel masks, so extract blocks vary with them.
    for (let slotsPerPixel = 1; slotsPerPixel <= 24; slotsPerPixel++) {
      const { wordsPerBlock, pixelsPerBlock } = decodeBlockSizing(slotsPerPixel);
      expect(wordsPerBlock * 32).toBe(lcm(slotsPerPixel, 32));
      expect(pixelsPerBlock * slotsPerPixel).toBe(lcm(slotsPerPixel, 32));
    }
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
      expect(buildPlan(masks, DEFAULT_PIXEL_STRIDE).slotChannel.length).toBe(slots);
      expect(decodeBlockSizing(slots)).toEqual({ pixelsPerBlock, wordsPerBlock });
    }
  });

  it('sizes decode blocks to fill whole output words', () => {
    // Every slot count a plan can produce (1 bit .. all 8 planes of R, G and B).
    for (let slotsPerPixel = 1; slotsPerPixel <= 24; slotsPerPixel++) {
      const { wordsPerBlock, pixelsPerBlock } = decodeBlockSizing(slotsPerPixel);
      expect(pixelsPerBlock * slotsPerPixel).toBe(wordsPerBlock * 32);
      expect(Number.isInteger(wordsPerBlock)).toBe(true);
      expect(wordsPerBlock).toBeGreaterThan(0);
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
    expect(Array.from(flattenPlan(buildPlan([1, 2, 3], DEFAULT_PIXEL_STRIDE)))).toEqual([
      0, 0, 1, 1, 2, 0, 2, 1,
    ]);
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

  it('rejects an invalid pixel stride, as LsbCodec does', () => {
    for (const pixelStride of [0, -1, 1.5, NaN, Infinity]) {
      expect(() => new GpuLsbCodec({ pixelStride }, null)).toThrow(RangeError);
    }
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
