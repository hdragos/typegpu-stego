/**
 * Least-significant-bit steganography — GPU backend (TypeGPU / WebGPU).
 *
 * This is "the CPU codec plus an optional GPU fast path": it reuses {@link LsbCodec}
 * for capacity, framing-header parsing, and as the fallback, and moves only the
 * per-block embed/extract loop onto the GPU. The backend is chosen per call — the
 * GPU runs only when a device was acquired AND the carrier is large enough that the
 * upload/dispatch/readback round-trip pays for itself; otherwise it transparently
 * runs on the CPU and produces byte-identical output.
 *
 * The parallelization model is explained in `docs/gpu-parallelization.md`. Two
 * properties of this implementation are load-bearing:
 *
 * 1. **Sole-writer blocks.** Each invocation owns a disjoint block of whole `u32`
 *    words and is the only writer of those words, so concurrent read-modify-write
 *    on a shared byte — the classic lost-update race — is impossible by
 *    construction, with no atomics.
 * 2. **No integer division in shader code.** TypeGPU compiles `/` on `u32` through
 *    a float-restricted signature, i.e. as `f32` division, which is exact only up
 *    to 2^24. Byte offsets and bit indices exceed that on precisely the large
 *    carriers the GPU is for, so a naive port corrupts big images while passing
 *    small-image tests. Every genuine division is therefore done on the host in
 *    JS (exact), and the kernels use multiplication and power-of-two shifts only
 *    (`>> 2`, `& 3`, `>> 3`, `& 7`), which are native integer ops.
 *
 * The kernels are written in TypeScript (TGSL) rather than as WGSL strings, so
 * they are type-checked, share the library's real constants instead of re-typed
 * literals, and — being plain functions — can be exercised from Node. See issue #5.
 */
import * as gpuData from 'typegpu/data';
import tgpu from 'typegpu';
import { assertValidPixelBuffer, EMBEDDABLE_CHANNELS, type PixelBuffer } from './pixel-buffer';
import { CapacityExceededError, StegoError, type Payload, type StegoCodec } from './codec';
import { addFraming, Framing } from './framing';
import { resolveGpuDevice, type GpuPreference } from './gpu';
import {
  LsbCodec,
  buildPlan,
  storableBytes,
  readPayloadExtent,
  BITS_PER_BYTE,
  DEFAULT_CHANNEL_MASKS,
  type EmbedPlan,
  type LsbOptions,
} from './lsb';

/** Bytes packed into one GPU word (`u32`). */
export const BYTES_PER_WORD = 4;
/** Bits in one GPU word — the alignment decode blocks are sized against. */
const BITS_PER_WORD = BYTES_PER_WORD * BITS_PER_BYTE;
/** Invocations per workgroup. */
const WORKGROUP_SIZE = 64;

/**
 * Which backend runs an encode or decode, as reported by a GPU codec's `backendFor`.
 * Named constants rather than bare strings (the same pattern as `Framing` /
 * `GpuMode`).
 *
 * Not to be confused with `GpuMode`, which is what the caller asks for. This is what
 * actually runs: under `GpuMode.AUTO` a codec still runs on the CPU when no device
 * was found, or when the carrier is outside the size range the GPU path handles.
 */
export const CodecBackend = {
  CPU: 'cpu',
  GPU: 'gpu',
} as const;

/** One of the {@link CodecBackend} values. */
export type CodecBackend = (typeof CodecBackend)[keyof typeof CodecBackend];

/**
 * Default carrier-size threshold, in bytes, below which encode/decode stay on the
 * CPU even when a device is available. The GPU only wins once the parallel work
 * outweighs the fixed upload+dispatch+readback overhead; a conservative starting
 * heuristic, to be tuned with the benchmark. ~256 KiB is roughly a 256x256 RGBA image.
 */
export const DEFAULT_MIN_GPU_BYTES = 256 * 1024;

/**
 * Largest carrier, in bytes, the GPU path can safely accept on `device`. Above
 * this the codec falls back to the (always-correct) CPU backend rather than
 * failing or corrupting — the CPU path has neither limit below.
 *
 * Two ceilings, whichever is lower:
 *
 * 1. **`u32` uniforms.** `totalBits`, `totalBytes`, `numWords` and `blockCount`
 *    are `u32`. The tightest is `totalBits = storableBytes * 8`, and
 *    `storableBytes <= carrier bytes`, so a carrier at or beyond `2^32 / 8`
 *    (512 MiB) would silently wrap `totalBits` and corrupt the embed bound.
 * 2. **Storage-buffer binding size.** The carrier and output storage buffers must
 *    each fit `maxStorageBufferBindingSize` (WebGPU's default is 128 MiB, i.e.
 *    below the `u32` ceiling — so with default limits this is what bites first).
 */
export function maxGpuCarrierBytes(device: GPUDevice): number {
  const u32BitBound = Math.floor(0xffffffff / BITS_PER_BYTE);
  return Math.min(u32BitBound, device.limits.maxStorageBufferBindingSize);
}

/**
 * Thrown when the GPU backend fails to run an encode or decode — the device rejects
 * the shader, a buffer, or the compute pass. Part of the {@link StegoError} hierarchy
 * so callers can catch it distinctly rather than as a bare `Error`; the message
 * carries the underlying GPU error. A GPU failure surfaces here rather than silently
 * falling back to the CPU — automatic fallback happens only at device acquisition and
 * the size threshold, never partway through a call.
 */
export class GpuBackendError extends StegoError {
  constructor(message: string) {
    super(message);
    this.name = 'GpuBackendError';
  }
}

/** Options for {@link createLsbCodec} / {@link GpuLsbCodec}. */
export interface GpuLsbOptions extends LsbOptions {
  /**
   * How to obtain the GPU device: `'auto'` (default), `'cpu'`, or an injected
   * `GPUDevice`. See {@link GpuPreference}.
   */
  readonly gpu?: GpuPreference;
  /**
   * Minimum carrier size, in bytes, before the GPU path is taken. Below this the
   * codec runs on the CPU even with a device available. Default
   * {@link DEFAULT_MIN_GPU_BYTES}.
   */
  readonly minGpuBytes?: number;
}

// ---------------------------------------------------------------------------
// Host-side block sizing — the only integer divisions, done in JS where exact
// ---------------------------------------------------------------------------

/** Greatest common divisor, via the Euclidean algorithm. */
function gcd(first: number, second: number): number {
  while (second !== 0) {
    [first, second] = [second, first % second];
  }
  return first;
}

/**
 * Least common multiple — the smallest amount of data that is a whole number of
 * both units. Both block sizings are an LCM: the block exists precisely because
 * two rulers over the same data only line up at their least common multiple.
 */
function lcm(first: number, second: number): number {
  return (first * second) / gcd(first, second);
}

/** How one worker's block of work is laid out. */
export interface BlockSizing {
  /** Whole `u32` words the worker exclusively owns. */
  readonly wordsPerBlock: number;
  /** Whole pixels those words span. */
  readonly pixelsPerBlock: number;
}

/**
 * Size the embed block so that words and pixels both divide evenly into it.
 *
 * The two rulers here are measured in **bytes**: a `u32` word is 4 bytes and a
 * pixel is `carrierChannels` (3 or 4), so they coincide every
 * `lcm(carrierChannels, 4)` bytes. Making that the unit of work is what removes
 * integer division from the kernel — a block's first word and first pixel are
 * both plain multiples of the worker index.
 *
 * - RGBA (4): lcm(4, 4) = 4 bytes  -> 1 word, 1 pixel.
 * - RGB  (3): lcm(3, 4) = 12 bytes -> 3 words, 4 pixels.
 *
 * Note this depends only on the channel count, so there are just two possible
 * sizings — unlike {@link decodeBlockSizing}, which varies with the masks.
 */
export function blockSizing(carrierChannels: number): BlockSizing {
  const bytesPerBlock = lcm(carrierChannels, BYTES_PER_WORD);
  return {
    wordsPerBlock: bytesPerBlock / BYTES_PER_WORD,
    pixelsPerBlock: bytesPerBlock / carrierChannels,
  };
}

/**
 * Size the extract block so that the bits harvested from a whole number of pixels
 * fill a whole number of output `u32` words — again so the kernel needs no division.
 *
 * Same LCM idea as {@link blockSizing}, but the two rulers are measured in
 * **bits** rather than bytes: one pixel yields `slotsPerPixel` bits and one output
 * word holds 32, so they coincide every `lcm(slotsPerPixel, 32)` bits.
 *
 * Because `slotsPerPixel` is the number of bit-planes the channel masks select,
 * this sizing varies with the masks — anywhere from 1 to 24 slots:
 *
 * - masks `[1, 1, 1]` ->  3 slots: lcm(3, 32) = 96 bits -> 3 words, 32 pixels.
 * - masks `[1, 2, 3]` ->  4 slots: lcm(4, 32) = 32 bits -> 1 word,   8 pixels.
 * - masks `[255] * 3` -> 24 slots: lcm(24, 32) = 96 bits -> 3 words,  4 pixels.
 */
export function decodeBlockSizing(slotsPerPixel: number): BlockSizing {
  const bitsPerBlock = lcm(slotsPerPixel, BITS_PER_WORD);
  return {
    wordsPerBlock: bitsPerBlock / BITS_PER_WORD,
    pixelsPerBlock: bitsPerBlock / slotsPerPixel,
  };
}

/**
 * Copy `bytes` into a zero-padded `Uint32Array` so the GPU can view them as
 * `array<u32>`. WebGPU stores `u32` little-endian, so byte `k` lands in word
 * `k >> 2` at sub-byte `k & 3` — the shifts the kernels use.
 */
export function packBytesToWords(bytes: Uint8Array | Uint8ClampedArray): Uint32Array {
  const words = new Uint32Array(Math.ceil(bytes.length / BYTES_PER_WORD));
  new Uint8Array(words.buffer).set(bytes);
  return words;
}

/**
 * Flatten an {@link EmbedPlan} into `[channel0, plane0, channel1, plane1, ...]` for
 * upload as a small `array<u32>`. The kernels read slot `s`'s channel at `2*s` and
 * its bit-plane at `2*s + 1`.
 */
export function flattenPlan(plan: EmbedPlan): Uint32Array {
  const flat = new Uint32Array(plan.slotChannel.length * 2);
  for (let slot = 0; slot < plan.slotChannel.length; slot++) {
    flat[2 * slot] = plan.slotChannel[slot]!;
    flat[2 * slot + 1] = plan.slotPlane[slot]!;
  }
  return flat;
}

/**
 * Copy the first `byteLength` bytes out of a mapped GPU buffer range.
 *
 * The copy is owned and exactly sized. Owned, because a mapped range stops being
 * readable once its buffer is unmapped. Exactly sized, because GPU buffers hold whole
 * 32-bit words: a 5-byte payload sits in 8, and the 3 extra bytes are real bits from
 * the carrier rather than padding, so they must not leak into the result.
 */
export function copyMappedBytes(mapped: ArrayBuffer, byteLength: number): Uint8Array {
  return new Uint8Array(mapped, 0, byteLength).slice();
}

/**
 * Read `byteLength` bytes back from a GPU storage buffer.
 *
 * TypeGPU's `read()` decodes a buffer into a plain array of numbers one element at a
 * time, which for a whole image costs far more than the transfer itself. Copying the
 * raw bytes into a mappable staging buffer and taking them out in one go avoids that.
 */
async function readBytes(
  device: GPUDevice,
  buffer: GPUBuffer,
  byteLength: number,
): Promise<Uint8Array> {
  const size = Math.ceil(byteLength / BYTES_PER_WORD) * BYTES_PER_WORD;
  const staging = device.createBuffer({
    size,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  try {
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, staging, 0, size);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    return copyMappedBytes(staging.getMappedRange(), byteLength);
  } finally {
    staging.destroy();
  }
}

// ---------------------------------------------------------------------------
// Shared bit helpers — run on the CPU (plain calls) and on the GPU (TGSL)
// ---------------------------------------------------------------------------

/**
 * Extract sub-byte `subIndex` (0-3) from an already-loaded word. Little-endian, so
 * byte `k` of a buffer lives in word `k >> 2` at sub-index `k & 3`.
 *
 * Helpers take **scalars, never storage arrays**: WGSL cannot pass a runtime-sized
 * `array<u32>` to a function by value, so the kernels index the buffer and hand the
 * loaded word down. The `'use gpu'` directive lets TypeGPU compile these to WGSL
 * while they remain ordinary TypeScript, callable — and unit-testable — from Node.
 */
export function byteOfWord(word: number, subIndex: number): number {
  'use gpu';
  return (word >> (subIndex * gpuData.u32(BITS_PER_BYTE))) & gpuData.u32(0xff);
}

/** Read bit `bitFromMsb` (0 = most significant) of a byte, as `embedBytes` writes them. */
export function bitOfByte(byte: number, bitFromMsb: number): number {
  'use gpu';
  return (byte >> (gpuData.u32(7) - bitFromMsb)) & gpuData.u32(1);
}

/**
 * Write `bit` into bit-plane `plane` of `byte`, leaving the other seven bits alone:
 * clear the target plane, then OR the bit in. Clearing first is required — OR alone
 * can only turn a bit on. Masked to a byte so CPU and GPU agree (JS `~` yields a
 * signed 32-bit value).
 *
 * Every literal is wrapped in `gpuData.u32`. An unwrapped one is an *abstract int*,
 * which `~` materialises as `i32`; WGSL has no implicit i32/u32 conversion, so
 * `byte & ~(1 << plane)` fails to compile on a real device with "no matching
 * overload for operator & (u32, i32)". TypeGPU resolves such code to WGSL happily,
 * so only the device's shader compiler catches it. On the CPU `gpuData.u32(x)` is
 * the identity, so these helpers still run unchanged in Node.
 */
export function setBitPlane(byte: number, plane: number, bit: number): number {
  'use gpu';
  return (byte & (~(gpuData.u32(1) << plane) & gpuData.u32(0xff))) | (bit << plane);
}

/**
 * Replace sub-byte `subIndex` (0-3) of `word` with `byte`. Note `>>>` is rejected by
 * TypeGPU, so the result is left as JS's signed 32-bit value; the bit pattern is
 * identical to the GPU's `u32`, and callers that need an unsigned number apply
 * `>>> 0` themselves.
 */
export function withByte(word: number, subIndex: number, byte: number): number {
  'use gpu';
  const shift = subIndex * gpuData.u32(BITS_PER_BYTE);
  return (word & ~(gpuData.u32(0xff) << shift)) | (byte << shift);
}

/**
 * How many workgroups to dispatch for `blockCount` blocks of work.
 *
 * WebGPU caps each dispatch dimension at `maxComputeWorkgroupsPerDimension`,
 * whose spec-mandated default is 65,535. One workgroup per
 * {@link WORKGROUP_SIZE} blocks would therefore break above ~4.2 million blocks
 * — for an RGBA carrier that is one block per pixel, so encoding anything larger
 * than 2048x2048 would be rejected outright, which is precisely the size range
 * the GPU path exists to serve.
 *
 * So the count is clamped here and the kernels grid-stride over the remainder:
 * each worker processes blocks `workerIndex`, `workerIndex + totalWorkerCount`,
 * `workerIndex + 2 * totalWorkerCount`, and so on. Worker count is then
 * independent of problem size and no carrier is too large.
 *
 * The limit is read from the device rather than hardcoded, so an adapter that
 * grants more than the default is actually used.
 */
export function workgroupCountFor(device: GPUDevice, blockCount: number): number {
  const requested = Math.ceil(blockCount / WORKGROUP_SIZE);
  const permitted = device.limits.maxComputeWorkgroupsPerDimension;
  return Math.max(1, Math.min(requested, permitted));
}

// ---------------------------------------------------------------------------
// GPU resources
// ---------------------------------------------------------------------------

/**
 * Fields both kernels need. Every value here is precomputed on the host —
 * including each one that would otherwise force a division in the shader — and
 * the block sizes are what let a worker derive its origin by multiplication.
 */
const sharedParams = {
  slotsPerPixel: gpuData.u32,
  carrierChannels: gpuData.u32,
  wordsPerBlock: gpuData.u32,
  pixelsPerBlock: gpuData.u32,
  /** Words in the output buffer — the bound each kernel clamps its writes to. */
  numWords: gpuData.u32,
  /**
   * Total blocks of work in this dispatch. The grid-stride loop in each kernel
   * runs until it passes this, so it is the problem size rather than the worker
   * count — the two are deliberately decoupled (see {@link workgroupCountFor}).
   */
  blockCount: gpuData.u32,
} as const;

/**
 * Uniforms for the embed kernel. The two extra fields are both end-of-data
 * bounds: one for the payload, one for the carrier.
 */
const EncodeParams = gpuData.struct({
  ...sharedParams,
  /** Total bits in the framed stream; bits at or past this keep the carrier's value. */
  totalBits: gpuData.u32,
  /** Carrier length in bytes, so the final block skips any past-the-end bytes. */
  totalBytes: gpuData.u32,
});

/**
 * Uniforms for the extract kernel. It needs no end-of-data bound: the host sizes
 * the output buffer and slices the readback to the payload length. Instead it
 * needs where to start, since decoding begins after the framing header.
 */
const DecodeParams = gpuData.struct({
  ...sharedParams,
  /** Pixel and slot the first harvested bit lives in, both computed on the host. */
  startPixel: gpuData.u32,
  startSlot: gpuData.u32,
});

/**
 * Bindings for the embed kernel. Named entries replace hand-synced `@binding(n)`
 * indices — the layout and the kernel cannot drift apart without a type error.
 */
const encodeLayout = tgpu.bindGroupLayout({
  carrier: { storage: (n: number) => gpuData.arrayOf(gpuData.u32, n), access: 'readonly' },
  stream: { storage: (n: number) => gpuData.arrayOf(gpuData.u32, n), access: 'readonly' },
  plan: { storage: (n: number) => gpuData.arrayOf(gpuData.u32, n), access: 'readonly' },
  output: { storage: (n: number) => gpuData.arrayOf(gpuData.u32, n), access: 'mutable' },
  params: { uniform: EncodeParams },
});

/** Bindings for the extract kernel. */
const decodeLayout = tgpu.bindGroupLayout({
  carrier: { storage: (n: number) => gpuData.arrayOf(gpuData.u32, n), access: 'readonly' },
  plan: { storage: (n: number) => gpuData.arrayOf(gpuData.u32, n), access: 'readonly' },
  output: { storage: (n: number) => gpuData.arrayOf(gpuData.u32, n), access: 'mutable' },
  params: { uniform: DecodeParams },
});

/**
 * Embed kernel — one worker per aligned block (see {@link blockSizing}), striding
 * across the grid so that the number of workers never depends on the carrier size.
 *
 * For each block it owns, the worker first copies that block's words from the
 * carrier to the output, then read-modify-writes only those words. Because blocks
 * are disjoint and word-aligned, it is the sole writer of every word it touches,
 * so no other worker can interleave — the reason no atomics are needed. Alpha is
 * never visited (the channel loop stops at `EMBEDDABLE_CHANNELS`), so it passes
 * through byte-exact, and bytes whose bit index is past the stream keep their
 * carrier value.
 */
const encodeKernel = tgpu['~unstable'].computeFn({
  in: {
    gid: gpuData.builtin.globalInvocationId,
    numWorkgroups: gpuData.builtin.numWorkgroups,
  },
  workgroupSize: [WORKGROUP_SIZE],
})((input) => {
  const params = encodeLayout.$.params;
  // Every worker advances by the size of the whole grid, so consecutive workers
  // stay on consecutive blocks at every step — which keeps their reads adjacent
  // in memory. Handing each worker a contiguous chunk instead would partition the
  // work just as correctly but scatter those reads.
  const totalWorkerCount = input.numWorkgroups.x * gpuData.u32(WORKGROUP_SIZE);

  for (
    let blockIndex = input.gid.x;
    blockIndex < params.blockCount;
    blockIndex += totalWorkerCount
  ) {
    const blockFirstWordIndex = blockIndex * params.wordsPerBlock;
    const blockFirstPixelIndex = blockIndex * params.pixelsPerBlock;

    // Copy this block's words through, so untouched bytes (alpha, and everything
    // past the payload) keep their original values.
    for (
      let localWordIndex = gpuData.u32(0);
      localWordIndex < params.wordsPerBlock;
      localWordIndex++
    ) {
      const globalWordIndex = blockFirstWordIndex + localWordIndex;
      if (globalWordIndex < params.numWords) {
        encodeLayout.$.output[globalWordIndex] = encodeLayout.$.carrier[globalWordIndex]!;
      }
    }

    // Walk this block's pixels and their embeddable channels. Both indices are
    // multiplications off the block origin, so no division is ever needed. The
    // channel loop stops before alpha, which is therefore never written.
    for (
      let localPixelIndex = gpuData.u32(0);
      localPixelIndex < params.pixelsPerBlock;
      localPixelIndex++
    ) {
      for (let channel = gpuData.u32(0); channel < gpuData.u32(EMBEDDABLE_CHANNELS); channel++) {
        const localByteIndex = localPixelIndex * params.carrierChannels + channel;
        const globalByteIndex = blockFirstWordIndex * gpuData.u32(BYTES_PER_WORD) + localByteIndex;
        if (globalByteIndex >= params.totalBytes) {
          continue;
        }
        const globalWordIndex = blockFirstWordIndex + (localByteIndex >> gpuData.u32(2));
        if (globalWordIndex >= params.numWords) {
          continue;
        }
        const globalPixelIndex = blockFirstPixelIndex + localPixelIndex;

        let byte = byteOfWord(
          encodeLayout.$.output[globalWordIndex]!,
          localByteIndex & gpuData.u32(3),
        );
        // Every slot targeting this channel contributes one payload bit.
        for (let slot = gpuData.u32(0); slot < params.slotsPerPixel; slot++) {
          if (encodeLayout.$.plan[gpuData.u32(2) * slot]! !== channel) {
            continue;
          }
          const streamBitIndex = globalPixelIndex * params.slotsPerPixel + slot;
          if (streamBitIndex >= params.totalBits) {
            continue;
          }
          const streamByteIndex = streamBitIndex >> gpuData.u32(3);
          const streamByte = byteOfWord(
            encodeLayout.$.stream[streamByteIndex >> gpuData.u32(2)]!,
            streamByteIndex & gpuData.u32(3),
          );
          byte = setBitPlane(
            byte,
            encodeLayout.$.plan[gpuData.u32(2) * slot + gpuData.u32(1)]!,
            bitOfByte(streamByte, streamBitIndex & gpuData.u32(7)),
          );
        }
        encodeLayout.$.output[globalWordIndex] = withByte(
          encodeLayout.$.output[globalWordIndex]!,
          localByteIndex & gpuData.u32(3),
          byte,
        );
      }
    }
  }
});

/**
 * Extract kernel — one worker per aligned output block (see
 * {@link decodeBlockSizing}), sole writer of that block's output words, striding
 * across the grid on the same principle as the embed kernel.
 *
 * The host supplies the pixel/slot of the first harvested bit, so for each block
 * the worker starts at `startPixel + blockIndex * pixelsPerBlock` (multiplication,
 * no division) and walks the slot sequence forward, rolling to the next pixel when
 * the current pixel's slots run out — the same cursor as `extractBytes` in
 * `lsb.ts`. The cursor is re-derived per block, never carried between them.
 */
const decodeKernel = tgpu['~unstable'].computeFn({
  in: {
    gid: gpuData.builtin.globalInvocationId,
    numWorkgroups: gpuData.builtin.numWorkgroups,
  },
  workgroupSize: [WORKGROUP_SIZE],
})((input) => {
  const params = decodeLayout.$.params;
  const totalWorkerCount = input.numWorkgroups.x * gpuData.u32(WORKGROUP_SIZE);

  for (
    let blockIndex = input.gid.x;
    blockIndex < params.blockCount;
    blockIndex += totalWorkerCount
  ) {
    const blockFirstWordIndex = blockIndex * params.wordsPerBlock;

    let globalPixelIndex = params.startPixel + blockIndex * params.pixelsPerBlock;
    let slot = params.startSlot;

    for (
      let localWordIndex = gpuData.u32(0);
      localWordIndex < params.wordsPerBlock;
      localWordIndex++
    ) {
      const globalWordIndex = blockFirstWordIndex + localWordIndex;
      let word = gpuData.u32(0);
      for (
        let subByteIndex = gpuData.u32(0);
        subByteIndex < gpuData.u32(BYTES_PER_WORD);
        subByteIndex++
      ) {
        let byte = gpuData.u32(0);
        for (let bitInByte = gpuData.u32(0); bitInByte < gpuData.u32(BITS_PER_BYTE); bitInByte++) {
          const channel = decodeLayout.$.plan[gpuData.u32(2) * slot]!;
          const plane = decodeLayout.$.plan[gpuData.u32(2) * slot + gpuData.u32(1)]!;
          const carrierByteIndex = globalPixelIndex * params.carrierChannels + channel;
          const carrierByte = byteOfWord(
            decodeLayout.$.carrier[carrierByteIndex >> gpuData.u32(2)]!,
            carrierByteIndex & gpuData.u32(3),
          );
          // Most-significant bit first, mirroring how embedBytes wrote them.
          byte = byte | (((carrierByte >> plane) & gpuData.u32(1)) << (gpuData.u32(7) - bitInByte));
          slot = slot + gpuData.u32(1);
          if (slot >= params.slotsPerPixel) {
            slot = gpuData.u32(0);
            globalPixelIndex = globalPixelIndex + gpuData.u32(1);
          }
        }
        word = withByte(word, subByteIndex, byte);
      }
      if (globalWordIndex < params.numWords) {
        decodeLayout.$.output[globalWordIndex] = word;
      }
    }
  }
});

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

/** Embed `stream` into `carrierImage` on the GPU. */
async function encodeOnGpu(
  device: GPUDevice,
  carrierImage: PixelBuffer,
  stream: Uint8Array,
  plan: EmbedPlan,
): Promise<PixelBuffer> {
  const root = tgpu.initFromDevice({ device });
  try {
    const carrierWords = packBytesToWords(carrierImage.data);
    const streamWords = packBytesToWords(stream);
    const planWords = flattenPlan(plan);
    const { wordsPerBlock, pixelsPerBlock } = blockSizing(carrierImage.channels);
    const numWords = carrierWords.length;
    const blockCount = Math.ceil(numWords / wordsPerBlock);

    // Typed arrays go straight in: TypeGPU copies them into the buffer in one go,
    // while a plain array of numbers is written one element at a time. Converting
    // the carrier to a plain array first was most of the cost of a GPU encode.
    const carrierBuffer = root
      .createBuffer(gpuData.arrayOf(gpuData.u32, numWords), carrierWords)
      .$usage('storage');
    // A zero-length storage buffer is invalid, so keep at least one word.
    const streamBuf = root
      .createBuffer(
        gpuData.arrayOf(gpuData.u32, Math.max(1, streamWords.length)),
        streamWords.length > 0 ? streamWords : new Uint32Array(1),
      )
      .$usage('storage');
    const planBuf = root
      .createBuffer(gpuData.arrayOf(gpuData.u32, planWords.length), planWords)
      .$usage('storage');
    const output = root.createBuffer(gpuData.arrayOf(gpuData.u32, numWords)).$usage('storage');
    const params = root
      .createBuffer(EncodeParams, {
        slotsPerPixel: plan.slotChannel.length,
        carrierChannels: carrierImage.channels,
        wordsPerBlock,
        pixelsPerBlock,
        numWords,
        blockCount,
        totalBits: stream.length * BITS_PER_BYTE,
        totalBytes: carrierImage.data.length,
      })
      .$usage('uniform');

    const bindGroup = root.createBindGroup(encodeLayout, {
      carrier: carrierBuffer,
      stream: streamBuf,
      plan: planBuf,
      output,
      params,
    });

    device.pushErrorScope('validation');
    root
      .createComputePipeline({ compute: encodeKernel })
      .with(bindGroup)
      .dispatchWorkgroups(workgroupCountFor(device, blockCount));

    const bytes = await readBytes(device, root.unwrap(output), carrierImage.data.length);
    const error = await device.popErrorScope();
    if (error) {
      throw new GpuBackendError(`GPU validation error during encode: ${error.message}`);
    }

    return { ...carrierImage, data: new Uint8ClampedArray(bytes.buffer) };
  } finally {
    root.destroy();
  }
}

/**
 * Extract the payload from `carrierImage` on the GPU. The framing header is a handful of
 * bytes, so it is read and validated on the CPU with the shared {@link extractBytes}
 * / {@link readFramedLength} — identical `MalformedStegoError` semantics — and only
 * the bulk payload gather runs on the GPU.
 */
async function decodeOnGpu(
  device: GPUDevice,
  carrierImage: PixelBuffer,
  plan: EmbedPlan,
  framing: Framing,
): Promise<Payload> {
  const slotsPerPixel = plan.slotChannel.length;
  // Header parsing is shared with the CPU codec, so MalformedStegoError behaviour
  // cannot drift between backends. Only the bulk payload gather runs on the GPU.
  const { startByte, count } = readPayloadExtent(carrierImage, plan, framing);
  if (count === 0) {
    return new Uint8Array(0);
  }

  const root = tgpu.initFromDevice({ device });
  try {
    const carrierWords = packBytesToWords(carrierImage.data);
    const planWords = flattenPlan(plan);
    const { wordsPerBlock, pixelsPerBlock } = decodeBlockSizing(slotsPerPixel);
    const numWords = Math.ceil(count / BYTES_PER_WORD);
    const blockCount = Math.ceil(numWords / wordsPerBlock);

    // The one division decode needs, done here in JS where it is exact.
    const startBit = startByte * BITS_PER_BYTE;
    const startPixel = Math.floor(startBit / slotsPerPixel);
    const startSlot = startBit % slotsPerPixel;

    const carrierBuffer = root
      .createBuffer(gpuData.arrayOf(gpuData.u32, carrierWords.length), carrierWords)
      .$usage('storage');
    const planBuf = root
      .createBuffer(gpuData.arrayOf(gpuData.u32, planWords.length), planWords)
      .$usage('storage');
    const output = root.createBuffer(gpuData.arrayOf(gpuData.u32, numWords)).$usage('storage');
    const params = root
      .createBuffer(DecodeParams, {
        slotsPerPixel,
        carrierChannels: carrierImage.channels,
        wordsPerBlock,
        pixelsPerBlock,
        numWords,
        blockCount,
        startPixel,
        startSlot,
      })
      .$usage('uniform');

    const bindGroup = root.createBindGroup(decodeLayout, {
      carrier: carrierBuffer,
      plan: planBuf,
      output,
      params,
    });

    device.pushErrorScope('validation');
    root
      .createComputePipeline({ compute: decodeKernel })
      .with(bindGroup)
      .dispatchWorkgroups(workgroupCountFor(device, blockCount));

    const payload = await readBytes(device, root.unwrap(output), count);
    const error = await device.popErrorScope();
    if (error) {
      throw new GpuBackendError(`GPU validation error during decode: ${error.message}`);
    }

    return payload;
  } finally {
    root.destroy();
  }
}

// ---------------------------------------------------------------------------
// Codec
// ---------------------------------------------------------------------------

/**
 * Asynchronously construct an LSB codec, resolving the GPU device up front. Async
 * because device acquisition ({@link resolveGpuDevice}) is async; the returned codec
 * then picks GPU or CPU per call.
 */
export async function createLsbCodec(options: GpuLsbOptions = {}): Promise<GpuLsbCodec> {
  const device = await resolveGpuDevice(options.gpu);
  return new GpuLsbCodec(options, device);
}

/**
 * LSB codec with an optional GPU fast path and automatic CPU fallback.
 *
 * Prefer the {@link createLsbCodec} factory; the constructor is public only so an
 * already-resolved device can be injected (e.g. in tests). Everything except the
 * embed/extract loop is shared with {@link LsbCodec}.
 */
export class GpuLsbCodec implements StegoCodec {
  readonly name = 'lsb';
  private readonly cpu: LsbCodec;
  private readonly plan: EmbedPlan;
  private readonly framing: Framing;
  private readonly device: GPUDevice | null;
  private readonly minGpuBytes: number;

  constructor(options: GpuLsbOptions, device: GPUDevice | null) {
    // LsbCodec validates channelMasks/framing and is the CPU fallback. Capacity
    // comes from it directly; header parsing is shared through the free function
    // readPayloadExtent, which both backends call. The plan is rebuilt here (from
    // the same defaults) to drive the kernels.
    this.cpu = new LsbCodec(options);
    this.plan = buildPlan(options.channelMasks ?? DEFAULT_CHANNEL_MASKS);
    this.framing = options.framing ?? Framing.FULL;
    this.device = device;
    const minGpuBytes = options.minGpuBytes ?? DEFAULT_MIN_GPU_BYTES;
    if (!Number.isFinite(minGpuBytes) || minGpuBytes < 0) {
      throw new RangeError(`minGpuBytes must be a non-negative finite number, got ${minGpuBytes}`);
    }
    this.minGpuBytes = minGpuBytes;
  }

  /** Whether a GPU device was acquired for this codec. */
  get hasGpu(): boolean {
    return this.device !== null;
  }

  /** Usable payload capacity of `carrierImage`, in bytes, net of the framing header. */
  capacity(carrierImage: PixelBuffer): number {
    return this.cpu.capacity(carrierImage);
  }

  /** Which backend {@link encode}/{@link decode} will use for `carrierImage`. */
  backendFor(carrierImage: PixelBuffer): CodecBackend {
    return this.usesGpu(carrierImage) ? CodecBackend.GPU : CodecBackend.CPU;
  }

  async encode(carrierImage: PixelBuffer, payload: Payload): Promise<PixelBuffer> {
    if (!this.usesGpu(carrierImage)) {
      return this.cpu.encode(carrierImage, payload);
    }
    // Reuse framing and the exact capacity guard from the CPU codec; only the
    // embed loop differs.
    assertValidPixelBuffer(carrierImage);
    const stream = addFraming(payload, this.framing);
    if (stream.length > storableBytes(carrierImage, this.plan.slotChannel.length)) {
      throw new CapacityExceededError(payload.length, this.cpu.capacity(carrierImage));
    }
    return encodeOnGpu(this.device!, carrierImage, stream, this.plan);
  }

  async decode(carrierImage: PixelBuffer): Promise<Payload> {
    if (!this.usesGpu(carrierImage)) {
      return this.cpu.decode(carrierImage);
    }
    assertValidPixelBuffer(carrierImage);
    return decodeOnGpu(this.device!, carrierImage, this.plan, this.framing);
  }

  /**
   * True when a device is present and `carrierImage` sits within the GPU's usable
   * size window: at or above the {@link minGpuBytes} threshold (below which the
   * round-trip overhead is not worth it) and at or below
   * {@link maxGpuCarrierBytes} (above which the GPU path would overflow a `u32`
   * bound or exceed the device's storage-buffer limit). Outside that window the
   * caller falls back to the CPU codec.
   */
  private usesGpu(carrierImage: PixelBuffer): boolean {
    if (this.device === null) {
      return false;
    }
    const bytes = carrierImage.data.length;
    return bytes >= this.minGpuBytes && bytes <= maxGpuCarrierBytes(this.device);
  }
}

/** The compute kernels, exposed so tests can resolve them to WGSL without a device. */
export const kernels = { encode: encodeKernel, decode: decodeKernel };
