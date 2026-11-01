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
 *
 * What any GPU codec needs, whatever its algorithm — the backend names, the GPU
 * error, moving bytes to and from the GPU, freeing a call's buffers and catching its
 * errors, and dispatch sizing — lives in `gpu-codec.ts`. This module keeps only what
 * is specific to LSB.
 */
import * as gpuData from 'typegpu/data';
import tgpu, { type TgpuComputePipeline, type TgpuRoot } from 'typegpu';
import { assertValidPixelBuffer, EMBEDDABLE_CHANNELS, type PixelBuffer } from './pixel-buffer';
import { CapacityExceededError, type Payload, type StegoCodec } from './codec';
import { addFraming, Framing } from './framing';
import { resolveGpuDevice, type GpuPreference } from './gpu';
import {
  BYTES_PER_WORD,
  CodecBackend,
  Operation,
  WORKGROUP_SIZE,
  packBytesToWords,
  readBytes,
  withCallBuffers,
  withErrorScope,
  workgroupCountFor,
} from './gpu-codec';
import {
  LsbCodec,
  buildPlan,
  storableBytes,
  readPayloadExtent,
  BITS_PER_BYTE,
  DEFAULT_CHANNEL_MASKS,
  DEFAULT_PIXEL_STRIDE,
  type EmbedPlan,
  type LsbOptions,
} from './lsb';

/** Bits in one GPU word — the alignment decode blocks are sized against. */
const BITS_PER_WORD = BYTES_PER_WORD * BITS_PER_BYTE;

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
 * 1. **`u32` uniforms.** `totalBits`, `numWords`, `blockCount` and the byte offsets
 *    the kernels compute are `u32`. The tightest is `totalBits = storableBytes * 8`,
 *    and `storableBytes <= carrier bytes`, so a carrier at or beyond `2^32 / 8`
 *    (512 MiB) would silently wrap `totalBits` and corrupt the embed bound.
 * 2. **Storage-buffer binding size.** The carrier-sized storage buffers (the embed
 *    output, the extract carrier) must each fit `maxStorageBufferBindingSize`
 *    (WebGPU's default is 128 MiB, i.e. below the `u32` ceiling — so with default
 *    limits this is what bites first).
 */
export function maxGpuCarrierBytes(device: GPUDevice): number {
  const u32BitBound = Math.floor(0xffffffff / BITS_PER_BYTE);
  return Math.min(u32BitBound, device.limits.maxStorageBufferBindingSize);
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
 * Size the embed block: how many pixels, taken in the order the stream fills them,
 * one worker handles. A block's first pixel is a plain multiple of the worker index,
 * so the kernel needs no division to find it.
 *
 * Workers must never write the same word. At a pixel stride of 1, neighbouring
 * pixels share words: the two rulers here are measured in **bytes**, a `u32` word
 * is 4 bytes and a pixel is `carrierChannels` (3 or 4), so they coincide every
 * `lcm(carrierChannels, 4)` bytes. A block of that many bytes gives each worker
 * whole words of its own:
 *
 * - RGBA (4): lcm(4, 4) = 4 bytes  -> 1 word, 1 pixel.
 * - RGB  (3): lcm(3, 4) = 12 bytes -> 3 words, 4 pixels.
 *
 * At a stride of 2 or more, pixels in the order never share a word. The kernel
 * touches a pixel's first 3 bytes only, and the next pixel in the order starts 6 or
 * more bytes after the first of them, so at least 4 bytes after the last. Any block
 * size would do; keeping the same one keeps one code path.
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
  /**
   * How far apart, in bytes, the pixels in the order are: `pixelStride *
   * carrierChannels`. A pixel's first byte is `orderIndex * pixelStrideBytes`.
   */
  pixelStrideBytes: gpuData.u32,
  /** Pixels, in the order, per block. */
  pixelsPerBlock: gpuData.u32,
  /**
   * Total blocks of work in this dispatch. The grid-stride loop in each kernel
   * runs until it passes this, so it is the problem size rather than the worker
   * count — the two are deliberately decoupled (see {@link workgroupCountFor}).
   */
  blockCount: gpuData.u32,
} as const;

/**
 * Uniforms for the embed kernel. The two extra fields are both end-of-stream
 * bounds: one in pixels, for whole pixels past the stream, and one in bits, for
 * the slots of the last pixel that the stream doesn't reach.
 */
const EncodeParams = gpuData.struct({
  ...sharedParams,
  /** Pixels in the order that hold stream bits: the only pixels the kernel visits. */
  filledPixelCount: gpuData.u32,
  /** Total bits in the framed stream; slots at or past this keep the carrier's bit. */
  totalBits: gpuData.u32,
});

/**
 * Uniforms for the extract kernel. It needs no end-of-data bound: the host sizes
 * the output buffer and slices the readback to the payload length. Instead it
 * needs where to start, since decoding begins after the framing header.
 */
const DecodeParams = gpuData.struct({
  ...sharedParams,
  /** Output words per block. */
  wordsPerBlock: gpuData.u32,
  /** Words in the output buffer — the bound the kernel clamps its writes to. */
  numWords: gpuData.u32,
  /** Order index and slot the first harvested bit lives in, both computed on the host. */
  startOrderIndex: gpuData.u32,
  startSlot: gpuData.u32,
});

/**
 * Bindings for the embed kernel. Named entries replace hand-synced `@binding(n)`
 * indices — the layout and the kernel cannot drift apart without a type error.
 * There's no carrier: the output buffer starts as a copy of it, and the kernel edits
 * that copy in place.
 */
const encodeLayout = tgpu.bindGroupLayout({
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
 * Embed kernel — one worker per block of pixels, taken in the order the stream
 * fills them (see {@link blockSizing}), striding across the grid so that the number
 * of workers never depends on the carrier size.
 *
 * The output buffer starts as an upload of the carrier, so the kernel only edits
 * the bytes that change. For each pixel in its block, the worker finds the pixel's
 * first byte by multiplication, `orderIndex * pixelStrideBytes`, and
 * read-modify-writes its words. No two workers' pixels share a word (see
 * {@link blockSizing}), so each worker is the sole writer of every word it touches,
 * and no other worker can interleave — the reason no atomics are needed. Alpha is
 * never visited (the channel loop stops at `EMBEDDABLE_CHANNELS`), and neither are
 * the pixels the stream doesn't reach, so both keep their carrier values.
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
  // stay on consecutive blocks at every step — which keeps their memory accesses
  // close together. Handing each worker a contiguous chunk instead would partition
  // the work just as correctly but scatter those accesses.
  const totalWorkerCount = input.numWorkgroups.x * gpuData.u32(WORKGROUP_SIZE);

  for (
    let blockIndex = input.gid.x;
    blockIndex < params.blockCount;
    blockIndex += totalWorkerCount
  ) {
    const blockFirstOrderIndex = blockIndex * params.pixelsPerBlock;

    // Walk this block's pixels and their embeddable channels. Every index is a
    // multiplication off the block origin, so no division is ever needed. The
    // channel loop stops before alpha, which is therefore never written.
    for (
      let localPixelIndex = gpuData.u32(0);
      localPixelIndex < params.pixelsPerBlock;
      localPixelIndex++
    ) {
      const orderIndex = blockFirstOrderIndex + localPixelIndex;
      // The last block can run past the stream's last pixel.
      if (orderIndex >= params.filledPixelCount) {
        continue;
      }
      const pixelFirstByteIndex = orderIndex * params.pixelStrideBytes;

      for (let channel = gpuData.u32(0); channel < gpuData.u32(EMBEDDABLE_CHANNELS); channel++) {
        const globalByteIndex = pixelFirstByteIndex + channel;
        const globalWordIndex = globalByteIndex >> gpuData.u32(2);

        let byte = byteOfWord(
          encodeLayout.$.output[globalWordIndex]!,
          globalByteIndex & gpuData.u32(3),
        );
        // Every slot targeting this channel contributes one payload bit.
        for (let slot = gpuData.u32(0); slot < params.slotsPerPixel; slot++) {
          if (encodeLayout.$.plan[gpuData.u32(2) * slot]! !== channel) {
            continue;
          }
          const streamBitIndex = orderIndex * params.slotsPerPixel + slot;
          if (streamBitIndex >= params.totalBits) {
            continue;
          }
          const streamByteIndex = streamBitIndex >> gpuData.u32(3);
          const streamByte = byteOfWord(
            encodeLayout.$.stream[streamByteIndex >> gpuData.u32(2)]!,
            streamByteIndex & gpuData.u32(3),
          );
          const streamBit = bitOfByte(streamByte, streamBitIndex & gpuData.u32(7));
          const plane = encodeLayout.$.plan[gpuData.u32(2) * slot + gpuData.u32(1)]!;
          byte = setBitPlane(byte, plane, streamBit);
        }
        encodeLayout.$.output[globalWordIndex] = withByte(
          encodeLayout.$.output[globalWordIndex]!,
          globalByteIndex & gpuData.u32(3),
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
 * The host supplies the order index and slot of the first harvested bit, so for
 * each block the worker starts at `startOrderIndex + blockIndex * pixelsPerBlock`
 * (multiplication, no division) and walks the slot sequence forward, rolling to the
 * next pixel in the order when the current pixel's slots run out — the same cursor
 * as `extractBytes` in `lsb.ts`. A pixel's bytes start at `orderIndex *
 * pixelStrideBytes`, so the pixel stride costs one multiplication. The cursor is
 * re-derived per block, never carried between them.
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

    let orderIndex = params.startOrderIndex + blockIndex * params.pixelsPerBlock;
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
        for (
          let bitFromMsb = gpuData.u32(0);
          bitFromMsb < gpuData.u32(BITS_PER_BYTE);
          bitFromMsb++
        ) {
          const channel = decodeLayout.$.plan[gpuData.u32(2) * slot]!;
          const plane = decodeLayout.$.plan[gpuData.u32(2) * slot + gpuData.u32(1)]!;
          const carrierByteIndex = orderIndex * params.pixelStrideBytes + channel;
          const carrierByte = byteOfWord(
            decodeLayout.$.carrier[carrierByteIndex >> gpuData.u32(2)]!,
            carrierByteIndex & gpuData.u32(3),
          );
          const carrierBit = (carrierByte >> plane) & gpuData.u32(1);
          // Most significant bit first, mirroring how embedBytes wrote them.
          byte = byte | (carrierBit << (gpuData.u32(7) - bitFromMsb));
          slot = slot + gpuData.u32(1);
          if (slot >= params.slotsPerPixel) {
            slot = gpuData.u32(0);
            orderIndex = orderIndex + gpuData.u32(1);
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

/**
 * What a codec builds once and keeps, instead of rebuilding on every call: a TypeGPU
 * root for its device, and the two compute pipelines. TypeGPU compiles a pipeline the
 * first time it runs and reuses the result after that. So a codec's first GPU encode
 * compiles the embed kernel, its first GPU decode compiles the extract kernel, and
 * later calls compile nothing.
 */
interface LsbPipelines {
  readonly root: TgpuRoot;
  readonly encodePipeline: TgpuComputePipeline;
  readonly decodePipeline: TgpuComputePipeline;
}

/** Build a codec's root and pipelines. Nothing runs on the GPU until the first call. */
function buildLsbPipelines(device: GPUDevice): LsbPipelines {
  const root = tgpu.initFromDevice({ device });
  return {
    root,
    encodePipeline: root.createComputePipeline({ compute: encodeKernel }),
    decodePipeline: root.createComputePipeline({ compute: decodeKernel }),
  };
}

/**
 * How far apart, in bytes, the pixels in the order are: `pixelStride * carrierChannels`.
 * It's a `u32` uniform, and a stride can be any safe integer, so the stride is capped
 * at the pixel count. That changes nothing, since a stride at or past the pixel count
 * reaches pixel 0 only either way. Capped, the value is at most the carrier's byte
 * length, which {@link maxGpuCarrierBytes} keeps within a `u32`.
 */
function pixelStrideBytes(carrierImage: PixelBuffer, plan: EmbedPlan): number {
  const pixelCount = carrierImage.width * carrierImage.height;
  return Math.min(plan.pixelStride, pixelCount) * carrierImage.channels;
}

/**
 * Embed `stream` into `carrierImage` on the GPU. The output buffer starts as an upload
 * of the carrier, and the kernel edits it in place, visiting only the pixels the
 * stream reaches. Every buffer the call creates is destroyed when it ends, whether it
 * succeeds or throws.
 */
async function encodeOnGpu(
  pipelines: LsbPipelines,
  carrierImage: PixelBuffer,
  stream: Uint8Array,
  plan: EmbedPlan,
): Promise<PixelBuffer> {
  const { root, encodePipeline } = pipelines;
  const device = root.device;
  const carrierWords = packBytesToWords(carrierImage.data);
  const streamWords = packBytesToWords(stream);
  const planWords = flattenPlan(plan);
  const slotsPerPixel = plan.slotChannel.length;
  const totalBits = stream.length * BITS_PER_BYTE;
  // The pixels in the order that hold stream bits. The capacity check has already made
  // sure they're all inside the image.
  const filledPixelCount = Math.ceil(totalBits / slotsPerPixel);
  const { pixelsPerBlock } = blockSizing(carrierImage.channels);
  const blockCount = Math.ceil(filledPixelCount / pixelsPerBlock);

  return withCallBuffers(async (track) => {
    // The output starts as the carrier. Typed arrays go straight in: TypeGPU copies
    // them into the buffer in one go, while a plain array of numbers is written one
    // element at a time. Converting the carrier to a plain array first was most of
    // the cost of a GPU encode.
    const outputBuffer = track(
      root
        .createBuffer(gpuData.arrayOf(gpuData.u32, carrierWords.length), carrierWords)
        .$usage('storage'),
    );
    // A zero-length storage buffer is invalid, so keep at least one word.
    const streamBuffer = track(
      root
        .createBuffer(
          gpuData.arrayOf(gpuData.u32, Math.max(1, streamWords.length)),
          streamWords.length > 0 ? streamWords : new Uint32Array(1),
        )
        .$usage('storage'),
    );
    const planBuffer = track(
      root
        .createBuffer(gpuData.arrayOf(gpuData.u32, planWords.length), planWords)
        .$usage('storage'),
    );
    const paramsBuffer = track(
      root
        .createBuffer(EncodeParams, {
          slotsPerPixel,
          pixelStrideBytes: pixelStrideBytes(carrierImage, plan),
          pixelsPerBlock,
          blockCount,
          filledPixelCount,
          totalBits,
        })
        .$usage('uniform'),
    );

    const bindGroup = root.createBindGroup(encodeLayout, {
      stream: streamBuffer,
      plan: planBuffer,
      output: outputBuffer,
      params: paramsBuffer,
    });

    const outputBytes = await withErrorScope(device, Operation.ENCODE, () => {
      encodePipeline.with(bindGroup).dispatchWorkgroups(workgroupCountFor(device, blockCount));
      return readBytes(device, root.unwrap(outputBuffer), carrierImage.data.length);
    });

    return { ...carrierImage, data: new Uint8ClampedArray(outputBytes.buffer) };
  });
}

/**
 * Extract the payload from `carrierImage` on the GPU. The framing header is a handful of
 * bytes, so it is read and validated on the CPU with the shared {@link extractBytes}
 * / {@link readFramedLength} — identical `MalformedStegoError` semantics — and only
 * the bulk payload gather runs on the GPU. Every buffer the call creates is destroyed
 * when it ends, whether it succeeds or throws.
 */
async function decodeOnGpu(
  pipelines: LsbPipelines,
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

  const { root, decodePipeline } = pipelines;
  const device = root.device;
  const carrierWords = packBytesToWords(carrierImage.data);
  const planWords = flattenPlan(plan);
  const { wordsPerBlock, pixelsPerBlock } = decodeBlockSizing(slotsPerPixel);
  const numWords = Math.ceil(count / BYTES_PER_WORD);
  const blockCount = Math.ceil(numWords / wordsPerBlock);

  // The one division decode needs, done here in JS where it is exact.
  const startBit = startByte * BITS_PER_BYTE;
  const startOrderIndex = Math.floor(startBit / slotsPerPixel);
  const startSlot = startBit % slotsPerPixel;

  return withCallBuffers(async (track) => {
    const carrierBuffer = track(
      root
        .createBuffer(gpuData.arrayOf(gpuData.u32, carrierWords.length), carrierWords)
        .$usage('storage'),
    );
    const planBuffer = track(
      root
        .createBuffer(gpuData.arrayOf(gpuData.u32, planWords.length), planWords)
        .$usage('storage'),
    );
    const outputBuffer = track(
      root.createBuffer(gpuData.arrayOf(gpuData.u32, numWords)).$usage('storage'),
    );
    const paramsBuffer = track(
      root
        .createBuffer(DecodeParams, {
          slotsPerPixel,
          pixelStrideBytes: pixelStrideBytes(carrierImage, plan),
          pixelsPerBlock,
          blockCount,
          wordsPerBlock,
          numWords,
          startOrderIndex,
          startSlot,
        })
        .$usage('uniform'),
    );

    const bindGroup = root.createBindGroup(decodeLayout, {
      carrier: carrierBuffer,
      plan: planBuffer,
      output: outputBuffer,
      params: paramsBuffer,
    });

    return withErrorScope(device, Operation.DECODE, () => {
      decodePipeline.with(bindGroup).dispatchWorkgroups(workgroupCountFor(device, blockCount));
      return readBytes(device, root.unwrap(outputBuffer), count);
    });
  });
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
  /**
   * The root and pipelines for the device, built once. Null when there's no device, and
   * from the moment the device is lost.
   */
  private pipelines: LsbPipelines | null;
  private readonly minGpuBytes: number;

  constructor(options: GpuLsbOptions, device: GPUDevice | null) {
    // LsbCodec validates channelMasks/framing and is the CPU fallback. Capacity
    // comes from it directly; header parsing is shared through the free function
    // readPayloadExtent, which both backends call. The plan is rebuilt here (from
    // the same defaults) to drive the kernels.
    this.cpu = new LsbCodec(options);
    this.plan = buildPlan(
      options.channelMasks ?? DEFAULT_CHANNEL_MASKS,
      options.pixelStride ?? DEFAULT_PIXEL_STRIDE,
    );
    this.framing = options.framing ?? Framing.FULL;
    const minGpuBytes = options.minGpuBytes ?? DEFAULT_MIN_GPU_BYTES;
    if (!Number.isFinite(minGpuBytes) || minGpuBytes < 0) {
      throw new RangeError(`minGpuBytes must be a non-negative finite number, got ${minGpuBytes}`);
    }
    this.minGpuBytes = minGpuBytes;
    // Last, so the GPU objects are only built once every option is known to be valid.
    this.pipelines = device === null ? null : buildLsbPipelines(device);
    if (device !== null) {
      // A lost device never comes back, so from then on every call runs on the CPU. The
      // device keeps this handler until it's lost, so the handler only holds the codec
      // weakly: a codec nobody uses any more can still be freed.
      const codec = new WeakRef(this);
      void device.lost.then(() => {
        const lostCodec = codec.deref();
        if (lostCodec !== undefined) {
          lostCodec.pipelines = null;
        }
      });
    }
  }

  /** Whether this codec can use the GPU: it has a device, and the device isn't lost. */
  get hasGpu(): boolean {
    return this.pipelines !== null;
  }

  /** Usable payload capacity of `carrierImage`, in bytes, net of the framing header. */
  capacity(carrierImage: PixelBuffer): number {
    return this.cpu.capacity(carrierImage);
  }

  /** Which backend {@link encode}/{@link decode} will use for `carrierImage`. */
  backendFor(carrierImage: PixelBuffer): CodecBackend {
    return this.pipelinesFor(carrierImage) === null ? CodecBackend.CPU : CodecBackend.GPU;
  }

  async encode(carrierImage: PixelBuffer, payload: Payload): Promise<PixelBuffer> {
    const pipelines = this.pipelinesFor(carrierImage);
    if (pipelines === null) {
      return this.cpu.encode(carrierImage, payload);
    }
    // Reuse framing and the exact capacity guard from the CPU codec; only the
    // embed loop differs.
    assertValidPixelBuffer(carrierImage);
    const stream = addFraming(payload, this.framing);
    if (stream.length > storableBytes(carrierImage, this.plan)) {
      throw new CapacityExceededError(payload.length, this.cpu.capacity(carrierImage));
    }
    return encodeOnGpu(pipelines, carrierImage, stream, this.plan);
  }

  async decode(carrierImage: PixelBuffer): Promise<Payload> {
    const pipelines = this.pipelinesFor(carrierImage);
    if (pipelines === null) {
      return this.cpu.decode(carrierImage);
    }
    assertValidPixelBuffer(carrierImage);
    return decodeOnGpu(pipelines, carrierImage, this.plan, this.framing);
  }

  /**
   * The pipelines to run `carrierImage` through, or null to run it on the CPU. They're
   * used when a device is present and `carrierImage` sits within the GPU's usable size
   * window: at or above the {@link minGpuBytes} threshold (below which the round-trip
   * overhead is not worth it) and at or below {@link maxGpuCarrierBytes} (above which
   * the GPU path would overflow a `u32` bound or exceed the device's storage-buffer
   * limit).
   */
  private pipelinesFor(carrierImage: PixelBuffer): LsbPipelines | null {
    if (this.pipelines === null) {
      return null;
    }
    const carrierByteCount = carrierImage.data.length;
    const fits =
      carrierByteCount >= this.minGpuBytes &&
      carrierByteCount <= maxGpuCarrierBytes(this.pipelines.root.device);
    return fits ? this.pipelines : null;
  }
}

/** The compute kernels, exposed so tests can resolve them to WGSL without a device. */
export const kernels = { encode: encodeKernel, decode: decodeKernel };
