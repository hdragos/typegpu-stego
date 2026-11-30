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
import { assertValidPixelBuffer, type PixelBuffer } from './pixel-buffer';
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
  splitSlotStride,
  storableBytes,
  readPayloadExtent,
  BITS_PER_BYTE,
  DEFAULT_CHANNEL_MASKS,
  DEFAULT_SLOT_STRIDE,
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

/**
 * The slot stride the GPU path works with: `slotStride`, capped at `totalSlots`. Any
 * slot stride at or past `totalSlots` reaches only global slot 0, exactly as
 * `totalSlots` itself does, so the cap changes nothing about where bits go. It keeps
 * the uniforms derived from the slot stride (its whole pixels, and a block's pixel
 * span) within a `u32`.
 */
export function cappedSlotStride(slotStride: number, totalSlots: number): number {
  return Math.min(slotStride, totalSlots);
}

/** How one worker's block of work is laid out. */
export interface BlockSizing {
  /** Stream bits in the block. */
  readonly bitsPerBlock: number;
  /**
   * Whole `u32` words the worker exclusively owns: carrier words when embedding,
   * payload words when extracting.
   */
  readonly wordsPerBlock: number;
  /** Whole pixels the block's stream bits span. */
  readonly pixelsPerBlock: number;
}

/**
 * The fewest stream bits whose slots span a whole number of pixels, and that number
 * of pixels. Both block sizings are a multiple of it, which is what lets a block start
 * at slot 0 of a known pixel, found by multiplication.
 *
 * `bits` stream bits span `bits * slotStride` slots, a whole number of pixels once
 * `slotsPerPixel` divides it. The smallest such `bits` is
 * `slotsPerPixel / gcd(slotsPerPixel, slotStride)`:
 *
 * | slotsPerPixel | slotStride | bits | pixels |
 * | ------------- | ---------- | ---- | ------ |
 * | 3             | 1          | 3    | 1      |
 * | 3             | 2          | 3    | 2      |
 * | 3             | 3          | 1    | 1      |
 * | 3             | 7          | 3    | 7      |
 * | 4             | 6          | 2    | 3      |
 */
function wholePixelSpan(
  slotsPerPixel: number,
  slotStride: number,
): { readonly bits: number; readonly pixels: number } {
  const sharedFactor = gcd(slotsPerPixel, slotStride);
  return { bits: slotsPerPixel / sharedFactor, pixels: slotStride / sharedFactor };
}

/**
 * Size the embed block: how many stream bits one worker embeds. A block spans a
 * whole number of pixels, so its first bit lands in slot 0 of pixel
 * `blockIndex * pixelsPerBlock`, a multiplication.
 *
 * Workers must never write the same word, and neighbouring pixels share words. So
 * the block's pixels must also cover whole `u32` words: the block is the fewest
 * {@link wholePixelSpan}s whose bytes are a multiple of 4. The rulers here are
 * measured in **bytes**:
 *
 * - default masks, `slotStride` 1, RGBA: 3 bits span 1 pixel = 4 bytes -> 1 word.
 * - default masks, `slotStride` 1, RGB: 3 bits span 1 pixel = 3 bytes, and
 *   lcm(3, 4) = 12 bytes -> 12 bits, 4 pixels, 3 words.
 * - default masks, `slotStride` 7, RGB: 3 bits span 7 pixels = 21 bytes, and
 *   lcm(21, 4) = 84 bytes -> 12 bits, 28 pixels, 21 words.
 */
export function blockSizing(
  carrierChannels: number,
  slotsPerPixel: number,
  slotStride: number,
): BlockSizing {
  const span = wholePixelSpan(slotsPerPixel, slotStride);
  const spanBytes = span.pixels * carrierChannels;
  const spansPerBlock = lcm(spanBytes, BYTES_PER_WORD) / spanBytes;
  const pixelsPerBlock = span.pixels * spansPerBlock;
  return {
    bitsPerBlock: span.bits * spansPerBlock,
    wordsPerBlock: (pixelsPerBlock * carrierChannels) / BYTES_PER_WORD,
    pixelsPerBlock,
  };
}

/**
 * Size the extract block so that it fills a whole number of output `u32` words, and
 * spans a whole number of pixels: every block then starts at the same slot, at a
 * pixel found by multiplication, so the kernel needs no division.
 *
 * Same LCM idea as {@link blockSizing}, but the rulers are measured in **bits**: an
 * output word holds 32, and {@link wholePixelSpan} gives the bits that span whole
 * pixels, so the block is `lcm(32, slotsPerPixel / gcd(slotsPerPixel, slotStride))`
 * bits. That varies with the masks and the slot stride:
 *
 * - masks `[1, 1, 1]`, `slotStride` 1: lcm(32, 3) = 96 bits -> 3 words, 32 pixels.
 * - masks `[1, 2, 3]`, `slotStride` 1: lcm(32, 4) = 32 bits -> 1 word, 8 pixels.
 * - masks `[255] * 3`, `slotStride` 1: lcm(32, 24) = 96 bits -> 3 words, 4 pixels.
 * - masks `[1, 1, 1]`, `slotStride` 7: lcm(32, 3) = 96 bits -> 3 words, 224 pixels.
 */
export function decodeBlockSizing(slotsPerPixel: number, slotStride: number): BlockSizing {
  const span = wholePixelSpan(slotsPerPixel, slotStride);
  const bitsPerBlock = lcm(BITS_PER_WORD, span.bits);
  return {
    bitsPerBlock,
    wordsPerBlock: bitsPerBlock / BITS_PER_WORD,
    pixelsPerBlock: (bitsPerBlock / span.bits) * span.pixels,
  };
}

/**
 * The `pixelsPerBlock` to upload: capped at the image's pixel count, so it fits a
 * `u32` even when a large slot stride makes a block span more pixels than the image
 * has. The cap changes nothing a kernel computes. With two blocks or more, block 1
 * starts inside the image, so `pixelsPerBlock` is already below the pixel count; with
 * one block, the kernels only ever multiply it by block index 0.
 */
export function pixelsPerBlockUniform(pixelsPerBlock: number, pixelCount: number): number {
  return Math.min(pixelsPerBlock, pixelCount);
}

/** The slot stride values both GPU calls work out on the host; see {@link slotStrideUniforms}. */
export interface SlotStrideUniforms {
  /** Pixels in the image: the cap for `pixelsPerBlock` (see {@link pixelsPerBlockUniform}). */
  readonly pixelCount: number;
  /** The plan's slot stride, capped at the total slot count (see {@link cappedSlotStride}). */
  readonly slotStride: number;
  /** The cursor's step per bit: the capped slot stride's whole pixels. */
  readonly slotStrideWholePixels: number;
  /** The cursor's step per bit: the slots left over after those whole pixels. */
  readonly slotStrideLeftoverSlots: number;
}

/**
 * The slot stride as the GPU path uses it, for `carrierImage` and `plan`: capped at the
 * total slot count, and split into the cursor's step. Shared by {@link encodeOnGpu}
 * and {@link decodeOnGpu}, so the two can't drift apart.
 */
export function slotStrideUniforms(carrierImage: PixelBuffer, plan: EmbedPlan): SlotStrideUniforms {
  const slotsPerPixel = plan.slotChannel.length;
  const pixelCount = carrierImage.width * carrierImage.height;
  const slotStride = cappedSlotStride(plan.slotStride, pixelCount * slotsPerPixel);
  return { pixelCount, slotStride, ...splitSlotStride(slotStride, slotsPerPixel) };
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
  carrierChannels: gpuData.u32,
  pixelsPerBlock: gpuData.u32,
  /**
   * Total blocks of work in this dispatch. The grid-stride loop in each kernel
   * runs until it passes this, so it is the problem size rather than the worker
   * count — the two are deliberately decoupled (see {@link workgroupCountFor}).
   */
  blockCount: gpuData.u32,
  /**
   * The cursor's step per stream bit: the slot stride, split on the host into whole
   * pixels and leftover slots (see `splitSlotStride`), so the kernels never divide.
   */
  slotStrideWholePixels: gpuData.u32,
  slotStrideLeftoverSlots: gpuData.u32,
} as const;

/**
 * Uniforms for the embed kernel: the size of a block in stream bits, and the end
 * of the stream, which the last block can run past.
 */
const EncodeParams = gpuData.struct({
  ...sharedParams,
  /** Stream bits per block. */
  bitsPerBlock: gpuData.u32,
  /** Total bits in the framed stream; bits at or past this don't exist. */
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
  /** Pixel and slot the first harvested bit lives in, both computed on the host. */
  startPixel: gpuData.u32,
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
 * Embed kernel — one worker per block of stream bits (see {@link blockSizing}),
 * striding across the grid so that the number of workers never depends on the
 * carrier size.
 *
 * A block spans whole pixels, so its first bit lands in slot 0 of pixel
 * `blockIndex * pixelsPerBlock`, a multiplication. From there the worker walks its
 * bits with the same cursor as `embedBytes` in `lsb.ts`: each bit moves it
 * `slotStride` slots on, as whole pixels plus leftover slots, with a carry. The
 * cursor is worked out per block, never carried between them.
 *
 * The output buffer starts as an upload of the carrier, so the kernel only edits the
 * bits that change. The block's pixels cover whole words that no other block
 * touches (see {@link blockSizing}), so the worker is the sole writer of every word
 * it touches, and no other worker can interleave — the reason no atomics are needed.
 * It keeps the word it's editing in a local variable, and writes it back once the
 * cursor moves to the next word: the cursor only moves forward, so no word is read
 * twice. Alpha has no slot, so its bytes keep the values they were uploaded with.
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
    const blockFirstBitIndex = blockIndex * params.bitsPerBlock;
    // The cursor starts at slot 0 of the block's first pixel.
    let globalPixelIndex = blockIndex * params.pixelsPerBlock;
    let slot = gpuData.u32(0);
    // The block's first word: the block's bytes start on a word boundary.
    let globalWordIndex = (globalPixelIndex * params.carrierChannels) >> gpuData.u32(2);
    let word = encodeLayout.$.output[globalWordIndex]!;

    for (let localBitIndex = gpuData.u32(0); localBitIndex < params.bitsPerBlock; localBitIndex++) {
      const streamBitIndex = blockFirstBitIndex + localBitIndex;
      // The last block can run past the end of the stream.
      if (streamBitIndex >= params.totalBits) {
        continue;
      }
      const channel = encodeLayout.$.plan[gpuData.u32(2) * slot]!;
      const plane = encodeLayout.$.plan[gpuData.u32(2) * slot + gpuData.u32(1)]!;
      const globalByteIndex = globalPixelIndex * params.carrierChannels + channel;
      // Moving to another word: write the finished one back, and load the next.
      if (globalByteIndex >> gpuData.u32(2) !== globalWordIndex) {
        encodeLayout.$.output[globalWordIndex] = word;
        globalWordIndex = globalByteIndex >> gpuData.u32(2);
        word = encodeLayout.$.output[globalWordIndex]!;
      }

      const streamByteIndex = streamBitIndex >> gpuData.u32(3);
      const streamByte = byteOfWord(
        encodeLayout.$.stream[streamByteIndex >> gpuData.u32(2)]!,
        streamByteIndex & gpuData.u32(3),
      );
      const streamBit = bitOfByte(streamByte, streamBitIndex & gpuData.u32(7));
      const byte = setBitPlane(
        byteOfWord(word, globalByteIndex & gpuData.u32(3)),
        plane,
        streamBit,
      );
      word = withByte(word, globalByteIndex & gpuData.u32(3), byte);

      // Move the cursor `slotStride` slots on: the whole pixels, then the leftover
      // slots, carrying into the next pixel if the slot passes the end of this one.
      globalPixelIndex = globalPixelIndex + params.slotStrideWholePixels;
      slot = slot + params.slotStrideLeftoverSlots;
      if (slot >= params.slotsPerPixel) {
        slot = slot - params.slotsPerPixel;
        globalPixelIndex = globalPixelIndex + gpuData.u32(1);
      }
    }
    encodeLayout.$.output[globalWordIndex] = word;
  }
});

/**
 * Extract kernel — one worker per aligned output block (see
 * {@link decodeBlockSizing}), sole writer of that block's output words, striding
 * across the grid on the same principle as the embed kernel.
 *
 * The host supplies the pixel/slot of the first harvested bit, and a block spans
 * whole pixels, so for each block the worker starts at
 * `startPixel + blockIndex * pixelsPerBlock`, slot `startSlot` (multiplication, no
 * division), and walks the slot sequence forward `slotStride` slots per bit — the
 * same cursor as `extractBytes` in `lsb.ts`. The cursor is re-derived per block,
 * never carried between them.
 *
 * The last block can read past the payload, and with a large slot stride, past the
 * image, where the cursor's pixel index may even wrap around. Those bits are thrown
 * away: words past `numWords` aren't written, and the readback keeps only the
 * payload's bytes. A WebGPU read past the end of a buffer returns some value from
 * the buffer, or zero, rather than failing.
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
        for (
          let bitFromMsb = gpuData.u32(0);
          bitFromMsb < gpuData.u32(BITS_PER_BYTE);
          bitFromMsb++
        ) {
          const channel = decodeLayout.$.plan[gpuData.u32(2) * slot]!;
          const plane = decodeLayout.$.plan[gpuData.u32(2) * slot + gpuData.u32(1)]!;
          const carrierByteIndex = globalPixelIndex * params.carrierChannels + channel;
          const carrierByte = byteOfWord(
            decodeLayout.$.carrier[carrierByteIndex >> gpuData.u32(2)]!,
            carrierByteIndex & gpuData.u32(3),
          );
          const carrierBit = (carrierByte >> plane) & gpuData.u32(1);
          // Most significant bit first, mirroring how embedBytes wrote them.
          byte = byte | (carrierBit << (gpuData.u32(7) - bitFromMsb));
          // The same cursor step as the embed kernel.
          globalPixelIndex = globalPixelIndex + params.slotStrideWholePixels;
          slot = slot + params.slotStrideLeftoverSlots;
          if (slot >= params.slotsPerPixel) {
            slot = slot - params.slotsPerPixel;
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

/**
 * What's built once per device, instead of on every call or for every codec: a TypeGPU
 * root for the device, and the two compute pipelines. TypeGPU compiles a pipeline the
 * first time it runs and reuses the result after that. So the first GPU encode on a
 * device compiles the embed kernel, the first GPU decode compiles the extract kernel,
 * and later calls compile nothing, whichever codec makes them.
 */
interface LsbPipelines {
  readonly root: TgpuRoot;
  readonly encodePipeline: TgpuComputePipeline;
  readonly decodePipeline: TgpuComputePipeline;
}

/** Build a device's root and pipelines. Nothing runs on the GPU until the first call. */
function buildLsbPipelines(device: GPUDevice): LsbPipelines {
  const root = tgpu.initFromDevice({ device });
  return {
    root,
    encodePipeline: root.createComputePipeline({ compute: encodeKernel }),
    decodePipeline: root.createComputePipeline({ compute: decodeKernel }),
  };
}

/**
 * Each device's root and pipelines. The kernels take the masks, the slot stride and every
 * size as data, so one set serves every codec on a device, whatever its options. An app
 * that makes a new codec for new options, such as a slot stride that follows the payload,
 * doesn't compile the kernels again. A `WeakMap`, so a device's entry goes with the device.
 */
const pipelinesByDevice = new WeakMap<GPUDevice, LsbPipelines>();

/** The root and pipelines for `device`: built for the first codec on it, then shared. */
export function lsbPipelinesFor(device: GPUDevice): LsbPipelines {
  let pipelines = pipelinesByDevice.get(device);
  if (pipelines === undefined) {
    pipelines = buildLsbPipelines(device);
    pipelinesByDevice.set(device, pipelines);
  }
  return pipelines;
}

/**
 * Embed `stream` into `carrierImage` on the GPU. The output buffer starts as an upload
 * of the carrier, and the kernel edits it in place, visiting only the words the
 * stream's bits land in. Every buffer the call creates is destroyed when it ends,
 * whether it succeeds or throws.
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
  const { pixelCount, slotStride, slotStrideWholePixels, slotStrideLeftoverSlots } =
    slotStrideUniforms(carrierImage, plan);
  const { bitsPerBlock, pixelsPerBlock } = blockSizing(
    carrierImage.channels,
    slotsPerPixel,
    slotStride,
  );
  const totalBits = stream.length * BITS_PER_BYTE;
  // Only the blocks the stream reaches. The capacity check has already made sure
  // every stream bit lands inside the image.
  const blockCount = Math.ceil(totalBits / bitsPerBlock);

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
          carrierChannels: carrierImage.channels,
          pixelsPerBlock: pixelsPerBlockUniform(pixelsPerBlock, pixelCount),
          blockCount,
          slotStrideWholePixels,
          slotStrideLeftoverSlots,
          bitsPerBlock,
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
  const { pixelCount, slotStride, slotStrideWholePixels, slotStrideLeftoverSlots } =
    slotStrideUniforms(carrierImage, plan);
  const { wordsPerBlock, pixelsPerBlock } = decodeBlockSizing(slotsPerPixel, slotStride);
  const numWords = Math.ceil(count / BYTES_PER_WORD);
  const blockCount = Math.ceil(numWords / wordsPerBlock);

  // The one division decode needs, done here in JS where it is exact: stream bit
  // `startBit` lives in global slot `startBit * slotStride`, as in `extractBytes`.
  const startBit = startByte * BITS_PER_BYTE;
  const startGlobalSlotIndex = startBit * slotStride;
  const startPixel = Math.floor(startGlobalSlotIndex / slotsPerPixel);
  const startSlot = startGlobalSlotIndex % slotsPerPixel;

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
          carrierChannels: carrierImage.channels,
          wordsPerBlock,
          pixelsPerBlock: pixelsPerBlockUniform(pixelsPerBlock, pixelCount),
          numWords,
          blockCount,
          slotStrideWholePixels,
          slotStrideLeftoverSlots,
          startPixel,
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
   * The device's root and pipelines, shared with every codec on it (see
   * {@link lsbPipelinesFor}). Null when there's no device, and from the moment the device
   * is lost.
   */
  private pipelines: LsbPipelines | null;
  private readonly minGpuBytes: number;

  constructor(options: GpuLsbOptions, device: GPUDevice | null) {
    // LsbCodec validates channelMasks/framing/slotStride and is the CPU fallback.
    // Capacity comes from it directly; header parsing is shared through the free
    // function readPayloadExtent, which both backends call. The plan is rebuilt here
    // (from the same defaults) to drive the kernels.
    this.cpu = new LsbCodec(options);
    this.plan = buildPlan(
      options.channelMasks ?? DEFAULT_CHANNEL_MASKS,
      options.slotStride ?? DEFAULT_SLOT_STRIDE,
    );
    this.framing = options.framing ?? Framing.FULL;
    const minGpuBytes = options.minGpuBytes ?? DEFAULT_MIN_GPU_BYTES;
    if (!Number.isFinite(minGpuBytes) || minGpuBytes < 0) {
      throw new RangeError(`minGpuBytes must be a non-negative finite number, got ${minGpuBytes}`);
    }
    this.minGpuBytes = minGpuBytes;
    // Last, so the GPU objects are only looked up, or built, once every option is known
    // to be valid.
    this.pipelines = device === null ? null : lsbPipelinesFor(device);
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
