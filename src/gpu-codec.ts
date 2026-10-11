/**
 * Building blocks every GPU codec shares, whatever its algorithm.
 *
 * A GPU codec has two halves. The algorithm-specific half lives next to its
 * algorithm (`lsb-gpu.ts` for LSB): the kernels, their parameters, and how the work
 * splits into blocks. This module is the other half. Nothing in it knows about LSB,
 * so the next GPU codec (PVD, for example) can use it as is:
 *
 * - which backend ran a call ({@link CodecBackend}), and the error a failed GPU run
 *   raises ({@link GpuBackendError});
 * - moving bytes to the GPU ({@link packBytesToWords}) and back ({@link readBytes});
 * - running one call's GPU work: freeing its buffers when it ends
 *   ({@link withCallBuffers}) and checking it for errors ({@link withErrorScope});
 * - sizing a dispatch for a grid-stride kernel ({@link workgroupCountFor}).
 *
 * Finding a device to run on is a separate job, done in `gpu.ts`.
 */
import { StegoError } from './codec';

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
 * Thrown when the GPU backend fails to run an encode or decode — the device rejects
 * the shader, a buffer, or the compute pass, or the device is lost during the call.
 * Part of the {@link StegoError} hierarchy so callers can catch it distinctly rather
 * than as a bare `Error`; the message carries the underlying GPU error, and `cause`
 * the original exception when there is one. A GPU failure surfaces here rather than
 * silently falling back to the CPU — automatic fallback happens only when there's no
 * device, at the size threshold, and for calls made after the device is lost, never
 * partway through a call.
 */
export class GpuBackendError extends StegoError {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'GpuBackendError';
  }
}

// ---------------------------------------------------------------------------
// Moving bytes to and from the GPU
// ---------------------------------------------------------------------------

/** Bytes packed into one GPU word (`u32`). */
export const BYTES_PER_WORD = 4;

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
 *
 * It isn't `async` on purpose. It issues every GPU command, the copy and the request
 * to map the staging buffer, before it returns, and only the promise it returns
 * waits. That lets {@link withErrorScope} close its scope before anything waits.
 */
export function readBytes(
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
    return copyOutOnceMapped(staging, staging.mapAsync(GPUMapMode.READ), byteLength);
  } catch (failure) {
    // Only a command that throws straight away lands here. Nothing will wait on the
    // staging buffer then, so it's freed now.
    staging.destroy();
    throw failure;
  }
}

/** Wait until `staging` is mapped, copy its first `byteLength` bytes out, then destroy it. */
async function copyOutOnceMapped(
  staging: GPUBuffer,
  mapped: Promise<void>,
  byteLength: number,
): Promise<Uint8Array> {
  try {
    await mapped;
    return copyMappedBytes(staging.getMappedRange(), byteLength);
  } finally {
    staging.destroy();
  }
}

// ---------------------------------------------------------------------------
// Running one call's GPU work
// ---------------------------------------------------------------------------

/** Anything that holds GPU memory until it's destroyed, such as a TypeGPU buffer. */
export interface Destroyable {
  destroy(): void;
}

/**
 * Run one call's GPU work, and destroy every buffer it registers with `track` when
 * the work ends, whether it succeeds or throws. Without this, a call's buffers stay
 * allocated until the garbage collector reclaims their JavaScript objects, so a page
 * that encodes a few large photos in a row could hold hundreds of MB of GPU memory.
 */
export async function withCallBuffers<T>(
  work: (track: <B extends Destroyable>(buffer: B) => B) => Promise<T>,
): Promise<T> {
  const buffers: Destroyable[] = [];
  const track = <B extends Destroyable>(buffer: B): B => {
    buffers.push(buffer);
    return buffer;
  };
  try {
    return await work(track);
  } finally {
    for (const buffer of buffers) {
      buffer.destroy();
    }
  }
}

/** What a GPU call does: hide a payload in a carrier, or read it back out. */
export const Operation = {
  ENCODE: 'encode',
  DECODE: 'decode',
} as const;

/** One of the {@link Operation} values. */
export type Operation = (typeof Operation)[keyof typeof Operation];

/**
 * The errors a GPU call checks for: validation errors, which mean the device rejected
 * the shader, a buffer or the compute pass. Typed as `GPUErrorFilter`, so only valid
 * values compile.
 */
const ERROR_FILTER: GPUErrorFilter = 'validation';

/**
 * How a promise settled, as `Promise.allSettled` reports it. Checked against
 * `PromiseSettledResult`, so only the real values compile.
 */
const SettledStatus = {
  FULFILLED: 'fulfilled',
  REJECTED: 'rejected',
} as const satisfies Record<string, PromiseSettledResult<unknown>['status']>;

/**
 * Run one call's GPU work inside an error scope, and throw a {@link GpuBackendError}
 * naming `operation` if the device reports an error or the work fails.
 *
 * Most GPU errors don't throw where they happen: the device reports them later, to the
 * newest open error scope. A device has one stack of scopes, shared by everything that
 * uses it, and closing a scope removes the newest one. So this scope opens and closes
 * in one synchronous step. `startWork` must issue every GPU command before it returns,
 * and return a promise for the result, as {@link readBytes} does. The scope closes
 * straight after, and only then does anything wait. Nothing else can run in between,
 * so calls that overlap can't close each other's scopes, and errors from other GPU
 * work on the device never land in this one.
 */
export async function withErrorScope<T>(
  device: GPUDevice,
  operation: Operation,
  startWork: () => Promise<T>,
): Promise<T> {
  device.pushErrorScope(ERROR_FILTER);
  let work: Promise<T>;
  try {
    work = startWork();
  } catch (failure) {
    work = Promise.reject(failure);
  }
  const scope = device.popErrorScope();
  // Wait for both, so that neither can fail with nothing listening.
  const [workOutcome, scopeOutcome] = await Promise.allSettled([work, scope]);
  const withCause =
    workOutcome.status === SettledStatus.REJECTED ? { cause: workOutcome.reason } : undefined;
  // An error the device reported is the root cause, even when the work failed too.
  if (scopeOutcome.status === SettledStatus.FULFILLED && scopeOutcome.value) {
    throw new GpuBackendError(
      `GPU validation error during ${operation}: ${scopeOutcome.value.message}`,
      withCause,
    );
  }
  if (workOutcome.status === SettledStatus.REJECTED) {
    throw new GpuBackendError(`GPU ${operation} failed: ${workOutcome.reason}`, withCause);
  }
  if (scopeOutcome.status === SettledStatus.REJECTED) {
    throw scopeOutcome.reason;
  }
  return workOutcome.value;
}

// ---------------------------------------------------------------------------
// Dispatch sizing
// ---------------------------------------------------------------------------

/**
 * Invocations per workgroup. Kernels declare it as their workgroup size and
 * {@link workgroupCountFor} divides the work by it, so both read this one value.
 */
export const WORKGROUP_SIZE = 64;

/**
 * How many workgroups to dispatch for `blockCount` blocks of work.
 *
 * WebGPU caps each dispatch dimension at `maxComputeWorkgroupsPerDimension`,
 * whose spec-mandated default is 65,535. One workgroup per
 * {@link WORKGROUP_SIZE} blocks would therefore break above ~4.2 million blocks
 * — for LSB on an RGBA carrier that is one block per pixel, so encoding anything
 * larger than 2048x2048 would be rejected outright, which is precisely the size
 * range the GPU path exists to serve.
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
