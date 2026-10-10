import type { PixelBuffer } from './pixel-buffer';

/**
 * A secret payload is a sequence of raw bytes. Callers hiding text encode it
 * first (e.g. `new TextEncoder().encode(text)`), which keeps this layer
 * agnostic to what the bytes actually mean.
 */
export type Payload = Uint8Array;

/**
 * Embeds a payload into a carrier image.
 *
 * Algorithm parameters — and, for GPU-capable codecs, the chosen backend — are
 * fixed at construction, so these methods stay uniform across every algorithm
 * and backend. They are asynchronous on purpose: a WebGPU backend is inherently
 * promise-based, so making the contract async lets a single `Encoder` type
 * stand in for both GPU and CPU implementations (a CPU backend simply resolves
 * immediately).
 */
export interface Encoder {
  /** Stable algorithm identifier, e.g. `"lsb"` or `"pvd"`. */
  readonly name: string;

  /**
   * Largest payload, in bytes, that `carrierImage` can carry with this codec —
   * already net of any internal framing/header overhead. Check a payload
   * against it before calling {@link Encoder.encode}.
   */
  capacity(carrierImage: PixelBuffer): number;

  /**
   * Resolve to a new carrier with `payload` embedded; the input `carrierImage` is
   * never mutated. Rejects with {@link CapacityExceededError} if the payload
   * does not fit.
   */
  encode(carrierImage: PixelBuffer, payload: Payload): Promise<PixelBuffer>;
}

/** Extracts a payload previously embedded by the matching {@link Encoder}. */
export interface Decoder {
  /** Stable algorithm identifier, e.g. `"lsb"` or `"pvd"`. */
  readonly name: string;

  /**
   * Recover the embedded payload from a stego `carrierImage`. Its length comes from
   * the algorithm's own framing, so no size hint is required. Rejects with
   * {@link MalformedStegoError} when no valid payload is present — the image
   * was never encoded, or was corrupted / recompressed.
   */
  decode(carrierImage: PixelBuffer): Promise<Payload>;
}

/**
 * Both halves of one steganography algorithm. Concrete algorithms (LSB, PVD, …)
 * implement this; whether they run on CPU or GPU is an implementation detail
 * chosen at construction and deliberately absent from the contract.
 */
export interface StegoCodec extends Encoder, Decoder {}

/**
 * Base type for errors a codec raises while handling stego data — from
 * `encode`/`decode` (see {@link CapacityExceededError}, {@link MalformedStegoError}).
 *
 * It is deliberately NOT a catch-all for every throw: argument/option validation
 * uses native `RangeError`, and an invalid pixel buffer throws `PixelBufferError`
 * — neither derives from `StegoError` (unifying them would make the lower-level
 * pixel-buffer module depend on this one). Catch those separately if needed.
 */
export class StegoError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'StegoError';
  }
}

/**
 * Thrown by {@link Encoder.encode} when the payload is larger than the carrier
 * can hold.
 */
export class CapacityExceededError extends StegoError {
  constructor(
    readonly requiredBytes: number,
    readonly availableBytes: number,
  ) {
    super(`payload of ${requiredBytes} bytes exceeds carrier capacity of ${availableBytes} bytes`);
    this.name = 'CapacityExceededError';
  }
}

/** Thrown by {@link Decoder.decode} when the image holds no valid payload. */
export class MalformedStegoError extends StegoError {
  constructor(message = 'no valid embedded payload found') {
    super(message);
    this.name = 'MalformedStegoError';
  }
}
