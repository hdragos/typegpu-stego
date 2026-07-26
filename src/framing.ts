import { MalformedStegoError } from './codec';

/**
 * The framing modes, referenced as named constants (`Framing.FULL`) rather than
 * bare strings throughout the code. The companion {@link Framing} type resolves
 * to the underlying string union, so the public API still accepts `'full'` /
 * `'length'` / `'raw'` directly from consumers.
 *
 * Framing describes how a payload is delimited within the byte stream embedded
 * into an image — independent of the embedding algorithm (LSB, PVD, …), so
 * codecs share it. Encoding and decoding MUST use the same framing (and the
 * same algorithm options): symmetric configuration, like a cipher mode, not
 * something the decoder discovers on its own.
 */
export const Framing = {
  /**
   * magic + version + length. Self-describing and detectable: decode throws
   * {@link MalformedStegoError} for an image that was never encoded, or that
   * uses a different format version. The default.
   */
  FULL: 'full',
  /**
   * length prefix only. Decode still returns exactly the payload, but with no
   * magic it cannot distinguish an un-encoded image beyond a range check on the
   * decoded length.
   */
  LENGTH: 'length',
  /**
   * ⚠️ no header at all. The payload is embedded verbatim; decode has no length
   * to stop at, so it returns the entire set of selected planes as bytes — the
   * payload followed by whatever noise was already in the unused samples. The
   * caller must know how to interpret/trim it, and absence cannot be detected.
   * Only use when the length is carried out-of-band or the consumer brings its
   * own framing.
   */
  RAW: 'raw',
} as const;

/** One of the {@link Framing} modes. */
export type Framing = (typeof Framing)[keyof typeof Framing];

/** Framing modes that carry a length header (everything except {@link Framing.RAW}). */
type LengthBearingFraming = Exclude<Framing, typeof Framing.RAW>;

// Header field sizes, in bytes.
const MAGIC_BYTES = 2; // the two-byte "ST" marker
const VERSION_BYTES = 1; // format version
const LENGTH_BYTES = 4; // payload length, big-endian uint32

// Field offsets within the FULL header, derived from the sizes above so the
// writer (addFraming) and reader (readFramedLength) can never drift apart.
const VERSION_OFFSET = MAGIC_BYTES; // 2
const LENGTH_OFFSET = MAGIC_BYTES + VERSION_BYTES; // 3

const MAGIC_0 = 0x53; // 'S'
const MAGIC_1 = 0x54; // 'T'
const FORMAT_VERSION = 1;

/** Number of header bytes each framing mode prepends to the payload. */
export const HEADER_SIZES: Readonly<Record<Framing, number>> = {
  [Framing.FULL]: MAGIC_BYTES + VERSION_BYTES + LENGTH_BYTES,
  [Framing.LENGTH]: LENGTH_BYTES,
  [Framing.RAW]: 0,
};

/** Prepend the framing header to `payload`, producing the byte stream to embed. */
export function addFraming(payload: Uint8Array, framing: Framing): Uint8Array {
  const headerBytes = HEADER_SIZES[framing];
  const stream = new Uint8Array(headerBytes + payload.length);
  if (framing === Framing.FULL) {
    stream[0] = MAGIC_0;
    stream[1] = MAGIC_1;
    stream[VERSION_OFFSET] = FORMAT_VERSION;
    writeUint32BE(stream, LENGTH_OFFSET, payload.length);
  } else if (framing === Framing.LENGTH) {
    writeUint32BE(stream, 0, payload.length);
  }
  stream.set(payload, headerBytes);
  return stream;
}

/**
 * Given the extracted header bytes, validate them (for {@link Framing.FULL}) and
 * return the declared payload length. Not applicable to {@link Framing.RAW},
 * which carries no length. Throws {@link MalformedStegoError} on a bad magic or
 * unsupported version.
 */
export function readFramedLength(header: Uint8Array, framing: LengthBearingFraming): number {
  if (framing === Framing.FULL) {
    if (header[0] !== MAGIC_0 || header[1] !== MAGIC_1) {
      throw new MalformedStegoError();
    }
    if (header[VERSION_OFFSET] !== FORMAT_VERSION) {
      throw new MalformedStegoError(`unsupported format version ${header[VERSION_OFFSET]}`);
    }
    return readUint32BE(header, LENGTH_OFFSET);
  }
  return readUint32BE(header, 0);
}

function writeUint32BE(buf: Uint8Array, offset: number, value: number): void {
  buf[offset] = (value >>> 24) & 0xff;
  buf[offset + 1] = (value >>> 16) & 0xff;
  buf[offset + 2] = (value >>> 8) & 0xff;
  buf[offset + 3] = value & 0xff;
}

function readUint32BE(buf: Uint8Array, offset: number): number {
  return (
    ((buf[offset]! << 24) |
      (buf[offset + 1]! << 16) |
      (buf[offset + 2]! << 8) |
      buf[offset + 3]!) >>>
    0
  );
}
