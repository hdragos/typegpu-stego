import { describe, expect, it } from 'vitest';
import { MalformedStegoError } from './codec';
import { addFraming, readFramedLength, HEADER_SIZES, Framing } from './framing';

describe('HEADER_SIZES', () => {
  it('pins the byte size of each framing header', () => {
    expect(HEADER_SIZES[Framing.FULL]).toBe(7); // magic(2) + version(1) + length(4)
    expect(HEADER_SIZES[Framing.LENGTH]).toBe(4); // length(4)
    expect(HEADER_SIZES[Framing.RAW]).toBe(0);
  });
});

describe('addFraming (wire format)', () => {
  it('FULL: magic + version + big-endian length + payload', () => {
    const out = addFraming(new Uint8Array([0xaa]), Framing.FULL);
    expect(Array.from(out)).toEqual([0x53, 0x54, 0x01, 0x00, 0x00, 0x00, 0x01, 0xaa]);
  });

  it('LENGTH: big-endian length + payload, no magic/version', () => {
    const out = addFraming(new Uint8Array([0xaa, 0xbb]), Framing.LENGTH);
    expect(Array.from(out)).toEqual([0x00, 0x00, 0x00, 0x02, 0xaa, 0xbb]);
  });

  it('RAW: payload verbatim, no header', () => {
    const out = addFraming(new Uint8Array([0xaa, 0xbb, 0xcc]), Framing.RAW);
    expect(Array.from(out)).toEqual([0xaa, 0xbb, 0xcc]);
  });

  it('FULL empty payload is just the 7-byte header with length 0', () => {
    const out = addFraming(new Uint8Array(0), Framing.FULL);
    expect(Array.from(out)).toEqual([0x53, 0x54, 0x01, 0x00, 0x00, 0x00, 0x00]);
  });

  it('writes the length big-endian across bytes (258 -> 00 00 01 02)', () => {
    const out = addFraming(new Uint8Array(258), Framing.FULL);
    // length field is bytes 3..6
    expect(Array.from(out.slice(3, 7))).toEqual([0x00, 0x00, 0x01, 0x02]);
  });
});

describe('readFramedLength', () => {
  it('FULL: reads the declared length after validating magic + version', () => {
    const header = new Uint8Array([0x53, 0x54, 0x01, 0x00, 0x00, 0x00, 0x05]);
    expect(readFramedLength(header, Framing.FULL)).toBe(5);
  });

  it('FULL: reads the length big-endian (00 00 01 02 -> 258)', () => {
    const header = new Uint8Array([0x53, 0x54, 0x01, 0x00, 0x00, 0x01, 0x02]);
    expect(readFramedLength(header, Framing.FULL)).toBe(258);
  });

  it('LENGTH: reads the length with no magic/version', () => {
    const header = new Uint8Array([0x00, 0x00, 0x00, 0x07]);
    expect(readFramedLength(header, Framing.LENGTH)).toBe(7);
  });

  it('FULL: rejects a bad magic', () => {
    const header = new Uint8Array([0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x05]);
    expect(() => readFramedLength(header, Framing.FULL)).toThrow(MalformedStegoError);
  });

  it('FULL: rejects an unsupported version', () => {
    const header = new Uint8Array([0x53, 0x54, 0x02, 0x00, 0x00, 0x00, 0x05]);
    expect(() => readFramedLength(header, Framing.FULL)).toThrow(MalformedStegoError);
  });

  it('round-trips with addFraming (FULL and LENGTH)', () => {
    for (const framing of [Framing.FULL, Framing.LENGTH] as const) {
      const payload = new Uint8Array([1, 2, 3, 4, 5]);
      const header = addFraming(payload, framing).slice(0, HEADER_SIZES[framing]);
      expect(readFramedLength(header, framing)).toBe(payload.length);
    }
  });
});
