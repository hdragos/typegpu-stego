import { describe, it, expect } from 'vitest';
import { StegoError } from './codec';
import {
  CodecBackend,
  GpuBackendError,
  packBytesToWords,
  copyMappedBytes,
  workgroupCountFor,
} from './gpu-codec';

describe('CodecBackend', () => {
  it('pins the backend names', () => {
    // Consumers compare against these strings and benchmark result files are keyed
    // by them, so changing one is a breaking change.
    expect(CodecBackend).toEqual({ CPU: 'cpu', GPU: 'gpu' });
  });
});

describe('GpuBackendError', () => {
  it('is part of the StegoError hierarchy', () => {
    const error = new GpuBackendError('boom');
    expect(error).toBeInstanceOf(StegoError);
    expect(error).toBeInstanceOf(Error);
    expect(error.name).toBe('GpuBackendError');
  });
});

describe('packBytesToWords', () => {
  it('pads up to a whole number of words', () => {
    expect(packBytesToWords(new Uint8Array(0)).length).toBe(0);
    expect(packBytesToWords(new Uint8Array(1)).length).toBe(1);
    expect(packBytesToWords(new Uint8Array(4)).length).toBe(1);
    expect(packBytesToWords(new Uint8Array(5)).length).toBe(2);
  });

  it('packs little-endian and zero-pads the tail', () => {
    const words = packBytesToWords(new Uint8Array([1, 2, 3, 4, 5]));
    expect(words[0]).toBe(0x04030201);
    expect(words[1]).toBe(0x00000005);
  });
});

describe('copyMappedBytes (GPU readback)', () => {
  // What a staging buffer maps: whole little-endian words.
  const mappedWords = (words: number[]) => Uint32Array.from(words).buffer;

  it('returns exactly byteLength bytes, dropping the rest of the last word', () => {
    // 5 payload bytes span 2 words; the last word's 3 extra bytes hold real values,
    // to prove they are dropped rather than just zeroed.
    // Little-endian: [1,2,3,4] -> 0x04030201, [5,6,7,8] -> 0x08070605.
    const bytes = copyMappedBytes(mappedWords([0x04030201, 0x08070605]), 5);
    expect(Array.from(bytes)).toEqual([1, 2, 3, 4, 5]);
    expect(bytes.length).toBe(5);
    expect(bytes.buffer.byteLength).toBe(5); // exact, not the padded 8
    expect(bytes.byteOffset).toBe(0);
  });

  it('is exactly sized for every remainder mod 4', () => {
    for (let byteLength = 1; byteLength <= 12; byteLength++) {
      const words = Array.from({ length: Math.ceil(byteLength / 4) }, (_, i) => i + 1);
      const bytes = copyMappedBytes(mappedWords(words), byteLength);
      expect(bytes.length).toBe(byteLength);
      expect(bytes.buffer.byteLength).toBe(byteLength);
    }
  });

  it('owns its bytes, so they survive the mapped range going away', () => {
    const mapped = mappedWords([0x04030201]);
    const bytes = copyMappedBytes(mapped, 4);
    new Uint8Array(mapped).fill(0); // what unmapping does to the source, in effect
    expect(Array.from(bytes)).toEqual([1, 2, 3, 4]);
  });
});

describe('dispatch sizing', () => {
  // WebGPU caps each dispatch dimension; the spec default is 65,535. The kernels
  // grid-stride, so the workgroup count is clamped rather than scaled with the
  // problem — without this, encoding an RGBA carrier larger than 2048x2048 is
  // rejected outright, which is the size range the GPU path exists for.
  const deviceWithLimit = (maxComputeWorkgroupsPerDimension: number) =>
    ({ limits: { maxComputeWorkgroupsPerDimension } }) as unknown as GPUDevice;
  const defaultDevice = deviceWithLimit(65535);

  it('uses one workgroup per WORKGROUP_SIZE blocks when under the limit', () => {
    expect(workgroupCountFor(defaultDevice, 1)).toBe(1);
    expect(workgroupCountFor(defaultDevice, 64)).toBe(1);
    expect(workgroupCountFor(defaultDevice, 65)).toBe(2);
    expect(workgroupCountFor(defaultDevice, 4096)).toBe(64);
  });

  it('clamps at, below and above the device limit', () => {
    const atLimit = 65535 * 64;
    expect(workgroupCountFor(defaultDevice, atLimit - 64)).toBe(65534);
    expect(workgroupCountFor(defaultDevice, atLimit)).toBe(65535);
    expect(workgroupCountFor(defaultDevice, atLimit + 1)).toBe(65535);
    expect(workgroupCountFor(defaultDevice, atLimit * 1000)).toBe(65535);
  });

  it('never dispatches zero workgroups', () => {
    expect(workgroupCountFor(defaultDevice, 0)).toBe(1);
  });

  it('honours an adapter that grants more than the default', () => {
    expect(workgroupCountFor(deviceWithLimit(2147483647), 65535 * 64 + 1)).toBe(65536);
  });

  it('regression: carriers that overflowed the ungrided dispatch now clamp', () => {
    // RGBA is one block per pixel, so blockCount is the pixel count.
    const rgbaBlocks = (side: number) => side * side;
    expect(workgroupCountFor(defaultDevice, rgbaBlocks(512))).toBe(4096); // was fine
    expect(workgroupCountFor(defaultDevice, rgbaBlocks(2048))).toBe(65535); // was 65,536 -> rejected
    expect(workgroupCountFor(defaultDevice, 3840 * 2160)).toBe(65535); // 4K: was 129,600 -> rejected
  });
});
