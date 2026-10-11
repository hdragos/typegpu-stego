import { describe, it, expect } from 'vitest';
import { StegoError } from './codec';
import {
  CodecBackend,
  GpuBackendError,
  Operation,
  packBytesToWords,
  copyMappedBytes,
  withCallBuffers,
  withErrorScope,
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

describe('withCallBuffers', () => {
  // Stand-ins for TypeGPU buffers: all the helper needs is destroy().
  const makeBuffer = () => {
    const buffer = {
      destroyed: false,
      destroy: () => {
        buffer.destroyed = true;
      },
    };
    return buffer;
  };

  it('destroys tracked buffers once the work has finished, and returns its result', async () => {
    const buffers = [makeBuffer(), makeBuffer()];
    const result = await withCallBuffers(async (track) => {
      for (const buffer of buffers) {
        track(buffer);
      }
      // Stands in for waiting on the GPU, which still needs the buffers afterwards.
      await Promise.resolve();
      expect(buffers.map((buffer) => buffer.destroyed)).toEqual([false, false]);
      return 'done';
    });
    expect(result).toBe('done');
    expect(buffers.map((buffer) => buffer.destroyed)).toEqual([true, true]);
  });

  it('destroys every tracked buffer when the work throws', async () => {
    const created = makeBuffer();
    const call = withCallBuffers(async (track) => {
      track(created);
      throw new Error('dispatch failed');
    });
    await expect(call).rejects.toThrow('dispatch failed');
    expect(created.destroyed).toBe(true);
  });

  it("destroys only its own call's buffers when calls overlap", async () => {
    const first = makeBuffer();
    const second = makeBuffer();
    let finishSecond: () => void = () => undefined;
    const secondCall = withCallBuffers(async (track) => {
      track(second);
      await new Promise<void>((resolve) => {
        finishSecond = () => resolve();
      });
    });
    await withCallBuffers(async (track) => {
      track(first);
    });
    expect([first.destroyed, second.destroyed]).toEqual([true, false]);
    finishSecond();
    await secondCall;
    expect(second.destroyed).toBe(true);
  });
});

describe('withErrorScope', () => {
  // A stand-in for the two GPUDevice methods the helper uses, recording each call.
  // The work in each test records itself too, so `calls` shows what ran inside the scope.
  const deviceReporting = (error: { message: string } | null) => {
    const calls: string[] = [];
    const device = {
      pushErrorScope: (filter: string) => calls.push(`push ${filter}`),
      popErrorScope: async () => {
        calls.push('pop');
        return error;
      },
    } as unknown as GPUDevice;
    return { device, calls };
  };

  it('runs the work inside a validation scope, closes it, and returns the result', async () => {
    const { device, calls } = deviceReporting(null);
    const result = await withErrorScope(device, Operation.ENCODE, async () => {
      calls.push('work');
      return 42;
    });
    expect(result).toBe(42);
    expect(calls).toEqual(['push validation', 'work', 'pop']);
  });

  it('turns an error the device reports into a GpuBackendError', async () => {
    const { device } = deviceReporting({ message: 'invalid buffer' });
    const call = withErrorScope(device, Operation.DECODE, async () => 0);
    await expect(call).rejects.toBeInstanceOf(GpuBackendError);
    await expect(call).rejects.toThrow('GPU validation error during decode: invalid buffer');
  });

  it('closes the scope and reports a failed work as a GpuBackendError', async () => {
    const { device, calls } = deviceReporting(null);
    const failure = new Error('map failed');
    const call = withErrorScope(device, Operation.ENCODE, async () => {
      calls.push('work');
      throw failure;
    });
    await expect(call).rejects.toBeInstanceOf(GpuBackendError);
    await expect(call).rejects.toThrow('GPU encode failed: Error: map failed');
    await expect(call).rejects.toHaveProperty('cause', failure);
    expect(calls).toEqual(['push validation', 'work', 'pop']);
  });

  it('closes the scope and reports work that throws before returning', async () => {
    const { device, calls } = deviceReporting(null);
    const call = withErrorScope(device, Operation.ENCODE, () => {
      calls.push('work');
      throw new Error('dispatch failed');
    });
    await expect(call).rejects.toThrow('GPU encode failed: Error: dispatch failed');
    expect(calls).toEqual(['push validation', 'work', 'pop']);
  });

  it("reports the device's error when the work fails too, keeping the failure as the cause", async () => {
    const { device } = deviceReporting({ message: 'invalid buffer' });
    const failure = new Error('map failed');
    const call = withErrorScope(device, Operation.DECODE, async () => {
      throw failure;
    });
    await expect(call).rejects.toThrow('GPU validation error during decode: invalid buffer');
    await expect(call).rejects.toHaveProperty('cause', failure);
  });

  // A stand-in device that keeps a real stack of error scopes, as WebGPU does. A command
  // that fails reports to the newest open scope or, with none open, to `uncaptured`,
  // like WebGPU's uncapturederror event.
  const deviceWithScopeStack = () => {
    const scopes: string[][] = [];
    const uncaptured: string[] = [];
    const device = {
      pushErrorScope: () => scopes.push([]),
      popErrorScope: async () => {
        const errors = scopes.pop();
        if (errors === undefined) {
          throw new Error('no error scope to pop');
        }
        const [first] = errors;
        return first === undefined ? null : { message: first };
      },
    } as unknown as GPUDevice;
    const failCommand = (message: string) => {
      const newest = scopes.at(-1);
      if (newest === undefined) {
        uncaptured.push(message);
      } else {
        newest.push(message);
      }
    };
    return { device, failCommand, uncaptured };
  };

  it("keeps overlapping calls' errors apart", async () => {
    const { device, failCommand } = deviceWithScopeStack();
    let finishFirst: () => void = () => undefined;
    let finishSecond: () => void = () => undefined;
    // The first call succeeds. The second starts while the first is waiting, issues a
    // command the device rejects, and finishes last.
    const first = withErrorScope(
      device,
      Operation.ENCODE,
      () =>
        new Promise<string>((resolve) => {
          finishFirst = () => resolve('first');
        }),
    );
    const second = withErrorScope(device, Operation.DECODE, () => {
      failCommand('invalid buffer');
      return new Promise<string>((resolve) => {
        finishSecond = () => resolve('second');
      });
    });
    finishFirst();
    await expect(first).resolves.toBe('first');
    finishSecond();
    await expect(second).rejects.toThrow('GPU validation error during decode: invalid buffer');
  });

  it("doesn't catch errors from other GPU work issued while it waits", async () => {
    const { device, failCommand, uncaptured } = deviceWithScopeStack();
    let finish: () => void = () => undefined;
    const call = withErrorScope(
      device,
      Operation.ENCODE,
      () =>
        new Promise<number>((resolve) => {
          finish = () => resolve(42);
        }),
    );
    failCommand("the app's own error");
    finish();
    await expect(call).resolves.toBe(42);
    expect(uncaptured).toEqual(["the app's own error"]);
  });
});
