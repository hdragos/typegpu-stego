import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  GpuMode,
  isWebGpuSupported,
  requestGpuDevice,
  resolveGpuDevice,
  type GpuPreference,
} from './gpu';

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('isWebGpuSupported', () => {
  it('is false when navigator is absent', () => {
    vi.stubGlobal('navigator', undefined);
    expect(isWebGpuSupported()).toBe(false);
  });

  it('is false when navigator has no gpu', () => {
    vi.stubGlobal('navigator', {});
    expect(isWebGpuSupported()).toBe(false);
  });

  it('is true when navigator.gpu is present', () => {
    vi.stubGlobal('navigator', { gpu: {} });
    expect(isWebGpuSupported()).toBe(true);
  });

  it('is false when reading navigator.gpu throws', () => {
    vi.stubGlobal('navigator', {
      get gpu() {
        throw new Error('boom');
      },
    });
    expect(isWebGpuSupported()).toBe(false);
  });
});

describe('requestGpuDevice', () => {
  it('returns null when WebGPU is unsupported', async () => {
    vi.stubGlobal('navigator', {});
    expect(await requestGpuDevice()).toBeNull();
  });

  it('returns null when no adapter is available', async () => {
    vi.stubGlobal('navigator', { gpu: { requestAdapter: async () => null } });
    expect(await requestGpuDevice()).toBeNull();
  });

  it('returns null when requesting the adapter throws', async () => {
    vi.stubGlobal('navigator', {
      gpu: {
        requestAdapter: async () => {
          throw new Error('no gpu');
        },
      },
    });
    expect(await requestGpuDevice()).toBeNull();
  });

  it('returns the device when an adapter yields one', async () => {
    const device = { label: 'fake-device' };
    vi.stubGlobal('navigator', {
      gpu: { requestAdapter: async () => ({ requestDevice: async () => device }) },
    });
    expect(await requestGpuDevice()).toBe(device);
  });

  it('returns null when requesting the device rejects', async () => {
    vi.stubGlobal('navigator', {
      gpu: {
        requestAdapter: async () => ({
          requestDevice: async () => {
            throw new Error('device lost');
          },
        }),
      },
    });
    expect(await requestGpuDevice()).toBeNull();
  });

  it('returns null when reading navigator.gpu throws', async () => {
    vi.stubGlobal('navigator', {
      get gpu() {
        throw new Error('boom');
      },
    });
    expect(await requestGpuDevice()).toBeNull();
  });

  it('requests a high-performance adapter', async () => {
    let received: unknown;
    vi.stubGlobal('navigator', {
      gpu: {
        requestAdapter: async (options: unknown) => {
          received = options;
          return { requestDevice: async () => ({ label: 'device' }) };
        },
      },
    });
    await requestGpuDevice();
    expect(received).toEqual({ powerPreference: 'high-performance' });
  });
});

describe('resolveGpuDevice', () => {
  it('GpuMode.CPU resolves to null without touching navigator', async () => {
    vi.stubGlobal('navigator', {
      gpu: { requestAdapter: async () => ({ requestDevice: async () => ({}) }) },
    });
    expect(await resolveGpuDevice(GpuMode.CPU)).toBeNull();
  });

  it('an injected device is returned as-is, even with no navigator', async () => {
    vi.stubGlobal('navigator', undefined);
    const injected = { label: 'injected' } as unknown as GPUDevice;
    expect(await resolveGpuDevice(injected)).toBe(injected);
  });

  it('GpuMode.AUTO requests a device', async () => {
    const device = { label: 'auto-device' };
    vi.stubGlobal('navigator', {
      gpu: { requestAdapter: async () => ({ requestDevice: async () => device }) },
    });
    expect(await resolveGpuDevice(GpuMode.AUTO)).toBe(device);
  });

  it('defaults to GpuMode.AUTO and falls back to null when unsupported', async () => {
    vi.stubGlobal('navigator', {});
    expect(await resolveGpuDevice()).toBeNull();
  });

  it('accepts the equivalent string literal (string-friendly public API)', async () => {
    expect(await resolveGpuDevice('cpu')).toBeNull();
  });

  it('accepts the auto string literal too', async () => {
    vi.stubGlobal('navigator', {});
    expect(await resolveGpuDevice('auto')).toBeNull();
  });

  it('throws RangeError on an unknown preference string', async () => {
    await expect(resolveGpuDevice('AUTO' as unknown as GpuPreference)).rejects.toBeInstanceOf(
      RangeError,
    );
    await expect(resolveGpuDevice('gpu' as unknown as GpuPreference)).rejects.toBeInstanceOf(
      RangeError,
    );
  });

  it('returns an injected device without detecting, even with a live navigator', async () => {
    let requested = false;
    vi.stubGlobal('navigator', {
      gpu: {
        requestAdapter: async () => {
          requested = true;
          return { requestDevice: async () => ({ label: 'detected' }) };
        },
      },
    });
    const injected = { label: 'injected' } as unknown as GPUDevice;
    expect(await resolveGpuDevice(injected)).toBe(injected);
    expect(requested).toBe(false);
  });
});
