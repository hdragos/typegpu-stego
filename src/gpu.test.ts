import { afterEach, describe, expect, it, vi } from 'vitest';
import { GpuMode, isWebGpuSupported, requestGpuDevice, resolveGpuDevice } from './gpu';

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
});
