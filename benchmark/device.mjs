// Dev-only helper: acquire a real GPUDevice in Node via Dawn (the `webgpu`
// package). Used by the headless verification and the benchmark. It is never
// imported by the library itself — the shipped package takes an injected device
// through the `gpu` option, so it carries no GPU-native runtime dependency.

import { create, globals } from 'webgpu';

// The browser exposes WebGPU's global constants (GPUBufferUsage, GPUMapMode, ...)
// ambiently; Node does not. TypeGPU and the WebGPU API reference them by bare name,
// so install them onto globalThis once — this is what makes Node look like a
// WebGPU environment. Done at import so any caller of this module is covered.
Object.assign(globalThis, globals);

// Substrings that betray a software rasterizer, used as a secondary signal behind
// `info.isFallbackAdapter`. A benchmark on one of these would report timings that
// mean nothing, so we refuse rather than quietly produce them.
const SOFTWARE_MARKERS = ['swiftshader', 'software', 'llvmpipe', 'lavapipe', 'basic render'];

// Dawn's native instance must outlive every device created from it: if it is
// garbage-collected while a device is still in use, the process segfaults. Callers
// typically keep only the `device`, so acquisitions are memoised here — that both
// pins the instance and stops repeat calls spinning up a second one.
const acquired = new Map();

/** One-line, human-readable adapter identity, for logs and result records. */
export function formatIdentity(identity) {
  return `${identity.vendor}/${identity.device} (${identity.architecture}) - ${identity.description}`;
}

function readIdentity(adapter) {
  // adapter.info fields are prototype getters — read them one by one.
  // JSON.stringify(adapter.info) returns "{}" and would lose everything.
  const info = adapter.info ?? {};
  return {
    vendor: info.vendor ?? '',
    architecture: info.architecture ?? '',
    device: info.device ?? '',
    description: info.description ?? '',
    // Recorded, not just checked, so a result file proves it came from hardware.
    isFallbackAdapter: info.isFallbackAdapter === true,
  };
}

/**
 * Acquire a hardware GPUDevice through Dawn.
 *
 * Throws if no adapter is available, or if the adapter is a software fallback:
 * benchmark numbers from a software rasterizer are meaningless, so we fail loudly
 * instead of recording them. Pass `backend` to pin Dawn's backend on machines that
 * offer several (e.g. 'd3d12' vs 'vulkan' on the same NVIDIA card).
 *
 * Repeat calls with the same options return the same device. Call
 * {@link releaseDawnDevice} when finished so the process can exit.
 *
 * @param {object} [options]
 * @param {GPUPowerPreference} [options.powerPreference='high-performance']
 * @param {string} [options.backend] Dawn backend: 'metal' | 'd3d12' | 'vulkan' | ...
 * @returns {Promise<{ gpu: GPU, adapter: GPUAdapter, device: GPUDevice, identity: object }>}
 */
export async function getDawnDevice({ powerPreference = 'high-performance', backend } = {}) {
  const key = `${powerPreference}|${backend ?? ''}`;
  const existing = acquired.get(key);
  if (existing) {
    return existing;
  }

  const gpu = create(backend ? [`backend=${backend}`] : []);
  const adapter = await gpu.requestAdapter({ powerPreference });
  if (!adapter) {
    throw new Error('No WebGPU adapter available from Dawn.');
  }

  const identity = readIdentity(adapter);
  // `info.isFallbackAdapter` is the authoritative signal. Note the adapter itself
  // has no `isFallbackAdapter` property in Dawn — reading `adapter.isFallbackAdapter`
  // yields undefined, so a check against it would silently never fire.
  const looksSoftware =
    identity.isFallbackAdapter ||
    SOFTWARE_MARKERS.some((marker) => formatIdentity(identity).toLowerCase().includes(marker));
  if (looksSoftware) {
    throw new Error(
      `Refusing a software adapter (results would be meaningless): ${formatIdentity(identity)}`,
    );
  }

  const device = await adapter.requestDevice();
  const entry = { gpu, adapter, device, identity };
  acquired.set(key, entry);
  return entry;
}

/**
 * Destroy every device acquired here and drop the memoised instances.
 *
 * Required before a script ends: while a Dawn device is alive it keeps handles open
 * and Node never exits, so a script that simply falls off the end hangs forever
 * (in CI that reads as a silent timeout rather than a failure). Destroying the
 * device releases those handles and lets the process exit naturally — preferable to
 * papering over the hang with `process.exit()`, which would also discard pending
 * output.
 */
export function releaseDawnDevice() {
  for (const { device } of acquired.values()) {
    device.destroy();
  }
  acquired.clear();
}
