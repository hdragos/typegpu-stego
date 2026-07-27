/**
 * WebGPU capability detection and device selection.
 *
 * The library never takes a native WebGPU binding as a runtime dependency. In a
 * browser, `navigator.gpu` is provided by the engine; on a server it exists only
 * if the consumer has installed a WebGPU polyfill and assigned it to
 * `globalThis.navigator.gpu` themselves. This module treats both cases
 * identically — a single code path, no `typeof window` / environment branching —
 * and degrades to `null` (meaning "fall back to the CPU backend") whenever a GPU
 * device cannot be obtained. Callers who manage their own device (e.g. a
 * long-running or multi-tenant server) may inject a `GPUDevice` directly instead
 * of relying on global detection.
 *
 * The WebGPU types used here (`GPU`, `GPUDevice`, `GPUAdapter`, ...) are ambient
 * global types provided by the dev-only `@webgpu/types` package — listed in
 * `devDependencies` and enabled via `compilerOptions.types` in tsconfig. They are
 * type-only: there is nothing to import and no runtime dependency (in particular,
 * they do NOT come from `typegpu`).
 */

/**
 * GPU-selection modes, exposed as named constants rather than bare strings (the
 * same pattern as `Framing` in `framing.ts`). The companion {@link GpuMode} type
 * resolves to the underlying string union, so the public API still accepts
 * `'auto'` / `'cpu'` directly from consumers.
 */
export const GpuMode = {
  /** Detect WebGPU and request a device, falling back to the CPU backend if none. */
  AUTO: 'auto',
  /** Never use the GPU; always run on the CPU backend. */
  CPU: 'cpu',
} as const;

/** One of the {@link GpuMode} values. */
export type GpuMode = (typeof GpuMode)[keyof typeof GpuMode];

/**
 * How a codec should obtain the GPU device it runs on:
 *
 * - `GpuMode.AUTO` (the default) — detect WebGPU and request a device,
 *   transparently falling back to the CPU backend if none can be acquired.
 * - `GpuMode.CPU` — never use the GPU; always run on the CPU backend.
 * - a `GPUDevice` — use this exact device (explicit injection). Detection is
 *   skipped entirely and the caller owns the device's lifetime.
 */
export type GpuPreference = GpuMode | GPUDevice;

/**
 * Read `navigator.gpu` through `globalThis` — the single place the structural cast
 * lives (it is what lets the module compile without the DOM lib and behave the
 * same in a browser and in polyfilled Node). Returns `undefined` when it is
 * absent, or when *reading* it throws (e.g. a polyfill exposing `gpu` via a getter
 * that throws), so all detection degrades to "no GPU" rather than propagating.
 */
function getGpu(): GPU | undefined {
  try {
    return (globalThis as { navigator?: { gpu?: GPU } }).navigator?.gpu;
  } catch {
    return undefined;
  }
}

/**
 * Synchronously report whether the WebGPU API is *present* in this environment.
 *
 * This only checks that `navigator.gpu` exists — a cheap feature-detect that does
 * **not** guarantee a working adapter/device can actually be acquired (a machine
 * may expose the API yet have no compatible adapter). For that, use the
 * asynchronous {@link requestGpuDevice}.
 */
export function isWebGpuSupported(): boolean {
  return getGpu() != null;
}

/**
 * Power hint passed to `requestAdapter`: prefer the discrete / high-performance
 * GPU. On a laptop with both integrated and discrete GPUs the UA default often
 * returns the low-power integrated adapter, which would throttle the
 * compute-heavy embed/extract work. Naming it keeps the value out of the call
 * site; typed as `GPUPowerPreference` so only valid values compile.
 */
const ADAPTER_POWER_PREFERENCE: GPUPowerPreference = 'high-performance';

/**
 * Attempt to acquire a GPU device, resolving to `null` if one is unavailable.
 *
 * Requests a high-performance adapter and then a device, returning `null` on **any** failure —
 * WebGPU absent, no compatible adapter (headless, locked-down, or unsupported
 * hardware), or a rejected/thrown request. A `null` result is the normal signal
 * to fall back to the CPU backend; it is never surfaced as an error.
 */
export async function requestGpuDevice(): Promise<GPUDevice | null> {
  const gpu = getGpu();
  if (gpu == null) {
    return null;
  }
  try {
    const adapter = await gpu.requestAdapter({ powerPreference: ADAPTER_POWER_PREFERENCE });
    if (!adapter) {
      return null;
    }
    return await adapter.requestDevice();
  } catch {
    return null;
  }
}

/**
 * Resolve a {@link GpuPreference} to a concrete `GPUDevice`, or `null` to signal
 * the CPU backend. This is the single call a GPU-capable codec makes (typically
 * once, at construction) to decide how it will run:
 *
 * - `'cpu'` -> `null` (force CPU; no detection performed).
 * - a `GPUDevice` -> that device, returned as-is (injection; no detection).
 * - `'auto'` -> {@link requestGpuDevice} (a device if one can be acquired, else `null`).
 *
 * A non-`null` result means "use the GPU"; `null` means "use the CPU".
 */
export async function resolveGpuDevice(
  preference: GpuPreference = GpuMode.AUTO,
): Promise<GPUDevice | null> {
  if (preference === GpuMode.CPU) {
    return null;
  }
  if (preference === GpuMode.AUTO) {
    return requestGpuDevice();
  }
  // Only a genuine GPUDevice object is treated as injection; an unknown string
  // (e.g. a mis-typed 'AUTO' from a plain-JS caller) must fail loudly rather than
  // be handed back as a bogus "device".
  if (typeof preference !== 'object' || preference === null) {
    throw new RangeError(
      `unknown GPU preference: ${String(preference)} (expected '${GpuMode.AUTO}', '${GpuMode.CPU}', or a GPUDevice)`,
    );
  }
  return preference;
}
