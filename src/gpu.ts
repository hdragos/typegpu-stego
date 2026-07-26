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
 * Synchronously report whether the WebGPU API is *present* in this environment.
 *
 * This only checks that `navigator.gpu` exists — a cheap feature-detect that does
 * **not** guarantee a working adapter/device can actually be acquired (a machine
 * may expose the API yet have no compatible adapter). For that, use the
 * asynchronous {@link requestGpuDevice}. `navigator` is read through `globalThis`
 * with a narrow cast so this compiles without the DOM lib and behaves the same in
 * a browser and in (polyfilled) Node.
 */
export function isWebGpuSupported(): boolean {
  const nav = (globalThis as { navigator?: { gpu?: GPU } }).navigator;
  return nav?.gpu != null;
}

/**
 * Attempt to acquire a GPU device, resolving to `null` if one is unavailable.
 *
 * Requests an adapter and then a device, returning `null` on **any** failure —
 * WebGPU absent, no compatible adapter (headless, locked-down, or unsupported
 * hardware), or a rejected/thrown request. A `null` result is the normal signal
 * to fall back to the CPU backend; it is never surfaced as an error.
 */
export async function requestGpuDevice(): Promise<GPUDevice | null> {
  const nav = (globalThis as { navigator?: { gpu?: GPU } }).navigator;
  const gpu = nav?.gpu;
  if (!gpu) {
    return null;
  }
  try {
    const adapter = await gpu.requestAdapter();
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
  return preference;
}
