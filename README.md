# typegpu-stego

Isomorphic TypeScript steganography library — runs in the browser and on the server, using [TypeGPU](https://typegpu.com) for WebGPU-accelerated encode/decode with automatic CPU fallback when no GPU is available.

## Status

Early scaffold — no algorithms implemented yet. See roadmap below.

## Design

- Operates on raw pixel buffers (`Uint8ClampedArray` + width/height), not image files — image decode/encode is left to the consumer. Lossless formats only (PNG/BMP); JPEG recompression destroys hidden data.
- GPU acceleration is opportunistic and non-invasive: the library never depends on any native WebGPU binding. It detects `navigator.gpu` where available (native in-browser, or opt-in on servers if the consumer polyfills it) and also accepts an explicit `GPUDevice` injected by the caller. No GPU present falls back to a pure-TS CPU implementation automatically.

## GPU acceleration

GPU support is **opportunistic, isomorphic, and dependency-free**. The library
ships no native WebGPU binding of its own; it uses whatever `navigator.gpu` it
finds and falls back to a pure-TypeScript CPU implementation when there is none.
The exact same code runs in the browser and on the server — there is no
environment branching.

> Status: the detection utilities and the `GpuPreference` type below are
> available now. The `gpu` option on codecs arrives with the GPU backends (the
> current LSB codec is CPU-only).

### Choosing a device

GPU-capable codecs accept a `gpu` preference of type `GpuPreference`:

| value          | behaviour                                                            |
| -------------- | -------------------------------------------------------------------- |
| `GpuMode.AUTO` | (default) detect WebGPU, request a device, fall back to CPU if none. |
| `GpuMode.CPU`  | never use the GPU — always run the CPU backend.                      |
| a `GPUDevice`  | use this exact device (explicit injection); detection is skipped.    |

`GpuMode.AUTO` / `GpuMode.CPU` are named constants; their string values `'auto'` /
`'cpu'` are accepted too. Internally a preference resolves to _a device or
`null`_, where `null` simply means "use the CPU". A missing or unavailable GPU is
never an error.

### Detection utilities

```ts
import { isWebGpuSupported, requestGpuDevice, resolveGpuDevice } from 'typegpu-stego';

isWebGpuSupported(); // sync: is `navigator.gpu` present? (API presence only)
await requestGpuDevice(); // async: a GPUDevice, or null if one can't be acquired
await resolveGpuDevice(pref); // async: apply a GpuPreference -> GPUDevice | null
```

`isWebGpuSupported()` is a cheap synchronous check that the API _exists_; it does
not guarantee a working adapter. `requestGpuDevice()` does the real, asynchronous
work (request an adapter, then a device) and returns `null` on any failure.

### Browser

`navigator.gpu` is provided by the engine (Chromium, Firefox, Safari, ...), so
`GpuMode.AUTO` just works where WebGPU is enabled and transparently falls back to CPU
where it isn't.

### Server (Node)

Node has no built-in WebGPU. To use the GPU on a server you **opt in** by
installing a WebGPU implementation yourself (for example a Dawn-based N-API
package) — it is never a dependency of this library. Two ways to wire it up:

1. **Polyfill the global** (mirrors the browser; simplest). Expose your
   implementation's `GPU` object as `navigator.gpu` before using the library, and
   `'auto'` detection then works exactly as in the browser:

   ```ts
   // pseudo-code — the polyfill package's API varies
   (globalThis as { navigator?: { gpu?: unknown } }).navigator ??= {};
   (globalThis as { navigator: { gpu?: unknown } }).navigator.gpu = createWebGpu();
   ```

2. **Inject a device** (cleaner for long-running / multi-tenant servers — avoids a
   shared mutable global). Build a `GPUDevice` yourself and pass it as the codec's
   `gpu` preference; the library uses it directly and skips detection.

Either way, this library's own dependency tree stays free of anything
GPU-native (`@webgpu/types` is a dev-only type dependency).

# Known limitations

- **Lossless formats only.** LSB/PVD survive PNG/BMP but not JPEG — JPEG recompression destroys the hidden data. Encode/decode against raw pixels, not re-encoded JPEGs.
- **RGB channels only; alpha is never touched.** Data is embedded exclusively in the R/G/B channels. The alpha channel is passed through byte-exact — real images have near-uniform alpha, so hiding data there is an obvious steganalysis tell. (Alpha-channel embedding may become an opt-in policy later.)
- **Transparent and premultiplied-alpha images are risky carriers.** RGB data embedded in fully-transparent pixels (`alpha = 0`) can be discarded by downstream flatten/export steps, and premultiplied-alpha pipelines mangle the low RGB bits on round-trip. Prefer opaque images as carriers.

## License

MIT
