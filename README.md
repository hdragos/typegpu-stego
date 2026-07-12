# typegpu-stego

Isomorphic TypeScript steganography library — runs in the browser and on the server, using [TypeGPU](https://typegpu.com) for WebGPU-accelerated encode/decode with automatic CPU fallback when no GPU is available.

## Status

Early scaffold — no algorithms implemented yet. See roadmap below.

## Design

- Operates on raw pixel buffers (`Uint8ClampedArray` + width/height), not image files — image decode/encode is left to the consumer. Lossless formats only (PNG/BMP); JPEG recompression destroys hidden data.
- GPU acceleration is opportunistic and non-invasive: the library never depends on any native WebGPU binding. It detects `navigator.gpu` where available (native in-browser, or opt-in on servers if the consumer polyfills it) and also accepts an explicit `GPUDevice` injected by the caller. No GPU present falls back to a pure-TS CPU implementation automatically.

# Known limitations

- **Lossless formats only.** LSB/PVD survive PNG/BMP but not JPEG — JPEG recompression destroys the hidden data. Encode/decode against raw pixels, not re-encoded JPEGs.
- **RGB channels only; alpha is never touched.** Data is embedded exclusively in the R/G/B channels. The alpha channel is passed through byte-exact — real images have near-uniform alpha, so hiding data there is an obvious steganalysis tell. (Alpha-channel embedding may become an opt-in policy later.)
- **Transparent and premultiplied-alpha images are risky carriers.** RGB data embedded in fully-transparent pixels (`alpha = 0`) can be discarded by downstream flatten/export steps, and premultiplied-alpha pipelines mangle the low RGB bits on round-trip. Prefer opaque images as carriers.

## Roadmap

1. ~~Repo scaffold~~
2. Core abstractions: pixel buffer types, Encoder/Decoder interface, GPU capability detection + device injection
3. LSB (least significant bit) encoding/decoding, CPU backend
4. LSB, TypeGPU backend
5. PVD (pixel value differencing) encoding/decoding, CPU backend
6. PVD, TypeGPU backend

A companion showcase app (React + Tailwind, runs entirely client-side) tracks these milestones in a separate repo.

## License

MIT
