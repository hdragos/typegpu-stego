# typegpu-stego

Isomorphic TypeScript steganography library — runs in the browser and on the server, using [TypeGPU](https://typegpu.com) for WebGPU-accelerated encode/decode with automatic CPU fallback when no GPU is available.

## Status

Early scaffold — no algorithms implemented yet. See roadmap below.

## Design

- Operates on raw pixel buffers (`Uint8ClampedArray` + width/height), not image files — image decode/encode is left to the consumer. Lossless formats only (PNG/BMP); JPEG recompression destroys hidden data.
- GPU acceleration is opportunistic and non-invasive: the library never depends on any native WebGPU binding. It detects `navigator.gpu` where available (native in-browser, or opt-in on servers if the consumer polyfills it) and also accepts an explicit `GPUDevice` injected by the caller. No GPU present falls back to a pure-TS CPU implementation automatically.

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
