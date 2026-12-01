# Changelog

What changed in each version. Versions follow [Semantic Versioning](https://semver.org):
until 1.0, a minor version can change the API.

## 0.1.0

The first release.

- **LSB steganography** on raw RGBA or RGB pixel buffers: `LsbCodec` on the CPU, and
  `GpuLsbCodec`, through `createLsbCodec`, on the GPU through TypeGPU. Both give the same
  output, byte for byte.
- **Automatic CPU fallback** when there's no WebGPU, for images smaller than
  `minGpuBytes`, and for every call after the GPU device is lost.
- **Options:** `channelMasks`, `framing`, `slotStride` (with `slotStrideToFill`, which
  picks the largest that fits), `gpu` (`GpuMode.AUTO`, `GpuMode.CPU`, or your own
  `GPUDevice`, such as one from Dawn in Node), and `minGpuBytes`.
- **Capacity and errors:** `capacity()`, and the typed errors `CapacityExceededError`,
  `MalformedStegoError` and `GpuBackendError`.
- **GPU detection:** `isWebGpuSupported`, `requestGpuDevice` and `resolveGpuDevice`.
