# typegpu-stego

Isomorphic TypeScript steganography library — runs in the browser and on the server, using [TypeGPU](https://typegpu.com) for WebGPU-accelerated encode/decode with automatic CPU fallback when no GPU is available.

Try it in your browser with [Stegodon](https://hdragos.github.io/typegpu-stego-showcase/),
the showcase app.

## Status

Version 0.1.0. LSB steganography works on the CPU and on the GPU, with automatic CPU
fallback. PVD is next. Until 1.0, a minor version can change the API; the
[changelog](CHANGELOG.md) says what changed.

## Quick start

The package isn't on npm yet. Install it from its GitHub release:

```bash
npm install https://github.com/hdragos/typegpu-stego/releases/download/v0.1.0/typegpu-stego-0.1.0.tgz
```

```ts
import { createLsbCodec, createPixelBuffer } from 'typegpu-stego';

// The image as raw RGBA bytes. In a browser they come from a canvas; in Node,
// from an image library such as sharp or pngjs.
const image = context.getImageData(0, 0, canvas.width, canvas.height);
const carrier = createPixelBuffer(image.data, image.width, image.height, 4);

// Runs on the GPU when one is available and the image is large enough,
// otherwise on the CPU. The output is the same either way.
const codec = await createLsbCodec();

const secret = new TextEncoder().encode('meet at noon');
const stego = await codec.encode(carrier, secret); // a new image; carrier is unchanged
const found = await codec.decode(stego);

new TextDecoder().decode(found); // 'meet at noon'
```

Save the result in a lossless format such as PNG, because JPEG compression destroys
the hidden bits. `codec.capacity(carrier)` tells you how many bytes an image can
hold; a larger payload makes `encode` reject with `CapacityExceededError`. For a
CPU-only codec with no async setup, use `new LsbCodec()`.

### Options

Pass these to `createLsbCodec`; `new LsbCodec` takes the first three. Decode with
the same options you encoded with.

| option         | default        | what it does                                                                                                                     |
| -------------- | -------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `channelMasks` | `[1, 1, 1]`    | Which bits of R, G and B carry data. Bit _i_ of a mask selects bit-plane _i_. More bits hold more data, but are easier to see.   |
| `framing`      | `Framing.FULL` | The header in front of the payload. With `FULL`, `decode` can tell when an image holds nothing and throws `MalformedStegoError`. |
| `slotStride`   | `1`            | Spreads a small payload over the whole image instead of its top rows. See [Spreading the payload](#spreading-the-payload).       |
| `gpu`          | `GpuMode.AUTO` | Where to run: `GpuMode.AUTO`, `GpuMode.CPU`, or a `GPUDevice` you provide. See [GPU acceleration](#gpu-acceleration).            |
| `minGpuBytes`  | 256 KiB        | The smallest image, in bytes, sent to the GPU. Smaller images run faster on the CPU.                                             |

### Spreading the payload

Each bit the masks select is a _slot_: one place a payload bit can go. With the
default masks, every pixel has three slots, the lowest bit of R, G and B. The codec
counts the slots pixel by pixel from the top-left, and by default it fills them in
that order. So a payload smaller than the capacity changes only the image's top
rows. Zoomed in, or under a statistical test such as the chi-square attack, that
band stands out.

The `slotStride` option spreads the payload out: bit _j_ goes into slot
_j_ × `slotStride`, counting the bits of the header in front of the payload first.
With the default masks, a slot stride of 4 puts bits 0 to 3 in the red of pixel 0,
the green of pixel 1, the blue of pixel 2 and the red of pixel 4:

![Where the payload bits go at slot strides 1, 2, 4 and 3](docs/images/slot-stride.svg)

`slotStrideToFill` picks the largest slot stride at which the payload still fits, so
the payload reaches the bottom of the image:

```ts
import { createLsbCodec, slotStrideToFill } from 'typegpu-stego';

const slotStride = slotStrideToFill(carrier, secret.length);
const codec = await createLsbCodec({ slotStride });
const stego = await codec.encode(carrier, secret);

// The image doesn't record the slot stride, so decode with the same value.
const found = await codec.decode(stego);
```

If you set `channelMasks` or `framing`, pass the same values to `slotStrideToFill`
as its third argument: `slotStrideToFill(carrier, secret.length, { channelMasks })`.
It throws `CapacityExceededError` when the payload doesn't fit even with every slot.

Things to know:

- **Capacity shrinks.** Only every `slotStride`-th slot carries data, so the image
  stores about `1 / slotStride` as many bytes, and the header still comes out of
  those. For example, 16 x 16 pixels with the default masks hold 89 bytes of payload
  at a slot stride of 1, but 6 at a slot stride of 7.
- **Large payloads can't spread.** A slot stride of 2 roughly halves the capacity,
  so a payload bigger than that fits only at 1.
- **A slot stride isn't a secret.** Anyone can find it by trying each value. It
  spreads the changes; it doesn't hide them.
- **The slots it uses form a regular pattern.** For example, a slot stride equal to
  the image's width times its slots per pixel lines them all up in one column.
- **Avoid values that share a factor with the slots per pixel.** With the default
  masks (three slots per pixel), a slot stride of 3 or 6 only ever reaches red. That
  amounts to a narrower mask, and stands out statistically. The codec allows it, and
  `slotStrideToFill` can return one.

## Design

- Operates on raw pixel buffers (a `Uint8ClampedArray` plus width, height and channel count), not image files — image decode/encode is left to the consumer. Lossless formats only (PNG/BMP); JPEG recompression destroys hidden data.
- GPU acceleration is opportunistic and dependency-free, with automatic CPU fallback — see [GPU acceleration](#gpu-acceleration) below.

## GPU acceleration

GPU support is **opportunistic, isomorphic, and dependency-free**. The library
ships no native WebGPU binding of its own; it uses whatever `navigator.gpu` it
finds and falls back to a pure-TypeScript CPU implementation when there is none.
The exact same code runs in the browser and on the server — there is no
environment branching.

### Choosing a device

`createLsbCodec` takes a `gpu` option of type `GpuPreference`:

| value          | behaviour                                                            |
| -------------- | -------------------------------------------------------------------- |
| `GpuMode.AUTO` | (default) detect WebGPU, request a device, fall back to CPU if none. |
| `GpuMode.CPU`  | never use the GPU — always run the CPU backend.                      |
| a `GPUDevice`  | use this exact device (explicit injection); detection is skipped.    |

`GpuMode.AUTO` / `GpuMode.CPU` are named constants; their string values `'auto'` /
`'cpu'` are accepted too. Internally a preference resolves to _a device or
`null`_, where `null` simply means "use the CPU". A missing or unavailable GPU is
never an error.

If the device is lost later, for example after a driver reset or sleep, the codec runs
every later call on the CPU, and `hasGpu` turns false. A call that's running at that
moment fails with a `GpuBackendError`, so retry it.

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
installing a WebGPU implementation yourself (for example the `webgpu`
package, a Node build of Chrome's Dawn, which this repository's own tooling uses in
`benchmark/device.mjs`) — it is never a dependency of this library. Two ways to wire it up:

1. **Inject a device** (recommended; works on any Node version and is cleaner for
   long-running / multi-tenant servers — no shared mutable global). Build a
   `GPUDevice` yourself and pass it as the codec's `gpu` preference; the library
   uses it directly and skips detection.

2. **Polyfill the global** (mirrors the browser). Expose your implementation's
   `GPU` object as `navigator.gpu` so `GpuMode.AUTO` detection works as in the
   browser. Caveat: Node 21+ ships a **read-only** built-in `navigator`, so a plain
   `globalThis.navigator.gpu = ...` assignment throws or no-ops there — define the
   property explicitly instead:

   ```ts
   // pseudo-code — the polyfill package's API varies
   Object.defineProperty(globalThis, 'navigator', {
     value: { gpu: createWebGpu() },
     configurable: true,
   });
   ```

Either way, this library's own dependency tree stays free of anything
GPU-native (`@webgpu/types` is a dev-only type dependency).

## Known limitations

- **Lossless formats only.** LSB/PVD survive PNG/BMP but not JPEG — JPEG recompression destroys the hidden data. Encode/decode against raw pixels, not re-encoded JPEGs.
- **RGB channels only; alpha is never touched.** Data is embedded exclusively in the R/G/B channels. The alpha channel is passed through byte-exact — real images have near-uniform alpha, so hiding data there is an obvious steganalysis tell. (Alpha-channel embedding may become an opt-in policy later.)
- **Transparent and premultiplied-alpha images are risky carriers.** RGB data embedded in fully-transparent pixels (`alpha = 0`) can be discarded by downstream flatten/export steps, and premultiplied-alpha pipelines mangle the low RGB bits on round-trip. Prefer opaque images as carriers.

## Learn more

The [design notes](docs/README.md) explain how the GPU backend works: how the work
is split between GPU workers, where each payload bit goes, what the kernels do line
by line, how data moves between CPU and GPU memory, and how to benchmark it.

## License

MIT
