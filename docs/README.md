# Design notes — GPU backend

Each document answers a different question about the GPU backend: the LSB
kernels in `src/lsb-gpu.ts`, and the shared GPU code in `src/gpu-codec.ts`. Read
them in this order.

| document                                             | question it answers                                                                                                                                                                                    |
| ---------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| [gpu-parallelization.md](gpu-parallelization.md)     | **How is the work split?** Workers, workgroups and the grid-stride loop, and why no two workers ever write the same memory.                                                                            |
| [gpu-memory.md](gpu-memory.md)                       | **Where does the data go?** One GPU call from start to finish: the buffers, every copy between CPU and GPU memory, how much memory it takes, and when it's freed.                                      |
| [gpu-bit-mapping.md](gpu-bit-mapping.md)             | **Which payload bit goes where?** The mapping on the CPU and the GPU, why the GPU never divides, block sizes, and worked examples for RGB and RGBA.                                                    |
| [gpu-kernels-explained.md](gpu-kernels-explained.md) | **What does the code do?** A line-by-line read of both kernels, and a side-by-side comparison.                                                                                                         |
| [benchmarking.md](benchmarking.md)                   | **How do I run the benchmarks?** What the two benchmarks (speed and memory) measure and why, how to run them, how to compare a run against a baseline, and the headless Node + Dawn setup they run on. |

## Glossary

The guides share these terms. Where a term has a name in the code, it's in the last
column.

| term             | meaning                                                                                  | in the code                               |
| ---------------- | ---------------------------------------------------------------------------------------- | ----------------------------------------- |
| carrier          | The image the payload is hidden in.                                                      | `carrierImage`                            |
| payload          | The secret bytes.                                                                        | `Payload`                                 |
| framing          | A short header in front of the payload that tells `decode` how long it is.               | `Framing`, `addFraming`                   |
| stream           | The framing header plus the payload: the bytes that actually get embedded.               | `stream`                                  |
| bit-plane        | One bit position in a channel's byte. Plane 0 is the least significant bit.              | `plane`                                   |
| slot             | One place a payload bit can go: a channel, and a bit-plane in it.                        | `slotsPerPixel`                           |
| pixel stride     | Which pixels carry the stream: every _k_-th one, starting with pixel 0. Default 1.       | `pixelStride`, `pixelStrideBytes`         |
| order index      | A pixel's position among the pixels that carry the stream, in the order it fills them.   | `orderIndex`                              |
| plan             | The slots of one pixel, in order. Every pixel in the order uses the same plan.           | `EmbedPlan`, `flattenPlan`                |
| kernel           | A function that runs on the GPU. Also called a shader.                                   | —                                         |
| embed, extract   | The two kernels. `encode` runs the embed kernel, and `decode` runs the extract kernel.   | `encodeKernel`, `decodeKernel`            |
| pipeline         | A kernel compiled for the GPU, ready to run. A codec builds its pipelines once.          | `encodePipeline`, `decodePipeline`        |
| worker           | One run of a kernel. WebGPU calls it an invocation.                                      | its index is `input.gid.x`                |
| workgroup        | A fixed-size batch of workers, launched together. Ours hold 64.                          | `WORKGROUP_SIZE`                          |
| dispatch         | One launch of a kernel, over a number of workgroups.                                     | `dispatchWorkgroups`, `workgroupCountFor` |
| lane             | A hardware thread. Lanes run in small groups that execute the same instruction together. | —                                         |
| buffer           | A block of GPU memory.                                                                   | `createBuffer`                            |
| root             | TypeGPU's handle on a GPU device. Buffers and pipelines are created from it.             | `tgpu.initFromDevice`                     |
| word             | 32 bits (4 bytes). Our kernels read and write buffers a word at a time.                  | `u32`, `BYTES_PER_WORD`                   |
| block            | The share of work one worker owns: pixels to embed into, or payload words to extract.    | `blockSizing`, `decodeBlockSizing`        |
| upload, readback | Copying data to the GPU, and copying results back.                                       | `readBytes` for readback                  |
| staging buffer   | A buffer JavaScript is allowed to read. Results are copied into it for readback.         | `readBytes`                               |
| error scope      | Collects the errors from a group of GPU commands, which the device reports later.        | `withErrorScope`                          |

## Verifying the GPU path

The unit tests run without a GPU, so they can prove the kernels _compile_ but not
that they _compute_ the right bytes. Two checks run the real kernels and compare the
output with the CPU codec byte for byte:

- **In Node:** `pnpm verify:node` runs headless on the machine's GPU, through Dawn.
  See [Check correctness first](benchmarking.md#check-correctness-first).
- **In a browser:** `verify/` is a page that does the same in a real browser. Run

  ```bash
  pnpm build && npx vite --port 5178 --strictPort
  ```

  then open `http://localhost:5178/verify/index.html`.

Both import `dist/`, so they also confirm that the tsup plugin baked the kernel
metadata into the published artifact correctly.

## Diagrams

The SVG diagrams in `images/` are drawn by `images/diagrams.py`. To change one, edit
the script and run `pnpm docs:diagrams`; don't edit the SVG files by hand.
