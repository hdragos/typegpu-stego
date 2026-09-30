# Design notes — GPU backend

Each document answers a different question about the GPU backend: the LSB
kernels in `src/lsb-gpu.ts`, and the shared GPU code in `src/gpu-codec.ts`. Read
them in this order.

| document                                             | question it answers                                                                                                                                                                                    |
| ---------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| [gpu-parallelization.md](gpu-parallelization.md)     | **Why is this parallel at all?** The execution model — invocations, workgroups, lanes — explained against task queues and shared-memory threading, and why one worker owns one block of output.        |
| [gpu-memory.md](gpu-memory.md)                       | **Where does the data go?** One GPU call from start to finish: the buffers, every copy between CPU and GPU memory, how much memory it takes, and when it's freed.                                      |
| [gpu-bit-mapping.md](gpu-bit-mapping.md)             | **Which payload bit goes where?** The index arithmetic: the forward/inverse formula pair, why every division is done on the host, and worked examples for RGB and RGBA.                                |
| [gpu-kernels-explained.md](gpu-kernels-explained.md) | **What does the code actually do?** A plain-English, line-by-line read of both compute kernels, with traces and a side-by-side comparison.                                                             |
| [benchmarking.md](benchmarking.md)                   | **How do I run the benchmarks?** What the two benchmarks (speed and memory) measure and why, how to run them, how to compare a run against a baseline, and the headless Node + Dawn setup they run on. |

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
