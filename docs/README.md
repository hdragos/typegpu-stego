# Design notes — GPU backend

Three documents, each answering a different question about the TypeGPU LSB
backend in `src/lsb-gpu.ts`. Read them in this order.

| document                                             | question it answers                                                                                                                                                                                        |
| ---------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [gpu-parallelization.md](gpu-parallelization.md)     | **Why is this parallel at all?** The execution model — invocations, workgroups, lanes — explained against task queues and shared-memory threading, and why one worker owns one block of output.            |
| [gpu-bit-mapping.md](gpu-bit-mapping.md)             | **Which payload bit goes where?** The index arithmetic: the forward/inverse formula pair, why every division is done on the host, and worked examples for RGB and RGBA.                                    |
| [gpu-kernels-explained.md](gpu-kernels-explained.md) | **What does the code actually do?** A plain-English, line-by-line read of both compute kernels, with traces and a side-by-side comparison.                                                                 |
| [benchmarking.md](benchmarking.md)                   | **How do I run the benchmarks?** Running the CPU-vs-GPU benchmark, what it measures, how the crossover is derived, and comparing a run against a baseline. Also the headless Node + Dawn setup it runs on. |

## Verifying the GPU path

Node has no WebGPU, so the unit tests can prove the kernels _compile_ but not
that they _compute_. `verify/` is a browser harness that runs the real dispatch
and compares it against the CPU codec byte for byte:

```bash
pnpm build && npx vite --port 5178 --strictPort
```

then open `http://localhost:5178/verify/index.html`. It imports `dist/`, so it
also confirms the tsup plugin baked the kernel metadata into the published
artifact correctly.
