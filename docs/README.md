# Design notes — GPU backend

Three documents, each answering a different question about the TypeGPU LSB
backend in `src/lsb-gpu.ts`. Read them in this order.

| document                                             | question it answers                                                                                                                                                                             |
| ---------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [gpu-parallelization.md](gpu-parallelization.md)     | **Why is this parallel at all?** The execution model — invocations, workgroups, lanes — explained against task queues and shared-memory threading, and why one worker owns one block of output. |
| [gpu-bit-mapping.md](gpu-bit-mapping.md)             | **Which payload bit goes where?** The index arithmetic: the forward/inverse formula pair, why every division is done on the host, and worked examples for RGB and RGBA.                         |
| [gpu-kernels-explained.md](gpu-kernels-explained.md) | **What does the code actually do?** A plain-English, line-by-line read of both compute kernels, with traces and a side-by-side comparison.                                                      |
