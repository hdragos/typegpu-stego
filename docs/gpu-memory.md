# Where the data goes during one GPU call

> Context: design notes for the GPU backend in `typegpu-stego`. The other guides
> explain what happens _inside_ the kernel: who does which work
> ([gpu-parallelization.md](gpu-parallelization.md)), which bit goes where
> ([gpu-bit-mapping.md](gpu-bit-mapping.md)) and the kernel code itself
> ([gpu-kernels-explained.md](gpu-kernels-explained.md)). This one covers what
> happens _around_ it: which buffers exist, every copy between CPU and GPU memory,
> how much memory a call takes, and when that memory is freed.
>
> Terms used across the guides are defined in the [glossary](README.md#glossary).

## The GPU can't see your variables

The GPU works on its own memory. It can't read a JavaScript array, so every call
copies the image into a GPU **buffer**, runs the kernel on it, and copies the
result back out. The helpers for both directions live in `src/gpu-codec.ts`, and
`encodeOnGpu` and `decodeOnGpu` in `src/lsb-gpu.ts` put them together.

Here is one encode. Every one-way arrow is a copy.

![Where the bytes go during one GPU encode](images/gpu-memory-round-trip.svg)

## Step by step

1. **Pack.** `packBytesToWords` copies the image into a `Uint32Array`, because
   the kernels read memory as 32-bit words (`u32`), not as single bytes.
2. **Upload.** TypeGPU creates each GPU buffer the first time it's needed, which
   here is the moment the kernel is launched. It opens the new buffer's memory to
   JavaScript, copies the words in, and then hands the buffer to the GPU. The
   image's words go straight into the output buffer. The payload, the plan (which
   bits of which channels carry data) and a few sizes travel the same way, as three
   small buffers.
3. **Run the kernel.** The kernel reads the payload and edits the output buffer in
   place. It visits only the words the stream's bits land in, so every other byte
   keeps the value it was uploaded with. With a slot stride, those words spread over
   the whole image, but the kernel's work still scales with the payload, not the
   image. Each word belongs to one worker, so no worker sees another's changes half
   done.
4. **Copy on the GPU.** WebGPU doesn't let a buffer be both writable by a kernel
   and readable by JavaScript. So `readBytes` copies the output into a
   **staging buffer** that JavaScript is allowed to read.
5. **Map and copy out.** `mapAsync` is where JavaScript waits for the GPU to
   finish. It then exposes the staging memory, much like Python's `mmap`. And
   just as a `memoryview` of an `mmap` becomes invalid once the `mmap` is closed,
   the mapped range stops being readable once it's unmapped. So `copyMappedBytes`
   copies the bytes into a new array first.

The work reaches the GPU in two batches. Launching the kernel creates and fills
the buffers, then submits the compute pass. `readBytes` then submits the copy to
the staging buffer. The GPU runs them in order, and JavaScript first waits at
step 5.

## Catching GPU errors

Most GPU mistakes don't throw where they happen. The device checks each command
later, and reports a problem to the newest open **error scope**. So a call opens a
scope, issues its commands and closes it, and closing it reports the first error.
`withErrorScope` in `src/gpu-codec.ts` does this, and turns the error into a
`GpuBackendError`. If the work itself fails, for example because the device was
lost, that becomes a `GpuBackendError` too, with the original error as its `cause`.

A device has one stack of scopes, shared by every call and by any other code using
the device, and closing a scope removes the newest one. If a call waited for its
result before closing its scope, another call could open a scope in the meantime,
and each would close the other's. So the scope opens and closes in one synchronous
step: launching the kernel and `readBytes` issue every command before anything
waits. Nothing else can run in between, so overlapping calls keep their errors
apart, and errors from other GPU work never land in a call's scope.

## How much memory one call takes

At the end of an encode, five image-sized areas exist at once:

| where | what           | freed                                    |
| ----- | -------------- | ---------------------------------------- |
| CPU   | your image     | by you                                   |
| CPU   | packed words   | by the garbage collector                 |
| CPU   | result image   | by you                                   |
| GPU   | output buffer  | when the call ends                       |
| GPU   | staging buffer | straight away, at the end of `readBytes` |

For a 2048x2048 RGBA image each one is 16 MiB, so a call peaks at about 80 MiB.

Where the GPU side physically lives depends on the hardware. On Apple Silicon the
CPU and GPU share the same RAM, but WebGPU still makes you copy through buffers.
On a discrete card, such as an RTX, the GPU buffers live in the card's own memory,
and the upload and the readback cross the PCIe connection between the CPU and
the card.

## When the memory is freed

Every buffer a call creates is destroyed when the call ends, whether it succeeds or
throws; `withCallBuffers` in `src/gpu-codec.ts` takes care of that. The staging buffer
goes even sooner, as soon as `readBytes` has copied the bytes out. `pnpm verify:node`
checks this: it counts the GPU buffers that are alive, and fails if a call leaves
one behind.

What lives on is built once per device, and shared by every codec on it: the TypeGPU
root, and the two compute pipelines. TypeGPU compiles each pipeline the first time it
runs: the first GPU encode on a device compiles the embed kernel, and the first GPU
decode compiles the extract kernel. Later calls reuse them, even from a new codec with
other options, such as another slot stride.

## Decode is the same trip, smaller

Decode makes the same round trip, with three differences:

- **The header is read first, on the CPU.** It's only a handful of bytes, so
  `readPayloadExtent` reads and checks it without the GPU, and learns how long the
  payload is.
- **The image goes into a carrier buffer of its own.** The kernel only reads it, so
  it's bound read-only.
- **Only the payload comes back.** The output and staging buffers are sized to the
  payload, not to the image, so the readback is much smaller.

## Inside the kernel

What happens between the upload and the readback is covered in the other guides:

- how the image is split between workers:
  [gpu-parallelization.md](gpu-parallelization.md)
- which payload bit lands in which carrier bit:
  [gpu-bit-mapping.md](gpu-bit-mapping.md)
- the kernel code, line by line: [gpu-kernels-explained.md](gpu-kernels-explained.md)
