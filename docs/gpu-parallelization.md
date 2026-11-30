# How the GPU work is split

> Design notes for the GPU backend: how the kernels spread the work over many
> parallel workers without locks. [gpu-bit-mapping.md](gpu-bit-mapping.md) covers the
> index arithmetic, and [gpu-kernels-explained.md](gpu-kernels-explained.md) the
> kernel code. Terms are defined in the [glossary](README.md#glossary).

## In short

A kernel is one function that runs once per worker. Each worker works out its share
of the image from its index alone and is the only one that writes that share, so
workers never need locks. Shares are sized so the arithmetic needs no division. A
fixed pool of workers loops over the shares, so an image of any size fits in one
launch. Small images stay on the CPU, because copying data to the GPU and back has a
fixed cost.

## The execution model

A kernel runs many times in parallel. Each run, a worker (WebGPU calls it an
invocation), gets an index, `global_invocation_id`, and nothing else that differs
between workers, so it has to work out its part of the job from that index. In Celery
terms, the kernel is the task function, the index is its argument, and one dispatch
enqueues all the tasks at once.

Three things work differently from a task queue:

- **Workers start in batches.** A batch is a workgroup; ours hold 64
  (`WORKGROUP_SIZE`). A dispatch asks for a whole number of workgroups, so the last
  one may have workers with nothing to do, and the kernels check their bounds.
- **Workers run in lockstep.** The hardware runs small groups of workers, often 32,
  on one instruction stream; each worker in a group is a lane. If lanes take different
  sides of an `if`, the group runs both sides. Our kernels are mostly arithmetic with
  few data-dependent branches, so this costs little. It affects speed, never results.
- **The GPU has its own memory.** Each call copies data in and the result back, at a
  fixed cost. For small images that cost outweighs the speedup, so images under
  `minGpuBytes` stay on the CPU. [gpu-memory.md](gpu-memory.md) shows the copies.

## Splitting the embed work

Each worker owns part of the output and is the only one that writes it. The output
starts as a copy of the image, and the work is setting the stream's bits in it. A
worker takes a run of stream bits, a block, whose slots lie in whole words that no
other block reaches. With RGBA, the default masks and a slot stride of 1, a block is 3
bits: one pixel, which is exactly one 32-bit word. The worker sets the bits that
belong in its pixel, and no other worker touches that word.

A finer split, one worker per payload bit, would break. With masks such as `[3, 0, 0]`,
two bits go into the same red byte. Two workers would each read that byte, set their
own bit and write it back, and the second write would erase the first. Giving each
word to exactly one worker rules this out without locks or atomics.

Each worker also needs to know where its block starts, without asking any other
worker. It computes that from its index, with the formulas in
[gpu-bit-mapping.md](gpu-bit-mapping.md). With RGB, pixels don't fit evenly into
words, so a block spans 4 pixels instead, which is 3 words. With a slot stride, a
block's bits spread over more pixels: with the default masks and a slot stride of 7,
3 bits span 7 RGBA pixels, which is 7 words. The same guide explains why.

## The grid-stride loop

By default, WebGPU allows at most 65,535 workgroups per dimension in one dispatch, and
`requestDevice()` without extra limits gets exactly that. At 64 workers per workgroup
and one block per RGBA pixel, that covers 4,194,240 pixels. A 2048x2048 image has
4,194,304, just over the limit, and a 4K image has about twice as many. One worker per
block would fail on exactly the images the GPU is for.

So the kernels launch no more workers than the limit allows, and each worker loops.
Worker _w_ handles block _w_, then block _w_ + `totalWorkerCount`, and so on, until
the blocks run out:

```
totalWorkerCount = numWorkgroups.x * WORKGROUP_SIZE

for (blockIndex = gid.x; blockIndex < blockCount; blockIndex += totalWorkerCount) {
    ... one block ...
}
```

![Grid-stride: ten blocks shared by three workers](images/gpu-grid-stride.svg)

`workgroupCountFor` reads the limit from the device, so an adapter that allows more
workgroups gets more workers.

Striding, rather than giving each worker one long run of blocks, keeps neighboring
workers on neighboring blocks at every step, so their memory reads combine into a few
wide reads. Each block still has exactly one worker, so no locks are needed.

## Extraction is parallel too

The extract kernel keeps a running cursor, which looks sequential. But each worker
starts its own cursor from its own index and never shares it, so the work is just as
parallel. What changes is what a worker owns. An embed worker owns part of the image
and works out which payload bits go into it. An extract worker owns part of the
payload and reads the carrier bits that make it up.

![Each extract worker writes 12 payload bytes and reads its own run of 32 pixels](images/decode-blocks.svg)

Only writes need to be separate. Any number of workers can read the same carrier byte
at the same time, because nothing changes it.

|               | embed             | extract               |
| ------------- | ----------------- | --------------------- |
| a worker owns | part of the image | part of the payload   |
| it reads      | its own words     | a run of pixels       |
| it writes     | its own words     | its own payload words |

The two kernels also differ in scale. For a 1920x1080 RGBA image with the default
masks and a full payload, embed has 2,073,600 blocks of one pixel each, while extract
has 64,800 blocks of 32 pixels: 32 times fewer workers, each doing 32 times more work.
That's still plenty to keep a GPU busy. Embed only has blocks for the stream's bits,
so a short payload takes few workers, whatever the image's size or the slot stride.

Three more details:

- Every extract block starts at the same slot, so at each step all lanes take the same
  side of the cursor's rollover branch, and their plan lookups read the same address,
  which the hardware fetches once for all of them.
- Neighboring extract workers read carrier words 32 apart, while neighboring embed
  workers read adjacent words. Spread-out reads combine less well, so extraction is
  likely the more memory-bound kernel. The benchmark times whole calls, so it can't
  confirm this; if extraction ever lags, this is the first place to look.
- A slot stride spreads both kernels' reads further apart, since each block's bits
  span more pixels. It also spreads a block's own bits: with a slot stride of at least
  `slotsPerPixel`, each bit lands in a different pixel.
