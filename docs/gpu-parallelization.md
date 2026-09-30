# How GPU parallelization works — explained through Celery, Go, and pipes

> Context: design notes for the GPU (TypeGPU) LSB backend in `typegpu-stego`
> (issue #5). Written for someone fluent in CPU threads, Unix pipes, and
> distributed task queues (Celery) but new to GPU programming. Every GPU term —
> _invocation, workgroup, lane_ — is defined the first time it appears, in
> those terms.
>
> Companions: `gpu-bit-mapping.md` (the index arithmetic) and
> `gpu-kernels-explained.md` (a plain-English read of the kernel code).

## Start here: a GPU job is a Celery job

Hold the Celery picture in your head: a producer enqueues a pile of tasks, a
pool of workers each runs the **same task function** with different arguments,
and results land in a result backend you read later. A GPU compute job is
_startlingly_ close to that:

| Celery                                                                      | GPU compute                                                                                                      |
| --------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| Your `@task def work(i): ...` — one function, run many times                | The **shader**: one function. One run of it is called an **invocation** (the GPU's word for "a task execution"). |
| The argument `i` that tells a task which item is "theirs"                   | `global_invocation_id` — the _only_ thing that differs between invocations. It's literally the index.            |
| `for i in range(N): work.delay(i)` — enqueue N tasks                        | **One** `dispatch` call enqueues the whole pile at once.                                                         |
| Workers pull tasks and run them, in any order, concurrently                 | Thousands of tiny cores run invocations, in any order, concurrently.                                             |
| Reading results from the result backend (`AsyncResult.get()`, which blocks) | Copying the GPU's output buffer back to CPU memory (you `await` it — it blocks).                                 |

So the core shift from "CPU threads that each get a slice" is the same shift
Celery already taught you: **you don't hand each worker a slice — you enqueue
one self-contained task per item, and the task figures out which item is its own
from its argument.** On the GPU that argument is `global_invocation_id`.

If it were _exactly_ Celery, that'd be the whole story. It isn't — there are
**three differences**, and those three differences are exactly the concepts that
usually get glossed over.

## Difference 1 — you can only enqueue in fixed-size batches -> this batch is a _workgroup_

In Celery you enqueue exactly N tasks. On a GPU you **cannot** ask for exactly N
invocations. You must pick a batch size B up front, and then ask for a whole
number of batches.

> **A workgroup is just one fixed-size batch of invocations.** Imagine Celery
> forced you to enqueue tasks in groups of 64 — you'd never say "give me 100
> tasks," you'd say "give me 2 groups" and get 128. That group of 64 is a
> workgroup; you choose the 64.

Concretely, if you have 100 words to process and pick a batch size of 64, you
dispatch `ceil(100/64) = 2` workgroups = **128** invocations — 28 more than you
have work for. So, exactly like a Celery task that must guard against a bad or
absent argument, **every shader starts with a bounds check**:

```
fn main(id):
    if id >= word_count:   # invocations 100..127 have nothing to do
        return
    ... real work ...
```

_(A workgroup has one bonus power we won't use: its members can share a little
scratchpad of fast memory and wait for each other at a barrier — think a handful
of goroutines sharing a slice plus a `sync.WaitGroup`. Our tasks are fully
independent, so for us "workgroup" means nothing more than "the batch size and
the reason for the bounds check.")_

## Difference 2 — the workers are handcuffed together -> one worker is a _lane_

This is the big one that has no Celery equivalent, so read it slowly.

Celery workers are independent OS processes. Each runs its own copy of the code
down whatever branch its data leads to — total freedom. **GPU workers do not
have that freedom.** The hardware wires them into small gangs (commonly 32) that
**share a single instruction pointer**: all 32 must be executing the _same line
of the function at the same instant_.

> Picture 32 Celery workers **handcuffed in a row**, with a foreman reading the
> task script aloud one line at a time. Everyone must be on the foreman's
> current line. **One worker in that handcuffed gang is called a lane** — it's
> the GPU's name for a single hardware thread.

Now watch what a branch does to a handcuffed gang. Say the task has:

```
if data % 2 == 0:  A()
else:              B()
```

Some workers hold even data (want `A`), some odd (want `B`). They're handcuffed
— they _can't_ split up. So the foreman reads the `A()` branch while the
odd-data workers **stand frozen**, then reads the `B()` branch while the
even-data workers **stand frozen**. Both branches get walked; each worker only
actually _does_ the branch that's its own. Net effect: a divergent `if` costs
roughly **double**.

Why you care for _our_ code: keep branches few and, where possible, uniform (all
lanes take the same side). Our per-byte embedding logic is almost entirely
arithmetic and bit-masking with no data-dependent branching, so the gangs stay
in lockstep and this cost basically doesn't bite us. **This difference is about
_speed_, not correctness** — it won't change our result, only how fast it runs.

## Difference 3 — the GPU is on the far side of a pipe, and the pipe has a toll

Treat the GPU like a Celery cluster **on another machine**. To give it work you
serialize your data and push it across the boundary (that's the **upload** —
think writing into a Unix pipe). To get results you read them back across the
same boundary and block until they arrive (the **readback** — like
`AsyncResult.get()`).

That crossing has a **fixed cost that doesn't shrink** just because the payload
is tiny — same reason firing a Celery task to add two numbers is absurd: the
broker round-trip dwarfs the work. So for a small image the upload+readback toll
dominates and the **CPU wins outright**. That's the entire justification for our
size threshold: only take the GPU path when the image is big enough that the
parallel work outweighs the pipe toll.

The buffers and copies behind that pipe, and how much memory one call takes, are
drawn out in [gpu-memory.md](gpu-memory.md).

## Now our actual problem, in this model

The task function each worker runs, in Celery-pseudocode:

```
@task
def embed_word(word_index):      # word_index == global_invocation_id
    ...
```

**Data layout.** GPU memory is addressed in 32-bit chunks, so we hand the
carrier image over as an array of `u32` — every **4 bytes packed into one word**
— and we enqueue **one task per word**:

```
carrier bytes:  R0 G0 B0 A0  R1 G1 B1 A1  R2 G2 B2 A2  ...
                +-- word 0 --++-- word 1 --++-- word 2 --+
task:            embed_word(0) embed_word(1) embed_word(2)
```

**The one design decision that makes it correct: each task is the _sole writer_
of its own output word (its 4 bytes).** Here's the bug that decision avoids, in
terms you already fight:

Suppose we naively enqueued **one task per bit-to-embed** instead. With channel
masks like `[3, 0, 0]`, two bits go into the **same red byte** (planes 0 and 1)
— so two tasks target byte `R0`. Each must read-modify-write it:

```
   embed_bit task X        embed_bit task Y         (running concurrently)
   read  R0  = 1010        read  R0  = 1010         <- both read the SAME original
   set plane0 -> 1011      set plane1 -> 1000
   write R0  = 1011        write R0  = 1000         <- last write wins; other bit LOST
```

That's the **lost-update race** — identical to two Celery workers doing
`x = row.get(); x += 1; row.put(x)` on the same row with no lock, or two
goroutines writing the same map key. The CPU-world fix is a lock or atomic; with
_thousands_ of concurrent racers that's a performance catastrophe.

The GPU fix is **structural — partition the data so no two workers ever touch
the same memory.** Every bit destined for bytes `[4k .. 4k+3]` belongs to word
`k`, so we let task `k` perform _all_ of those edits privately in its own local
registers and write the finished word exactly once. Disjoint writes -> nobody
shares state -> no lock needed. It's the Go maxim in hardware form: _don't
synchronize access to shared cells — arrange for each cell to have exactly one
writer._

**The "derive, don't distribute" catch.** The CPU version (`embedBytes`) is a
sequential loop where bit _i_ uses the cursor (`slot`, `pixelByteOffset`) left
behind by bit _i-1_. A Celery task can't do that — it can't rely on the
in-memory state of whatever task happened to run just before it; it must be
**self-contained**, reconstructing everything from its argument. Same here:
`embed_word(k)` has no predecessor to inherit a cursor from, so it computes its
position **purely from `k`**. Instead of "take the next payload bit and hand it
to the next slot" (_distribute_), each task asks "**given the 4 bytes I own,
which payload bits, if any, land in them?**" (_derive_) — the CPU's mapping run
backwards.

Worked example — what `embed_word(0)` computes, default masks `[1,1,1]` (just
the LSB of R, G, B -> 3 slots per pixel), RGBA image, so word 0 = bytes 0-3 =
pixel 0:

```
byte 0 = R0:  global offset 0 -> pixel 0, channel 0 (R) -> embeddable
              R's slot is slot 0 -> payload-bit index = pixel*3 + 0 = 0
              if 0 < totalStreamBits:  set plane 0 of R0 = streamBit(0)
byte 1 = G0:  offset 1 -> pixel 0, channel 1 (G) -> slot 1 -> bit index 1
              set plane 0 of G0 = streamBit(1)
byte 2 = B0:  offset 2 -> pixel 0, channel 2 (B) -> slot 2 -> bit index 2
              set plane 0 of B0 = streamBit(2)
byte 3 = A0:  offset 3 -> channel 3 = ALPHA -> not embeddable -> copy through untouched
--------------------------------------------------------------------------------
reassemble the 4 (maybe-modified) bytes into one u32 -> write output word 0
```

`embed_word(0)` figured out _exactly_ which payload bits touch its bytes **from
the number 0 alone** — no shared counter, no dependency on any other task.
`embed_word(1)` does the identical reasoning for word 1, `embed_word(250000)`
for word 250000, all at once. Any byte whose bit index is `>= totalStreamBits`
(past the payload), and every alpha byte, is simply copied through — that's how
the untouched remainder of the image survives.

Two footnotes worth keeping:

- **Words don't always equal pixels.** With RGBA a word _is_ a pixel (4 bytes).
  With RGB (3 bytes/pixel) word 0 is `R0 G0 B0 R1` — it straddles two pixels.
  See the refinement below for how the final design handles that.
- **`embed_word` is a pure function of `(carrier, stream, plan, k)`** — no task
  reads another's output. That purity is the license to fan it out across
  thousands of cores. It's the same property that makes a Celery task safely
  retryable and parallelizable.

## One refinement: the unit is a block, not a single word

The "one task per word" model above is the right mental picture, but the shipped
kernel enlarges the unit slightly. A task owns a **block**: a small whole number
of consecutive words.

- **RGBA** — 1 word, 1 pixel. Identical to the picture above.
- **RGB** — 3 words, 4 pixels (12 bytes).

The reason is _not_ race-avoidance — single-word tasks are already race-free,
since each byte lives in exactly one word and each word would have exactly one
owner. The reason is arithmetic. To handle byte 3 of an RGB image, a task must
know it is pixel 1's red channel, which means computing `byte / carrierChannels`
— and TypeGPU compiles integer division on `u32` as **`f32` division**, exact
only up to 2^24. On a large carrier that silently produces wrong bytes. Sizing
blocks to `lcm(carrierChannels, 4)` makes a block's first pixel a plain multiple
of the task index, so the division disappears.

`gpu-bit-mapping.md` covers this in full, including why the two constraints
(whole words, whole pixels) are separate things.

## Grid-stride: why workers are not one-per-block

There is a ceiling on how many workers a single dispatch may ask for. WebGPU caps
each dimension at `maxComputeWorkgroupsPerDimension`, whose spec-mandated default
is **65,535** — and `requestDevice()` with no `requiredLimits` grants exactly the
spec defaults, not whatever the adapter could manage.

That bites hard, because for RGBA a block is one pixel:

```
workgroups = ceil(pixelCount / 64)      ->  ceiling of 65,535 * 64 = 4,194,240 pixels
```

2048x2048 is 4,194,304 pixels — over by one workgroup. A 4K RGBA carrier asks for
129,600, nearly twice the limit. The dispatch is rejected outright, so the GPU path
would fail on exactly the images it exists to accelerate.

Note this is **not** an overflow. Nothing wraps; 129,600 is an ordinary number. It
is an API limit — a doorway too narrow, not a number that broke. (The 65,535 is
`2^16 - 1`, a fossil of hardware command encoding, so the power-of-two smell is
real, but it is imposed rather than arithmetic.)

### The fix: a fixed pool that loops

Rather than one worker per block, launch a **fixed, clamped** number of workers and
have each loop over blocks, advancing by the size of the whole grid:

```
totalWorkerCount = numWorkgroups.x * WORKGROUP_SIZE      // the whole grid

for (blockIndex = gid.x; blockIndex < blockCount; blockIndex += totalWorkerCount) {
    ... the previous body, unchanged ...
}
```

It is the same move you would make on a CPU: you would not spawn one thread per
pixel to blur a 4K image, you would spawn a handful and have each walk a share.
Worker count is now decoupled from problem size — ten blocks or ten billion, the
same grid is launched and the loop simply runs more times.

With ten blocks and three workers:

```
worker 0:  blocks 0 -> 3 -> 6 -> 9
worker 1:  blocks 1 -> 4 -> 7
worker 2:  blocks 2 -> 5 -> 8
```

Drawn out, with worker 1's share highlighted and the passes of the loop
bracketed:

![Grid-stride: ten blocks shared by three workers](images/gpu-grid-stride.svg)

### Why stride, and not contiguous chunks

Handing each worker a contiguous slice (worker 0 takes 0-3, worker 1 takes 4-6)
partitions the work just as correctly. The difference is what the workers touch **at
the same instant**, since they advance in lockstep:

```
CHUNKED       step 1:  w0 -> block 0,  w1 -> block 4,  w2 -> block 8
                       \___ three scattered addresses ___/

GRID-STRIDE   step 1:  w0 -> block 0,  w1 -> block 1,  w2 -> block 2
                       \______ adjacent, one run ______/
              step 2:  w0 -> block 3,  w1 -> block 4,  w2 -> block 5
                       \_________ adjacent again ______/
```

Striding keeps the workers shoulder to shoulder in memory at every step, so their
reads coalesce into few wide transactions. That is the same coalescing property the
embed kernel already had when it was one-worker-per-block; chunking would have
thrown it away.

### The sole-writer guarantee is untouched

This matters, because sole ownership of output is the backbone of the no-atomics
design. Worker `w` handles exactly the blocks where `blockIndex = w (mod
totalWorkerCount)` — a clean partition with no overlaps and no gaps, so every output
word still has exactly one writer. The partition simply happens by remainder now
instead of by identity.

Two incidental benefits: fewer, longer-lived workers mean less launch overhead, and
each worker doing more work amortises the fixed per-dispatch cost — which is the
right direction, since the host-side upload and readback currently dominate this
path.

## Is extraction parallel too?

Yes — equally so, though the cursor in the extract kernel makes it look
sequential at first glance:

```ts
slot = slot + 1;
if (slot >= slotsPerPixel) {
  slot = 0;
  globalPixelIndex++;
}
```

That running state is **local to one task**. Every task computes its own start
from its own index — `startPixel + blockIndex * pixelsPerBlock` — and no task
reads, waits for, or depends on another. It is the same self-contained Celery
task as before; the cursor is just an optimisation _inside_ a block, avoiding a
per-bit division. Sequential within a task, fully parallel across them.

### What each task is handed: the flip

Embedding and extraction partition _different things_, and this is the clearest
way to hold the difference:

- An **embed** task is handed a chunk of the **carrier** and works out what
  belongs in it.
- An **extract** task is handed a chunk of the **output payload** and goes and
  finds the carrier bits that produce it.

Input territory versus output territory. Both still derive everything from
`blockIndex`; neither ever coordinates.

```
OUTPUT (payload) — each task owns a contiguous chunk, and is its only writer
   task 0            task 1            task 2
  bytes 0-11        bytes 12-23       bytes 24-35
      ^                 ^                 ^
      |                 |                 |
  pixels 18-49      pixels 50-81      pixels 82-113
CARRIER — each task reads a contiguous run of pixels
```

(RGBA, default masks: 32 pixels yield 96 bits = 12 payload bytes.
`startPixel` is 18 rather than 0 because the FULL header's 7 bytes were already
decoded on the CPU.)

Two details this picture is easy to misread:

- **The pixel run is computed, not searched.** A task does not scan for the
  pixels it needs; it evaluates `startPixel + blockIndex * pixelsPerBlock` once
  and then walks forward. The run is contiguous.
- **It consumes bit-planes, not whole pixels.** Within that run it touches only
  the `(channel, plane)` pairs the mask selects — with `[1, 1, 1]` that is the
  least-significant bit of R, G and B, ignoring the other 21 bits of every pixel,
  alpha included.

### Only writes need to be disjoint

Worth stating plainly, because every discussion of the race above is about
ownership and it is easy to over-generalise: **reads are unrestricted.** Any
number of tasks may read the same carrier byte at the same instant with no hazard
at all — nothing is being modified, so there is nothing to race over. The rule is
one writer per location, not one accessor per location.

That is what makes the extract kernel's scattered reads a non-issue for
correctness (they cost throughput, not safety), and it is why the whole design
only ever talks about sole ownership of _output_.

|             | partitions by         | reads           | writes        |
| ----------- | --------------------- | --------------- | ------------- |
| **embed**   | carrier territory     | its own block   | its own block |
| **extract** | **payload** territory | a run of pixels | its own chunk |

### The granularity does differ

For 1920x1080 RGBA with default masks (`slotsPerPixel = 3`) and a full payload:

|                      | embed            | extract             |
| -------------------- | ---------------- | ------------------- |
| block                | 1 word / 1 pixel | 3 words / 32 pixels |
| tasks enqueued       | **2,073,600**    | **64,800**          |
| sequential work each | ~3 bits          | **96 bits**         |

Roughly **32x fewer tasks, each doing 32x more**. Total work is comparable; the
available concurrency is not. Two causes: extraction is sized by _payload_ rather
than carrier (with default masks the payload is at most 3/8 of the pixel count),
and its blocks must span enough pixels to fill whole 32-bit output words.

64,800 is still far more than enough to saturate a GPU, so this is a difference
in shape rather than a problem.

### One property that falls out for free

Because every block starts at the _same_ `startSlot`, at inner-loop iteration
_k_ every lane holds the identical `slot` value. So:

- The rollover `if` is **lane-uniform** — all lanes branch the same way, so the
  handcuffed-gang penalty described above never applies to it.
- `plan[2 * slot]` resolves to the same address across all lanes, which the
  hardware broadcasts instead of issuing separately.

Neither was designed for; both fall out of the block alignment.

### One likely weakness

Adjacent extract tasks read carrier words **32 apart**
(`pixelsPerBlock * carrierChannels / 4`), whereas adjacent embed tasks read
adjacent words. Strided reads coalesce worse than contiguous ones, so extraction
should be expected to be the more memory-bound of the two.

That is an expectation, not a measurement — at the time of writing no dispatch
has run on real hardware. If a benchmark later shows extraction lagging, this
stride is the first place to look, and the fix would be restructuring so that
consecutive tasks handle consecutive pixels rather than consecutive output words.

## Recap in one breath

One task function (the shader), enqueued once per block via a dispatch; each task
derives its slice from its index like a self-contained Celery task; each owns a
disjoint block of whole output words so writes never collide (no locks); blocks
are sized so pixels and words line up, which keeps the index maths division-free;
workers run handcuffed in gangs of ~32 lanes so we keep branches uniform; and the
GPU sits across a pipe whose fixed toll is why tiny images stay on the CPU.
