# Reading the GPU kernels, in plain English

> Context: design notes for the GPU (TypeGPU) LSB backend in `typegpu-stego`
> (issue #5). This is a guided read of the two compute kernels in
> `src/lsb-gpu.ts`. Its companions cover the other two questions:
>
> - `gpu-parallelization.md` — _why_ the work is parallel at all, and how workers
>   are scheduled (invocations, workgroups, lanes).
> - `gpu-bit-mapping.md` — the _index arithmetic_: the formulas, why they avoid
>   division, and worked examples.
>
> Snippets below use the real identifiers but elide the `gpuData.u32(...)` casts
> that appear in the source, which exist only to keep every value unsigned.

## The buffers, briefly

Both kernels see the same shape of bound memory. Nothing is passed as an
argument; the buffers are module-scope globals every worker reads directly.

| buffer    | access     | contents                                                          |
| --------- | ---------- | ----------------------------------------------------------------- |
| `carrier` | read-only  | the image, packed into 32-bit words                               |
| `stream`  | read-only  | the framed payload (embed kernel only)                            |
| `plan`    | read-only  | the flattened slot table, `[channel, plane, channel, plane, ...]` |
| `output`  | read-write | the result — a copy of the image (embed) or the payload (extract) |
| `params`  | uniform    | precomputed scalars                                               |

---

# The embed kernel

**In one sentence: for each byte I own, work out which payload bits belong in
it, set those bits, and write it back.**

Both kernels wrap everything below in a **grid-stride loop** — the worker count is
clamped to the device's dispatch limit and each worker loops over blocks, advancing
by the size of the whole grid. Everything that follows describes one iteration of
that loop, i.e. one block. See `gpu-parallelization.md` for why.

## Step 0 — copy my block through

```ts
for (localWordIndex = 0 .. wordsPerBlock) {
  const globalWordIndex = blockFirstWordIndex + localWordIndex;
  if (globalWordIndex < params.numWords) {
    output[globalWordIndex] = carrier[globalWordIndex];
  }
}
```

Before touching anything, the worker copies its own words from the carrier into
the output. This is what makes everything the kernel _doesn't_ write come out
byte-exact: alpha bytes, and every byte past the end of the payload. The rest of
the kernel then edits this copy in place.

## The three loops

```ts
for (localPixelIndex = 0 .. pixelsPerBlock)      // each pixel in my block
  for (channel = 0 .. EMBEDDABLE_CHANNELS)       // its R, then G, then B
    for (slot = 0 .. slotsPerPixel)              // each payload bit that belongs there
```

The middle loop is where **alpha protection happens** — and note it is not a
check. The loop simply stops at 3, so alpha is never visited. There is no
"if alpha, skip"; there is nowhere in the code that reaches it.

## Walking it

**"Where is this byte, relative to my block?"**

```ts
const localByteIndex = localPixelIndex * params.carrierChannels + channel;
```

Pixel _n_ begins `n * carrierChannels` bytes into the block; adding `channel`
picks R, G or B inside it. Note it multiplies by `carrierChannels` (3 or 4 — the
_stride_), not by `EMBEDDABLE_CHANNELS` (always 3 — the _loop bound_). Those two
being different numbers is what makes RGB and RGBA both work here.

**"And where is it in the whole image?"**

```ts
const globalByteIndex = blockFirstWordIndex * BYTES_PER_WORD + localByteIndex;
if (globalByteIndex >= params.totalBytes) continue;
```

Block origin, converted from words to bytes, plus the offset within the block.
The guard handles the **tail**: the block count is rounded up, so the final block
can reach past the end of the image. Those phantom bytes are skipped.

**"Which 32-bit word holds it, and is that word real?"**

```ts
const globalWordIndex = blockFirstWordIndex + (localByteIndex >> 2);
if (globalWordIndex >= params.numWords) continue;
```

`>> 2` is "divide by 4" — how many whole words into the block this byte sits.

**"Read the byte's current value."**

```ts
let byte = byteOfWord(output[globalWordIndex], localByteIndex & 3);
```

Reading from **`output`**, not `carrier` — step 0 already copied the carrier
across, so this is the worker's own copy. `& 3` is "modulo 4": which of the
word's four bytes this is.

**"Which payload bits belong in this byte?"**

```ts
for (slot = 0 .. slotsPerPixel) {
  if (plan[2 * slot] !== channel) continue;          // not my channel — skip
  const streamBitIndex = globalPixelIndex * params.slotsPerPixel + slot;
  if (streamBitIndex >= params.totalBits) continue;  // payload exhausted
```

`plan` is a flat list, so the worker scans every slot and takes only those aimed
at the channel it is on. `streamBitIndex` is the inverse formula — the one that
makes this design work without division (see `gpu-bit-mapping.md`).

That second guard is how the **untouched remainder of the image survives**: past
the end of the payload the kernel simply does not write, so the original bit
stays.

**"Fetch that payload bit and set it."**

```ts
const streamByteIndex = streamBitIndex >> 3; // /8:  which payload byte
const streamByte = byteOfWord(
  stream[streamByteIndex >> 2], // /4:  which word
  streamByteIndex & 3,
); // %4:  which byte in it
byte = setBitPlane(byte, plan[2 * slot + 1], bitOfByte(streamByte, streamBitIndex & 7));
```

Two hops, because the payload is _also_ packed into 32-bit words. `setBitPlane`
then writes that single bit into the bit-plane the plan specifies, leaving the
other seven alone.

**"Put the finished byte back."**

```ts
output[globalWordIndex] = withByte(output[globalWordIndex], localByteIndex & 3, byte);
```

## Worked trace — RGBA, masks `[1, 2, 3]`, block 2

`slotsPerPixel = 4`, `plan = [0,0, 1,1, 2,0, 2,1]`. Block 2 is pixel 2, word 2.

| channel | localByteIndex | byte | slots that match                | streamBitIndex -> plane              |
| ------- | -------------- | ---- | ------------------------------- | ------------------------------------ |
| 0 (R)   | 0              | R2   | slot 0                          | bit 8 -> plane 0                     |
| 1 (G)   | 1              | G2   | slot 1                          | bit 9 -> plane 1                     |
| 2 (B)   | 2              | B2   | slots 2 **and** 3               | bit 10 -> plane 0, bit 11 -> plane 1 |
| —       | —              | A2   | loop ended at 2 — never touched | —                                    |

## Two subtleties

**Blue gets two bits.** With mask `3` on blue, slots 2 and 3 both target it. Both
modify the **same local `byte` variable**, and only once the slot loop finishes
is that byte written back — one write, not two.

That accumulate-locally-then-write-once shape is deliberate. Two separate
read-modify-write cycles against the same byte would let the second silently
discard the first: the classic lost-update race. Holding the byte in a register
until it is fully assembled makes that impossible.

**Reading from `output` rather than `carrier`** is what makes the
read-modify-write safe. It is the block's private copy, and no other worker can
touch those words.

---

# The extract kernel

## The reversal

- **Embed** asks: _which payload bits land in my carrier bytes?_ — and writes
  into a copy of the image.
- **Extract** asks: _which carrier bits make up my payload bytes?_ — and writes
  into the payload buffer.

Note what a worker owns has changed. In embed it owned a block of **image**
words; in extract it owns a block of **payload output** words. Same sole-writer
principle, different buffer.

Put another way, the two kernels partition different things: an embed worker is
handed a chunk of the _carrier_ and works out what belongs in it, while an
extract worker is handed a chunk of the _output_ and goes and finds the carrier
bits that produce it. `gpu-parallelization.md` draws that out, along with why
only writes — never reads — need to be disjoint.

## The three loops

```ts
for (localWordIndex = 0 .. wordsPerBlock)   // each output word I owe
  for (subByteIndex = 0 .. 4)               // its 4 bytes
    for (bitInByte = 0 .. 8)                // each byte's 8 bits
```

32 bits per word, assembled from the inside out: bits into a byte, bytes into a
word.

## The key difference: a cursor, not a formula

This is where extract genuinely diverges from embed.

Embed computed each bit's position independently:
`streamBitIndex = globalPixelIndex * slotsPerPixel + slot`. Every byte stood
alone.

Extract cannot do that. It produces output bits **in order**, and consecutive
output bits come from consecutive _slots_ — which run out within a pixel and roll
into the next. Jumping straight to "which pixel holds output bit _n_" would need
`floor(n / slotsPerPixel)`: division by a runtime non-power-of-two, exactly the
`f32` trap described in `gpu-bit-mapping.md`. So it keeps a running position and
advances it:

```ts
let globalPixelIndex = params.startPixel + blockIndex * params.pixelsPerBlock;
let slot = params.startSlot;
...
slot = slot + 1;
if (slot >= params.slotsPerPixel) {     // this pixel is used up
  slot = 0;
  globalPixelIndex = globalPixelIndex + 1;
}
```

Compute the start once, then only ever `+1`. This is the same cursor the CPU's
`extractBytes` walks.

The cursor is local to a single worker and never crosses workers, so extraction
is just as parallel as embedding — at a coarser granularity.
`gpu-parallelization.md` compares the two, with task counts.

## Where the cursor starts

Decoding does not begin at the image's first bit — it begins **after the framing
header**, which the CPU has already read and validated. So the host computes:

```
startPixel = floor(startByte * 8 / slotsPerPixel)
startSlot  = (startByte * 8) mod slotsPerPixel
```

That is the single genuine division in the whole decode, done in JavaScript where
it is exact, then handed to the shader as a uniform.

## Walking the inner loop

```ts
const channel = plan[2 * slot]; // what does this slot mean?
const plane = plan[2 * slot + 1];
```

```ts
const carrierByteIndex = globalPixelIndex * params.carrierChannels + channel;
const carrierByte = byteOfWord(carrier[carrierByteIndex >> 2], carrierByteIndex & 3);
```

Find that channel's byte in the image, then fetch it — two hops, because the
image is packed into 32-bit words.

```ts
byte = byte | (((carrierByte >> plane) & 1) << (7 - bitInByte));
```

Pull out the single bit sitting at that plane and drop it into the output byte
**most-significant first**, mirroring the order embed wrote them.

```ts
word = withByte(word, subByteIndex, byte);        // byte done -> slot it into the word
...
if (globalWordIndex < params.numWords) {
  output[globalWordIndex] = word;                 // word done -> one write
}
```

## Worked trace — RGBA, default masks, FULL framing

`slotsPerPixel = 3` (the least-significant bit of R, G and B). The FULL header is
7 bytes, so `startByte = 7` and `startBit = 56`:

```
startPixel = floor(56 / 3) = 18        startSlot = 56 mod 3 = 2
```

Worker 0 begins at **pixel 18, slot 2** and harvests payload byte 0:

| output bit | pixel | slot | reads                       |
| ---------- | ----- | ---- | --------------------------- |
| 0 (MSB)    | 18    | 2    | B of pixel 18               |
| 1          | 19    | 0    | R of pixel 19 — rolled over |
| 2          | 19    | 1    | G of pixel 19               |
| 3          | 19    | 2    | B of pixel 19               |
| 4          | 20    | 0    | R of pixel 20 — rolled      |
| 5          | 20    | 1    | G of pixel 20               |
| 6          | 20    | 2    | B of pixel 20               |
| 7 (LSB)    | 21    | 0    | R of pixel 21 — rolled      |

One payload byte, harvested from four different pixels. That scattering is why
the cursor exists.

## Two subtleties

**Every block starts at the same slot.** Worker 1 begins at pixel `18 + 32 = 50`,
slot **2** — the identical slot to worker 0. That is not luck: `pixelsPerBlock` comes from
`lcm(slotsPerPixel, 32)` precisely so that a block's pixels yield a
whole number of 32-bit output words. Here 32 pixels x 3 slots = 96 bits = exactly
3 words, so the slot alignment repeats perfectly and each worker finds its start
by multiplication alone.

**Extract needs no end-of-data bound** — which is why `DecodeParams` has no
`totalBits`. The host sizes the output buffer and slices the readback to the exact
payload length, so any garbage bits in the final word are discarded. Embed needs
`totalBits` because it is writing into a real image and must stop; extract is
writing into a scratch buffer it owns entirely.

---

# The two kernels side by side

|                            | embed                                        | extract                                              |
| -------------------------- | -------------------------------------------- | ---------------------------------------------------- |
| question asked             | which payload bits land in my carrier bytes? | which carrier bits make up my payload bytes?         |
| worker owns                | a block of **image** words                   | a block of **payload** words                         |
| position found by          | a formula, recomputed per byte               | a **cursor**, advanced one slot at a time            |
| block sized by             | `lcm(carrierChannels, 4)` **bytes**          | `lcm(slotsPerPixel, 32)` **bits**                    |
| starts at                  | the image's first byte                       | after the framing header (`startPixel`, `startSlot`) |
| needs an end bound         | yes (`totalBits`, `totalBytes`)              | no — the host slices the readback                    |
| copies input through first | yes, so alpha and the tail survive           | no, every output bit is written                      |
| alpha                      | never visited (channel loop stops at 3)      | never read (no slot targets it)                      |
| header handled             | added on the host before dispatch            | read and validated on the CPU beforehand             |
