# How a GPU worker knows which payload bits to embed

> Context: design notes for the GPU (TypeGPU) LSB backend in `typegpu-stego`
> (issue #5). Companion to `gpu-parallelization.md`, which covers the execution
> model (invocations, workgroups, lanes). This document covers the **index
> arithmetic**: given one worker's index, exactly which payload bits land in
> which carrier bytes, and why every formula avoids division.
>
> Names in code formatting are the **actual identifiers in `src/lsb-gpu.ts`**, so
> the formulas can be read straight against the code. Shared GPU constants, such
> as `BYTES_PER_WORD`, are defined in `src/gpu-codec.ts`.
>
> Companion: `gpu-kernels-explained.md` walks the kernel code itself in plain
> English, using these same formulas.

## The mental model, confirmed

The model this document formalises:

> Each worker is assigned a word (or several words) from the carrier image so
> that no two workers collide. That worker works out for itself which payload
> bits belong in its words. The buffers are shared, so every worker reads the
> same carrier and payload directly from memory. The result is many workers
> running in parallel without disturbing each other.

That is correct. Four refinements:

**1. Workers never write to the carrier — it is bound read-only.** Each worker
owns a disjoint block of **output** words. That is where race-freedom actually
comes from, and it is also what guarantees the caller's image is never mutated:
at the hardware level, the input is not writable.

| buffer    | access         | contents                                     |
| --------- | -------------- | -------------------------------------------- |
| `carrier` | **read-only**  | the original image, packed into 32-bit words |
| `stream`  | read-only      | the framed payload (header + payload bytes)  |
| `plan`    | read-only      | the flattened slot table (see below)         |
| `output`  | **read-write** | the result                                   |
| `params`  | uniform        | the precomputed scalars                      |

**2. The unit of work is a _block_, not always a single word,** because with RGB
a pixel straddles word boundaries.

**3. "One core per word" is figurative.** There are far more workers than
physical lanes; the GPU schedules them in batches. What matters is that they run
concurrently in unspecified order.

**4. Nothing is "allocated" to a worker.** No scheduler hands out ranges — each
worker computes its own range from its index. That is why zero coordination is
needed.

## The quantities involved

Rather than a table of symbols to memorise, here is each quantity, by its real
name, and what it physically is.

**`slotsPerPixel`** — how many payload bits one pixel can carry. A **slot** is
one place a single payload bit can live: a (channel, bit-plane) pair. Channel
masks `[1, 2, 3]` produce four slots per pixel — R/bit0, G/bit1, B/bit0, B/bit1
— so `slotsPerPixel` is 4. The default masks `[1, 1, 1]` give three slots
(the least-significant bit of R, of G, and of B), so `slotsPerPixel` is 3.

**`plan`** — the slot table, flattened for the GPU as
`[channel0, plane0, channel1, plane1, ...]`. Slot `slot`'s channel is at index
`2 * slot`, and its bit-plane at `2 * slot + 1`. This is the same plan the CPU
codec builds, uploaded verbatim.

**`carrierChannels`** — bytes per pixel: 3 for RGB, 4 for RGBA. Note this is
_not_ the same as the number of channels we embed into, which is
`EMBEDDABLE_CHANNELS` (currently 3, R/G/B only). Keeping the two separate is
what lets alpha be skipped without special-casing.

**`BYTES_PER_WORD`** — always 4. A word is 32 bits of GPU memory, imposed by
hardware; it never changes to match the pixel format.

**`wordsPerBlock` / `pixelsPerBlock`** — the size of one worker's block, in words
and in pixels. Computed on the host.

**`blockIndex`** — which block a worker is on. It starts at the worker's own index
(`input.gid.x`) and, on each pass of the grid-stride loop, advances by the total
number of workers (see `gpu-parallelization.md`).

**`totalBits`** — how many bits the framed stream actually contains. Any slot
whose bit index reaches this is past the payload and keeps its carrier bit.

**`streamBitIndex`** — position of one payload bit within the framed stream,
counting from bit 0 of byte 0. This is the quantity the whole document is about.

> **Naming convention.** Throughout the code and this document, a name ending in
> `Index` holds a **position**; a bare noun holds a **value**. Where the same
> unit exists in two frames of reference, `local...` is relative to the worker's
> block and `global...` is absolute within the image or buffer. So
> `globalByteIndex` is an offset into the image, while `byte` is the 0-255 value
> living at that offset — and `globalWordIndex` versus `word` likewise.

## The two master formulas

Everything reduces to this pair. The CPU codec walks it **forward**; the GPU
kernel runs it **backward**:

```
FORWARD  (CPU, sequential)
    streamBitIndex  ->  globalPixelIndex = floor(streamBitIndex / slotsPerPixel)
                        slot             = streamBitIndex mod slotsPerPixel

INVERSE  (GPU, parallel)
    globalPixelIndex, slot  ->  streamBitIndex = globalPixelIndex * slotsPerPixel + slot
```

They are exact inverses: if `streamBitIndex = globalPixelIndex * slotsPerPixel + slot` with
`0 <= slot < slotsPerPixel`, then dividing recovers exactly that `globalPixelIndex`
and that `slot`.

**Note what the inverse costs: one multiply and one add. No division.** That is
why the GPU version is exact. The forward direction needs a division, and
TypeGPU compiles `/` on `u32` through a float-restricted signature — i.e. as
`f32` division, exact only up to 2^24 — which silently corrupts exactly the
large carriers the GPU exists for.

## Seeing both sides at once

The clearest way to hold this is two rulers over the same data: the **carrier**,
measured in words and pixels, and the **stream**, measured in bits.

RGBA with default masks `[1, 1, 1]`, so `slotsPerPixel = 3` and
`carrierChannels = 4`:

```
CARRIER SIDE — where bits are stored

  byte index:      0      1      2      3   |   4      5      6      7
  contents:       R0     G0     B0     A0   |  R1     G1     B1     A1
  words:        |......... word 0 .........|......... word 1 .........|
  pixels:       |........ pixel 0 .........|........ pixel 1 .........|
  slots:        slot 0 slot 1 slot 2   --   | slot 0 slot 1 slot 2   --
                   ^      ^      ^          |    ^      ^      ^
                   |      |      |          |    |      |      |
  streamBitIndex:  0      1      2          |    3      4      5

                  streamBitIndex = globalPixelIndex * slotsPerPixel + slot
                  pixel 1, slot 0  ->  1 * 3 + 0  =  3   (matches above)


STREAM SIDE — where those bits come from

  stream byte 0:   1  0  1  1  0  0  1  0     <- an example payload byte
  bit position:    7  6  5  4  3  2  1  0     (most-significant bit first)
  streamBitIndex:  0  1  2  3  4  5  6  7
                   |  |  |  |  |  |
                   |  |  |  +--+--+---> land in pixel 1 (slots 0,1,2)
                   +--+--+-------------> land in pixel 0 (slots 0,1,2)
```

Two things to read off this. First, alpha has **no slot** — the channel loop
stops before it, so byte 3 is copied through untouched. Second, the stream is
consumed most-significant-bit-first within each byte, which is why `bitOfByte`
shifts by `7 - bitFromMsb` rather than by `bitFromMsb`.

Here is what that does to real bits, for an example pixel 0. A real stream starts
with the FULL header, whose first byte is the `S` of the `ST` marker, `0x53`. Its
first three bits, 0, 1 and 0, go into the lowest bit of R0, G0 and B0:

![One RGBA pixel before and after encoding](images/gpu-pixel-bits.svg)

Red's lowest bit changes from 1 to 0 and green's from 0 to 1. Blue's is already
0, so it stays, and alpha is never visited. No channel moves by more than 1 out
of 255.

For RGB the carrier ruler shifts, because a pixel is 3 bytes while a word is
still 4:

```
  byte index:    0    1    2    3    4    5    6    7    8    9   10   11
  contents:     R0   G0   B0   R1   G1   B1   R2   G2   B2   R3   G3   B3
  words:      |...... word 0 .....|..... word 1 ......|..... word 2 ......|
  pixels:     |... pixel 0 ...|... pixel 1 ...|... pixel 2 ...|. pixel 3 .|
  slots:       s0   s1   s2   s0   s1   s2   s0   s1   s2   s0   s1   s2
  streamBit:    0    1    2    3    4    5    6    7    8    9   10   11

              pixel 1 occupies bytes 3,4,5 — which straddle words 0 and 1
```

The slot and stream-bit rulers stay perfectly regular; only the _word_ ruler
falls out of step. That misalignment is the entire reason blocks exist.

## The full chain, explicitly

### Block sizing (computed on the host, in JavaScript)

These are the only real divisions anywhere in the algorithm, and they are done
where integer arithmetic is exact.

```
EMBED — two rulers measured in BYTES (a word is 4, a pixel is carrierChannels)

bytesPerBlock  = lcm(carrierChannels, BYTES_PER_WORD)
wordsPerBlock  = bytesPerBlock / BYTES_PER_WORD
pixelsPerBlock = bytesPerBlock / carrierChannels

  RGBA:  lcm(4, 4) = 4 bytes    wordsPerBlock = 1   pixelsPerBlock = 1
  RGB:   lcm(3, 4) = 12 bytes   wordsPerBlock = 3   pixelsPerBlock = 4


EXTRACT — the same idea, two rulers measured in BITS
          (an output word is 32, a pixel yields slotsPerPixel)

bitsPerBlock   = lcm(slotsPerPixel, BITS_PER_WORD)
wordsPerBlock  = bitsPerBlock / BITS_PER_WORD
pixelsPerBlock = bitsPerBlock / slotsPerPixel
```

Both sizings are a least common multiple, for the same reason: a block is where
two rulers over the same data first coincide. Only the unit differs — bytes for
embed, bits for extract.

They differ in one important way, though. The embed block depends solely on
`carrierChannels`, which is 3 or 4, so there are only ever **two** possible
sizings. The extract block depends on `slotsPerPixel`, which is the number of
bit-planes the channel masks select — so **it varies with the masks**:

| masks                 | slotsPerPixel | bitsPerBlock | pixelsPerBlock | wordsPerBlock |
| --------------------- | ------------- | ------------ | -------------- | ------------- |
| `[1, 0, 0]`           | 1             | 32           | 32             | 1             |
| `[1, 1, 1]` (default) | 3             | 96           | 32             | 3             |
| `[1, 2, 3]`           | 4             | 32           | 8              | 1             |
| `[255, 0, 0]`         | 8             | 32           | 4              | 1             |
| `[255, 255, 255]`     | 24            | 96           | 4              | 3             |

### Block origin (multiplication only)

```
blockFirstWordIndex  = blockIndex * wordsPerBlock
blockFirstPixelIndex = blockIndex * pixelsPerBlock
```

### For each `localPixelIndex` in the block, and each embeddable `channel`

`localPixelIndex` runs `0 .. pixelsPerBlock - 1`; `channel` runs
`0 .. EMBEDDABLE_CHANNELS - 1`, so alpha is simply never reached.

```
localByteIndex   = localPixelIndex * carrierChannels + channel
globalByteIndex  = blockFirstWordIndex * BYTES_PER_WORD + localByteIndex
globalWordIndex  = blockFirstWordIndex + (localByteIndex >> 2)   // divide by 4, exact shift
subByteIndex     = localByteIndex & 3                            // modulo 4, exact mask
globalPixelIndex = blockFirstPixelIndex + localPixelIndex
```

### For each `slot` whose channel matches

```
streamBitIndex = globalPixelIndex * slotsPerPixel + slot   // the inverse formula
if streamBitIndex >= totalBits:  skip — past the payload, keep the carrier bit
plane = plan[2 * slot + 1]
```

### Fetching the payload bit (every step a power of two, so all exact)

```
streamByteIndex = streamBitIndex >> 3                        // divide by 8: which payload byte
streamByte      = byteOfWord(stream[streamByteIndex >> 2],   // divide by 4: which word
                             streamByteIndex & 3)            // modulo 4: which byte in it
bit             = bitOfByte(streamByte, streamBitIndex & 7)  // modulo 8: which bit, top first
```

`byteOfWord` and `bitOfByte` are small shift-and-mask helpers the kernels share: the
first picks one byte out of a word, the second one bit out of a byte, counting from
the most significant bit.

### Writing it back

Clear the target plane first, then OR the bit in — OR alone can only ever turn a
bit on, never off. These two lines are the bodies of `setBitPlane` and `withByte`.

```
byte = (byte & ~(1 << plane) & 0xFF) | (bit << plane)
word = (word & ~(0xFF << (subByteIndex * 8))) | (byte << (subByteIndex * 8))
```

## Worked example 1 — RGBA, masks `[1, 2, 3]`

`carrierChannels = 4`, so `wordsPerBlock = pixelsPerBlock = 1`: one block is one
word and one pixel. Masks `[1, 2, 3]` give four slots — R/bit0, G/bit1, B/bit0,
B/bit1 — so `slotsPerPixel = 4`.

The worker on **`blockIndex = 2`** owns word 2, pixel 2, bytes 8-11:

```
blockFirstWordIndex = 2 * 1 = 2      blockFirstPixelIndex = 2 * 1 = 2

localPixelIndex = 0, channel = 0 (R):
    localByteIndex = 0*4 + 0 = 0      globalByteIndex = 8       globalWordIndex 2, subByteIndex 0
    slot 0 targets channel 0, plane 0
    streamBitIndex = 2 * 4 + 0 = 8

localPixelIndex = 0, channel = 1 (G):
    localByteIndex = 1                globalByteIndex = 9       globalWordIndex 2, subByteIndex 1
    slot 1 targets channel 1, plane 1
    streamBitIndex = 2 * 4 + 1 = 9

localPixelIndex = 0, channel = 2 (B):
    localByteIndex = 2                globalByteIndex = 10      globalWordIndex 2, subByteIndex 2
    slot 2 targets channel 2, plane 0   ->  streamBitIndex = 2 * 4 + 2 = 10
    slot 3 targets channel 2, plane 1   ->  streamBitIndex = 2 * 4 + 3 = 11

byte 11 (alpha) is never visited — the channel loop ended at 2.
```

Word 2 absorbs stream bits **8, 9, 10, 11**, derived from the number `2` alone,
with no shared counter and no dependency on any other worker.

> **Caveat — the alpha line is a today-assumption, not a law.** Byte 11 is
> skipped only because the channel loop runs up to `EMBEDDABLE_CHANNELS`, which
> is currently 3. `pixel-buffer.ts` explicitly contemplates widening that to
> include alpha later. If it does, the loop bound becomes 4 and byte 11 becomes
> a fourth slot-bearing channel, so this example's last line would be wrong.
> **Every formula above survives that change unaltered** — only the loop bound
> moves, because `carrierChannels` (bytes per pixel) and `EMBEDDABLE_CHANNELS`
> (channels we embed into) are deliberately separate quantities. Note that
> `slotsPerPixel` would also grow, since more channels means more slots.

## Worked example 2 — RGB, and why blocks exist

`carrierChannels = 3`, so `wordsPerBlock = 3` and `pixelsPerBlock = 4`. The worker
on **`blockIndex = 0`** owns words 0-2, bytes 0-11, pixels 0-3:

```
localPixelIndex  channel  localByteIndex   ->  globalWordIndex, subByteIndex      pixel
    0          0         0             word 0, byte 0          0
    0          1         1             word 0, byte 1
    0          2         2             word 0, byte 2
    1          0         3             word 0, byte 3   ┐      1   <- straddles
    1          1         4             word 1, byte 0   ┘
    1          2         5             word 1, byte 1
    2          0         6             word 1, byte 2          2
    2          1         7             word 1, byte 3
    2          2         8             word 2, byte 0   <- straddles again
    3          0         9             word 2, byte 1          3
    3          1        10             word 2, byte 2
    3          2        11             word 2, byte 3
```

Pixel 1's red byte sits in word 0 while its green sits in word 1. After 12 bytes
the pattern repeats exactly, which is why `lcm(3, 4) = 12` is the natural block.

### Two constraints, not one

It is tempting to say the block exists to prevent races. That is wrong, and the
distinction matters.

**Races are prevented by whole _words_ alone** — any whole number of them,
including one word per worker. Even in RGB, single-word blocks would be
race-free: worker 0 would own bytes 0-3 (`R0 G0 B0 R1`), worker 1 bytes 4-7
(`G1 B1 R2 G2`). Pixel 1's slots end up split across two workers, and that is
harmless: each _slot_ lives in exactly one _byte_, and each byte lives in exactly
one word, so no worker ever writes memory another worker owns.

**What the block buys is division-freedom.** With single-word blocks, the worker
holding byte 3 would have to discover that it is pixel 1's red channel — that is,
compute `floor(3 / carrierChannels)` and `3 mod carrierChannels`. That division
is exactly the one TypeGPU compiles through `f32`, which stops being exact past
2^24 and silently corrupts large carriers. Aligning blocks to pixel boundaries
replaces it with `blockFirstPixelIndex = blockIndex * pixelsPerBlock` — a multiplication.

| constraint       | why it exists                      | satisfied by                  |
| ---------------- | ---------------------------------- | ----------------------------- |
| whole **words**  | no two workers share a word        | any whole-word block (even 1) |
| whole **pixels** | keeps `blockFirstPixelIndex` exact | **the LCM block**             |

Both are required; the LCM block is simply the smallest unit satisfying both at
once. The two failure modes differ sharply, which is worth remembering: breaking
word-ownership gives a **race** — nondeterministic, usually caught immediately.
Breaking pixel-alignment gives a **precision bug** — perfectly deterministic,
invisible on small images, corrupting only large ones. The second is far more
dangerous.

## RGB vs RGBA, side by side

Both formats are the same interleaved byte array; only the stride differs.

|                   | RGB                          | RGBA                              |
| ----------------- | ---------------------------- | --------------------------------- |
| `carrierChannels` | 3                            | 4                                 |
| bytes             | `width * height * 3`         | `width * height * 4`              |
| block             | 3 words / 4 pixels           | 1 word / 1 pixel                  |
| blocks            | approx. `width * height / 4` | `width * height`                  |
| work per block    | 4 pixels                     | 1 pixel                           |
| alpha             | does not exist               | copied through inside whole words |
| padding           | up to 3 bytes                | never (always word-aligned)       |
| **capacity**      | **identical**                | **identical**                     |

Two things worth internalising.

**Capacity does not depend on the channel count.** It is
`floor(width * height * slotsPerPixel / 8)` — `carrierChannels` does not appear,
because embedding only ever touches R/G/B. An RGBA image is 33% larger on disk
and in VRAM while carrying _exactly the same payload_ as an RGB image of the same
dimensions.

**The packed buffer is not the same length.** `carrierWords` is
`ceil(width * height * carrierChannels / 4)` words, so it does scale with
channels. For 1920x1080 (2,073,600 pixels):

- RGB: 6,220,800 bytes -> 1,555,200 words
- RGBA: 8,294,400 bytes -> 2,073,600 words (33% more)

Both carry the same maximum payload. Note the padding asymmetry:
`width * height * 4` is always divisible by 4, so RGBA never pads, whereas
`width * height * 3` often is not — a 3x3 RGB image is 27 bytes, which rounds up
to 7 words (28 bytes), leaving 1 padding byte. Padding is sliced off on readback.

The other buffers behave differently again: `stream` depends only on payload size
(identical for both formats), `output` mirrors `carrier`, and `plan` holds at
most 48 entries regardless.

## Decode is the mirror

Same skeleton, with one asymmetry: it advances a **cursor** rather than
recomputing `streamBitIndex` each time, because each output byte needs 8
consecutive slots.

```
globalPixelIndex = startPixel + blockIndex * pixelsPerBlock   <- startPixel and startSlot
slot             = startSlot                                     come from the host

for each output bit:
    channel          = plan[2 * slot]
    plane            = plan[2 * slot + 1]
    carrierByteIndex = globalPixelIndex * carrierChannels + channel
    carrierByte      = byteOfWord(carrier[carrierByteIndex >> 2], carrierByteIndex & 3)
    bit              = (carrierByte >> plane) & 1
    slot             = slot + 1
    if slot == slotsPerPixel:  slot = 0;  globalPixelIndex = globalPixelIndex + 1
```

The host computes `startPixel = floor(startByte * 8 / slotsPerPixel)` **once, in
JavaScript** — the single genuine division in the whole decode, kept off the GPU
precisely so that it stays exact.
