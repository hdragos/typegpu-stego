# How a GPU worker knows which payload bits to embed

> Context: design notes for the GPU (TypeGPU) LSB backend in `typegpu-stego`
> (issue #5). Companion to `gpu-parallelization.md`, which covers the execution
> model (invocations, workgroups, lanes). This document covers the **index
> arithmetic**: given an invocation index, exactly which payload bits land in
> which carrier bytes, and why every formula avoids division.

## The mental model, confirmed

The model this document formalises:

> Each worker is assigned a word (or K words) from the carrier image so that no
> two workers collide. That worker works out for itself which payload bits belong
> in its words. The buffers are shared, so every worker reads the same carrier and
> payload directly from memory. The result is many workers running in parallel
> without disturbing each other.

That is correct. Four refinements:

**1. Workers do not write to the carrier — it is bound read-only.** Each
invocation owns a disjoint block of **output** words. That is where race-freedom
actually comes from, and it is also what guarantees the caller's image is never
mutated: at the hardware level, the input is not writable.

| buffer    | access         | contents                             |
| --------- | -------------- | ------------------------------------ |
| `carrier` | **read-only**  | the original image words             |
| `stream`  | read-only      | framed payload (header + bytes)      |
| `plan`    | read-only      | flattened slot table                 |
| `output`  | **read-write** | the result                           |
| `params`  | uniform        | scalars (`S`, `C`, block sizes, ...) |

**2. The unit of work is a _block_, not always a single word,** because with RGB a
pixel straddles word boundaries (worked example 2 below).

**3. "One core per word" is figurative.** There are far more invocations than
physical lanes; the GPU schedules them in batches. What matters is that they are
logically concurrent, in unspecified order.

**4. Nothing is "allocated" to a worker.** No scheduler hands out ranges — each
worker computes its own range from its index. That is why zero coordination is
required.

## Notation

| symbol | meaning                                     | name in code      |
| ------ | ------------------------------------------- | ----------------- |
| `g`    | invocation index (`global_invocation_id.x`) | — (hardware)      |
| `C`    | channels per pixel (3 or 4)                 | `carrierChannels` |
| `S`    | slots (payload bits) per pixel              | `slotsPerPixel`   |
| `Wb`   | words per block                             | `wordsPerBlock`   |
| `Pb`   | pixels per block                            | `pixelsPerBlock`  |
| `T`    | total bits in the framed stream             | `totalBits`       |

## The two master formulas

Everything reduces to this pair. The CPU walks it **forward**; the GPU runs it
**backward**:

```
FORWARD  (CPU, sequential)    stream bit i  ->  pixel = floor(i / S),  slot = i mod S

INVERSE  (GPU, parallel)      pixel p, slot s  ->  stream bit i = p*S + s
```

They are exact inverses: if `i = p*S + s` with `0 <= s < S`, then
`floor(i/S) = p` and `i mod S = s`.

**Note what the inverse costs: one multiply and one add. No division.** That
single fact is why the GPU version is exact. The forward direction needs
`floor(i/S)` — precisely the division that TypeGPU would compile through `f32`
(exact only to 2^24), silently corrupting large images.

## The full chain, explicitly

### Block sizing (host, in JS — the only real divisions)

```
bytesPerBlock = lcm(C, 4) = C*4 / gcd(C, 4)
Wb            = bytesPerBlock / 4
Pb            = bytesPerBlock / C

  C = 4  ->  bytesPerBlock = 4     Wb = 1    Pb = 1
  C = 3  ->  bytesPerBlock = 12    Wb = 3    Pb = 4
```

### Block origin (multiplication only)

```
firstWord  = g * Wb
firstPixel = g * Pb
firstByte  = firstWord * 4
```

### Per local pixel `lp` in `[0, Pb)` and channel `ch` in `[0, 3)`

Alpha is simply outside the loop, so it is never visited.

```
localByte  = lp*C + ch
globalByte = firstByte + localByte
wordIndex  = firstWord + (localByte >> 2)      // /4,   exact
subByte    = localByte & 3                     // mod 4, exact
pixel      = firstPixel + lp
```

### Per slot `s` in `[0, S)` where `plan.channel[s] == ch`

```
i     = pixel*S + s                            // <- the inverse formula
if i >= T:  skip (past the payload — keep the carrier bit)
plane = plan.plane[s]
```

### Fetching stream bit `i` (all powers of two, all exact)

```
streamByteIndex = i >> 3                       // /8    -> which byte
bitWithinByte   = i & 7                        // mod 8 -> which bit
streamWord      = stream[streamByteIndex >> 2] // /4    -> which word
streamByte      = (streamWord >> ((streamByteIndex & 3)*8)) & 0xFF
bit             = (streamByte >> (7 - bitWithinByte)) & 1     // MSB-first
```

### Writing it

Clear the plane, then OR in — OR alone can never turn a bit off.

```
byte = (byte & ~(1 << plane) & 0xFF) | (bit << plane)
word = (word & ~(0xFF << (subByte*8))) | (byte << (subByte*8))
```

## Worked example 1 — RGBA, masks `[1, 2, 3]`

`C = 4`, so `S = 4` (slots: R/bit0, G/bit1, B/bit0, B/bit1) and `Wb = Pb = 1` —
one block = one word = one pixel.

Invocation **g = 2** owns word 2, pixel 2, bytes 8-11:

```
lp=0  ch=0 (R): localByte=0  globalByte=8   word 2, sub 0   slot 0 (plane 0)  i = 2*4+0 = 8
      ch=1 (G): localByte=1  globalByte=9   word 2, sub 1   slot 1 (plane 1)  i = 2*4+1 = 9
      ch=2 (B): localByte=2  globalByte=10  word 2, sub 2   slot 2 (plane 0)  i = 2*4+2 = 10
                                                            slot 3 (plane 1)  i = 2*4+3 = 11
      byte 11 = A  ->  never visited, copied through untouched
```

Word 2 absorbs stream bits **8, 9, 10, 11** — derived from the number `2` alone,
with no shared counter and no dependency on any other invocation.

> **Caveat — the alpha line is a today-assumption, not a law.** Byte 11 is skipped
> only because the channel loop runs `ch in [0, 3)`, i.e. up to
> `EMBEDDABLE_CHANNELS`, which is currently 3. `pixel-buffer.ts` explicitly
> contemplates widening that to include alpha later. If it does, the loop bound
> changes to 4 and byte 11 becomes a fourth slot-bearing channel — so this
> example's last line would then be wrong. **Every formula above survives that
> change unaltered**: only the channel loop bound moves, because `C` (bytes per
> pixel) and `EMBEDDABLE_CHANNELS` (channels we embed into) are deliberately
> separate quantities. Note also that `S` would grow, since more channels means
> more slots per pixel.

## Two grids over the same bytes

Before the RGB example, the single most important clarification.

**A word is always 32 bits. Never 24.** It is a unit of _GPU memory_, imposed by
hardware and entirely independent of the image format: WGSL storage buffers are
`u32`-addressed, and there is no `u8` and no `u24` scalar type. You physically
cannot read or write three bytes. A _pixel_, by contrast, is 24 bits (RGB) or 32
bits (RGBA) — a property of the image, not of memory.

So there are two independent rulers laid over the same byte array, and a block is
simply the first place they agree:

```
3 words  = 3 * 32 bits = 96 bits = 12 bytes
4 pixels = 4 * 24 bits = 96 bits = 12 bytes      <- equal, therefore aligned
```

That is why 3 words pairs with 4 pixels. (Not 3 * 24 — the word does not shrink
to match the pixel.)

### Do we care what a pixel looks like?

No — never its colour or appearance. We care about pixel **boundaries** for
exactly one reason: the slot plan is defined _per pixel_. Masks say "bit 0 of R,
bit 1 of G, bits 0-1 of B", so to apply the plan to a byte you must know **which
channel that byte is**, which is only knowable if you know where its pixel
started. The payload-bit formula depends on it directly:

```
i = pixel * S + slot
```

No pixel index, no bit index. That is the whole reason a pixel-level concept
appears in a memory-level algorithm.

### RGBA — the grids coincide

```
byte:    0  1  2  3  | 4  5  6  7
         R0 G0 B0 A0 | R1 G1 B1 A1
words:  |___word 0___|___word 1___|    32 bits each
pixels: |__pixel 0___|__pixel 1___|    32 bits each
                     ^ aligned here, and everywhere
```

One word happens to be one pixel — convenient, but a coincidence of 4 channels
at 1 byte each, not something the algorithm relies on.

### RGB — the grids drift apart

```
byte:    0  1  2  3  4  5  6  7  8  9  10 11 | 12
         R0 G0 B0 R1 G1 B1 R2 G2 B2 R3 G3 B3 | R4
words:  |__word 0__|__word 1__|__word 2__|          32 bits each
pixels: |_pixel 0|_pixel 1|_pixel 2|_pixel 3|       24 bits each
         ^aligned                            ^aligned again
                  ^^^ pixel 1 spans words 0 and 1
```

They coincide at byte 0 and then not again until byte 12, because 3 and 4 are
coprime. See "Two constraints, not one" below for what that misalignment
actually costs — it is not what most people assume.

## Worked example 2 — RGB, why the block exists

`C = 3` -> `Wb = 3`, `Pb = 4`. Block **g = 0** owns words 0-2, bytes 0-11,
pixels 0-3:

```
lp=0  ch=0 -> localByte=0   -> word 0, sub 0         pixel 0
      ch=1 -> localByte=1   -> word 0, sub 1
      ch=2 -> localByte=2   -> word 0, sub 2
lp=1  ch=0 -> localByte=3   -> word 0, sub 3   |     pixel 1  <- straddles!
      ch=1 -> localByte=4   -> word 1, sub 0   |
      ch=2 -> localByte=5   -> word 1, sub 1
lp=2  ch=0 -> localByte=6   -> word 1, sub 2         pixel 2
      ch=1 -> localByte=7   -> word 1, sub 3
      ch=2 -> localByte=8   -> word 2, sub 0   <- straddles again
lp=3  ch=0 -> localByte=9   -> word 2, sub 1         pixel 3
      ch=1 -> localByte=10  -> word 2, sub 2
      ch=2 -> localByte=11  -> word 2, sub 3
```

**Pixel 1's red byte sits in word 0 while its green sits in word 1.** After 12
bytes the pattern repeats exactly, which is why `lcm(3, 4) = 12` is the natural
block.

### Two constraints, not one

It is tempting to say the block exists to prevent races. That is wrong, and the
distinction matters.

**Races are prevented by whole _words_ alone** — any whole number of them,
including one word per worker. Even in RGB, single-word blocks would be
race-free: worker 0 owns bytes 0-3 (`R0 G0 B0 R1`), worker 1 owns bytes 4-7
(`G1 B1 R2 G2`). Pixel 1's slots end up split across two workers, and that is
harmless: each _slot_ lives in exactly one _byte_, and each byte lives in exactly
one word, so no worker ever writes memory another worker owns.

**What the LCM buys is division-freedom.** With single-word blocks, the worker
holding byte 3 would have to discover that it is pixel 1's red channel, i.e.
compute `floor(3 / C)` and `3 mod C`. That division by `C` is exactly the one
TypeGPU compiles through `f32`, which stops being exact past 2^24 and silently
corrupts large carriers. Aligning blocks to pixel boundaries replaces it with
`firstPixel = g * Pb` — a multiplication.

| constraint       | why it exists                     | satisfied by                  |
| ---------------- | --------------------------------- | ----------------------------- |
| whole **words**  | no two workers share a word       | any whole-word block (even 1) |
| whole **pixels** | keeps `firstPixel = g * Pb` exact | **the LCM**                   |

Both are required; the LCM block is simply the smallest unit that satisfies both
at once.

## RGB vs RGBA, side by side

Both formats are the same interleaved byte array; only the stride differs.

|                     | RGB (C=3)          | RGBA (C=4)                        |
| ------------------- | ------------------ | --------------------------------- |
| bytes               | `w*h*3`            | `w*h*4`                           |
| block               | 3 words / 4 pixels | 1 word / 1 pixel                  |
| invocations         | approx. `w*h / 4`  | `w*h`                             |
| work per invocation | 4 pixels           | 1 pixel                           |
| alpha               | does not exist     | copied through inside whole words |
| padding             | up to 3 bytes      | never (always word-aligned)       |
| **capacity**        | **identical**      | **identical**                     |

Two things worth internalising.

**Capacity does not depend on the channel count.** It is
`floor(w*h*S / 8)` — `C` does not appear, because embedding only ever touches
R/G/B. An RGBA image is 33% larger on disk and in VRAM while carrying _exactly
the same payload_ as an RGB image of the same dimensions.

**The intermediary (packed) buffer is not the same length.** `carrierWords` is
`ceil(w*h*C / 4)` words, so it scales with channels. For 1920x1080 (2,073,600
pixels):

- RGB: 6,220,800 bytes -> 1,555,200 words
- RGBA: 8,294,400 bytes -> 2,073,600 words (33% more)

Both carry the same maximum payload. Note the padding asymmetry: `w*h*4` is
always divisible by 4, so RGBA never pads, whereas `w*h*3` often is not — a 3x3
RGB image is 27 bytes -> 7 words -> 1 padding byte. Padding is sliced off on
readback.

The other buffers behave differently again: `stream` depends only on payload
size (identical for both formats), `output` mirrors `carrier`, and `plan` is
tiny (at most 48 entries) regardless.

## Decode is the mirror

Same skeleton, with one asymmetry: it walks a **cursor** rather than recomputing
`i` each time, because each output byte needs 8 consecutive slots.

```
pixel = startPixel + g*Pb          slot = startSlot        <- host supplies both

per bit:  channel   = plan.channel[slot]
          plane     = plan.plane[slot]
          byteIndex = pixel*C + channel
          bit       = (carrierByte >> plane) & 1
          slot++ ; if slot == S then { slot = 0 ; pixel++ }
```

The host computes `startPixel = floor(startByte*8 / S)` **once, in JS** — the
single genuine division in the whole decode, kept off the GPU precisely so that
it stays exact.
