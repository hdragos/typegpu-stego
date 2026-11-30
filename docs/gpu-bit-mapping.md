# Which payload bit goes where

> Design notes for the GPU backend. This guide covers the index arithmetic: which
> payload bit lands in which carrier bit, on the CPU and on the GPU, and why the GPU
> kernels never divide. [gpu-parallelization.md](gpu-parallelization.md) covers how
> the work is split between workers, and
> [gpu-kernels-explained.md](gpu-kernels-explained.md) walks through the kernel code.
> Terms are defined in the [glossary](README.md#glossary).
>
> Names in code formatting are identifiers in `src/lsb.ts` and `src/lsb-gpu.ts`;
> shared GPU constants, such as `BYTES_PER_WORD`, are in `src/gpu-codec.ts`.

## Names

The CPU code, the GPU code and these guides use the same names for the same things. A
name ending in `Index` is a position, and the same name without it is the value there.
`local` positions count from the start of a block, `global` ones from the start of the
image or buffer.

| name                                            | meaning                                                                                                        |
| ----------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `carrier`                                       | the image's bytes, read but never changed                                                                      |
| `output`                                        | the bytes being written: when encoding, a copy of the carrier that the codec edits; when decoding, the payload |
| `stream`                                        | the bytes being embedded: the framing header, then the payload                                                 |
| `streamByteIndex`, `streamByte`                 | a byte of the stream: where it is, and its value                                                               |
| `streamBitIndex`, `streamBit`                   | a bit of the stream, counted from the start of the stream                                                      |
| `bitFromMsb`                                    | a bit's position within its byte, counted from the most significant bit                                        |
| `globalPixelIndex`                              | a pixel's position in the image                                                                                |
| `pixelFirstByteIndex`                           | where the current pixel starts: `globalPixelIndex * carrierChannels`, which the CPU keeps as a running total   |
| `bitsPerBlock`, `pixelsPerBlock`                | on the GPU: the stream bits in a block, and the whole pixels they span                                         |
| `wordsPerBlock`                                 | on the GPU: the words a block owns, carrier words when encoding and payload words when decoding                |
| `slot`, `channel`, `plane`                      | a slot of the pixel, and the channel and bit-plane it points to                                                |
| `slotsPerPixel`                                 | how many slots each pixel has: the bit-planes the channel masks select                                         |
| `globalSlotIndex`                               | a slot's position in the image: `globalPixelIndex * slotsPerPixel + slot`                                      |
| `totalSlots`                                    | how many slots the image has: `width * height * slotsPerPixel`                                                 |
| `totalBits`                                     | how many bits the stream has: `(headerBytes + payloadLength) * 8`                                              |
| `slotStride`                                    | the distance between the slots the stream uses: stream bit `j` goes into global slot `j * slotStride`          |
| `slotStrideWholePixels`                         | the whole pixels in a slot stride: `floor(slotStride / slotsPerPixel)`, worked out once, on the host           |
| `slotStrideLeftoverSlots`                       | the slots of a slot stride left over after those whole pixels: `slotStride mod slotsPerPixel`                  |
| `globalByteIndex`                               | when encoding: a byte's position in the image, which the output shares                                         |
| `carrierByteIndex`, `carrierByte`, `carrierBit` | when decoding: a carrier byte's position, its value, and the bit read from it                                  |
| `byte`, `word`                                  | the byte or 32-bit word being changed or built                                                                 |

## The rule

The codec embeds a stream of bits: the framing header, if the framing has one, then
the payload, each byte most significant bit first. The bits fill slots, pixel by
pixel. A slot is one bit-plane of one channel, and the channel masks decide which
slots a pixel has: `slotsPerPixel` of them, red's planes first, then green's, then
blue's.

With the default masks `[1, 1, 1]`, a pixel has three slots, the lowest bit of R, G
and B, so pixel p holds stream bits 3p, 3p + 1 and 3p + 2. Alpha has no slot and
never changes.

![Stream bits 0 to 8 go, in order, into the lowest bit of R, G and B of pixels 0, 1 and 2](images/bit-mapping-rgba.svg)

In general, with `slot` counted from 0 within its pixel:

```
streamBitIndex = globalPixelIndex * slotsPerPixel + slot
```

Here is what that does to pixel 0. The FULL header starts with `0x53`, the `S` of the
`ST` marker, so pixel 0 takes the bits 0, 1 and 0. No channel changes by more than 1
out of 255.

![One RGBA pixel before and after encoding](images/gpu-pixel-bits.svg)

## Slot stride

Filling the slots in order puts a short payload in the image's top rows, and changes
every slot of each pixel it reaches. The `slotStride` option spreads it out. The
image's slots form one sequence, pixel after pixel, and a slot's position in it is
its global slot index:

```
globalSlotIndex = globalPixelIndex * slotsPerPixel + slot
globalSlotIndex = streamBitIndex * slotStride
```

The second line is the rule: stream bit `j` goes into global slot `j * slotStride`.
With the default `slotStride` of 1 the two lines say the same as the formula above,
so images encoded before the option existed still decode.

![Where the stream bits go at slot strides 1, 2, 4 and 3](images/slot-stride.svg)

- With a `slotStride` of at least `slotsPerPixel`, no pixel holds more than one bit.
- A `slotStride` that shares a factor `g` with `slotsPerPixel` only ever reaches every
  `g`-th slot of each pixel. With the default masks, 3 reaches red only. The codec
  allows it, and `slotStrideToFill` can return one.
- The decoder needs the same `slotStride`: the image doesn't record it, and the header
  is laid out with it too.

`slotStrideToFill` picks the `slotStride` that spreads a payload over the whole image.
The stream's last bit lands in global slot `(totalBits - 1) * slotStride`, which
must be inside the image:

```
totalBits  = (headerBytes + payloadLength) * 8
slotStride = floor((totalSlots - 1) / (totalBits - 1))
```

For example, 100 x 100 pixels with the default masks have 30,000 slots. A 500-byte
payload with the 7-byte FULL header needs 4,056 bits, so the answer is
floor(29,999 / 4,055) = 7, and the last bit lands in row 94. A 1,000-byte payload
gives 3, which shares a factor with 3, so it reaches red only.

The cursor, on the CPU and on the GPU, moves `slotStride` slots on per bit. Finding
the pixel of a global slot takes a division, so the host splits `slotStride` once,
with `splitSlotStride`:

```
slotStride = slotStrideWholePixels * slotsPerPixel + slotStrideLeftoverSlots
```

Each bit then moves the cursor `slotStrideWholePixels` pixels and
`slotStrideLeftoverSlots` slots on. If the slot passes the end of its pixel, it
carries into the next one. Both the slot and the leftover are below `slotsPerPixel`,
so one carry is always enough. With the default masks and a `slotStride` of 7, that's
2 pixels and 1 slot per bit.

## The same rule on the CPU and on the GPU

![The CPU walks the whole stream with one cursor; each GPU worker walks its own block of it](images/cpu-vs-gpu-mapping.svg)

The CPU (`embedBytes` in `src/lsb.ts`) walks the stream in order with a cursor:
`slot`, and `pixelFirstByteIndex`, where the current pixel starts. Each bit moves the
cursor `slotStride` slots on. Every position depends on the one before, so the loop
handles one bit at a time.

GPU workers can't share one cursor. The stream is cut into blocks of `bitsPerBlock`
bits, and each worker takes a block. A block's first bit is
`blockIndex * bitsPerBlock`, and because a block spans whole pixels, that bit lands in
slot 0 of pixel `blockIndex * pixelsPerBlock`. Both are multiplications, so each
worker finds its start from its block index alone, then walks its own bits with its
own cursor, independently of every other worker.

The reverse, from a global slot to its pixel, takes a division:
`globalPixelIndex = floor(globalSlotIndex / slotsPerPixel)`. The kernels never do it.
TypeGPU compiles integer division as `f32` division, which is exact only up to 2^24,
so on large images it would pick the wrong pixel without any error. Every division
the GPU path needs is done in JavaScript before the kernel runs: the block sizes, the
split of `slotStride`, and where decoding starts.

## RGB: pixels and words don't line up

GPU memory is read and written in 32-bit words of 4 bytes. With RGBA, a pixel is
exactly one word. With RGB, a pixel is 3 bytes, so some pixels cross a word boundary:

![RGB: pixels 1 and 2 cross a word boundary, and the pattern repeats every 12 bytes](images/bit-mapping-rgb.svg)

The slots and stream bits stay regular. Only the words fall out of step, and after 12
bytes the pattern repeats.

`carrierChannels` (bytes per pixel: 3 or 4) and `EMBEDDABLE_CHANNELS` (channels that
carry data: currently 3) are separate values. Keeping them apart is what lets the code
skip alpha without a special case.

## Blocks

On the GPU, each worker owns a block: the part of the output that only it writes. A
block is a run of stream bits, and must span a whole number of:

| unit   | so that                                                                           |
| ------ | --------------------------------------------------------------------------------- |
| pixels | a block's first bit lands in slot 0 of pixel `blockIndex * pixelsPerBlock`        |
| words  | no two workers write the same word: carrier words to embed, payload words to read |

`bitsPerBlock` stream bits span `bitsPerBlock * slotStride` slots. That's a whole
number of pixels when `bitsPerBlock` is a multiple of
`slotsPerPixel / gcd(slotsPerPixel, slotStride)`. With the default masks and a
`slotStride` of 1, 2 or 7, that's 3 bits, spanning 1, 2 or 7 pixels. With a
`slotStride` of 3, it's 1 bit, spanning 1 pixel. The block sizes are the smallest
multiples that also cover whole words, computed in JavaScript:

- Embed (`blockSizing`) owns carrier words, so it measures in bytes: the block's
  pixels must cover a multiple of 4 bytes. With a `slotStride` of 1, RGBA gives 3
  bits, 1 pixel and 1 word, and RGB gives 12 bits, 4 pixels and 3 words. With a
  `slotStride` of 7, RGB gives 12 bits, 28 pixels and 21 words.
- Extract (`decodeBlockSizing`) writes payload words, so it measures in bits:
  `lcm(32, slotsPerPixel / gcd(slotsPerPixel, slotStride))`. That depends on the masks
  and the slot stride:

| masks                 | `slotsPerPixel` | `slotStride` | `pixelsPerBlock` | `wordsPerBlock` |
| --------------------- | --------------- | ------------ | ---------------- | --------------- |
| `[1, 0, 0]`           | 1               | 1            | 32               | 1               |
| `[1, 1, 1]` (default) | 3               | 1            | 32               | 3               |
| `[1, 1, 1]` (default) | 3               | 7            | 224              | 3               |
| `[1, 2, 3]`           | 4               | 1            | 8                | 1               |
| `[1, 2, 3]`           | 4               | 6            | 48               | 1               |
| `[255, 0, 0]`         | 8               | 1            | 4                | 1               |
| `[255, 255, 255]`     | 24              | 1            | 4                | 3               |

Breaking the words rule causes a race: results change from run to run. Breaking the
pixels rule causes a precision bug: results are wrong only on large images, but every
time, which makes it the harder one to catch.

With a large `slotStride`, a block can span more pixels than the image has. The host
caps two values so that every uniform fits a `u32`, without changing what the kernels
compute. `cappedSlotStride` caps `slotStride` at `totalSlots`: any larger value
reaches only slot 0 anyway. `pixelsPerBlockUniform` caps `pixelsPerBlock` at the pixel
count: with two blocks or more, block 1 starts inside the image, so it's below that
already, and a single block only ever multiplies it by 0. Encode and decode both get
the capped slot stride and its split from `slotStrideUniforms`, so the two can't
drift apart.

## The embed arithmetic

The output buffer starts as an upload of the image, so the kernel only visits the
blocks the stream reaches. The host works out the block count and the cursor's step,
the only divisions involved:

```
blockCount              = ceil(totalBits / bitsPerBlock)
slotStrideWholePixels   = floor(slotStride / slotsPerPixel)
slotStrideLeftoverSlots = slotStride mod slotsPerPixel
```

Everything in the kernel is multiplication, addition, and shifts or masks by powers
of two, all exact on `u32`:

```
blockFirstBitIndex = blockIndex * bitsPerBlock
globalPixelIndex   = blockIndex * pixelsPerBlock     (the cursor starts at slot 0)
slot               = 0
globalWordIndex    = (globalPixelIndex * carrierChannels) >> 2
word               = output[globalWordIndex]

for each localBitIndex in the block:
  streamBitIndex = blockFirstBitIndex + localBitIndex
  skip if streamBitIndex >= totalBits                (past the end of the stream)
  globalByteIndex = globalPixelIndex * carrierChannels + the slot's channel
  if globalByteIndex >> 2 isn't globalWordIndex:      (the cursor left the word)
    output[globalWordIndex] = word
    globalWordIndex         = globalByteIndex >> 2
    word                    = output[globalWordIndex]

  streamByteIndex = streamBitIndex >> 3
  streamByte      = byteOfWord(stream[streamByteIndex >> 2], streamByteIndex & 3)
  streamBit       = bitOfByte(streamByte, streamBitIndex & 7)
  byte            = setBitPlane(byteOfWord(word, globalByteIndex & 3), the slot's plane, streamBit)
  word            = withByte(word, globalByteIndex & 3, byte)

  globalPixelIndex += slotStrideWholePixels           (move the cursor)
  slot             += slotStrideLeftoverSlots
  if slot >= slotsPerPixel:
    slot             -= slotsPerPixel
    globalPixelIndex += 1

output[globalWordIndex] = word
```

`byteOfWord` picks a byte out of a word, and `bitOfByte` picks one bit out of a byte,
counting from the most significant. `setBitPlane` and `withByte` write a bit into a
byte and a byte into a word, leaving the rest alone.

The word being edited stays in a local variable until the cursor moves to another
word. The cursor only moves forward, so a block reads and writes each of its words
once, however many of the word's bits it changes.

## Worked example: RGBA, masks `[1, 2, 3]`

![Block 2 with masks [1, 2, 3]: stream bits 8 to 11 go into R2 plane 0, G2 plane 1, and B2 planes 0 and 1](images/worked-example-masks-123.svg)

Masks `[1, 2, 3]` give four slots per pixel. With RGBA and a `slotStride` of 1, 4 bits
span 1 pixel, which is 1 word, so a block is 4 bits. Block 2 holds stream bits
2 × 4 = 8 to 11, and its cursor starts at slot 0 of pixel 2, both worked out from the
block index alone. Blue gets two bits, both set in the same word before it's written
back. Alpha gets none.

## RGB and RGBA compared

With the default masks and a `slotStride` of 1:

|                        | RGB                        | RGBA                        |
| ---------------------- | -------------------------- | --------------------------- |
| bytes                  | `width * height * 3`       | `width * height * 4`        |
| block                  | 12 bits: 4 pixels, 3 words | 3 bits: 1 pixel, 1 word     |
| blocks                 | about `totalBits / 12`     | about `totalBits / 3`       |
| alpha                  | none                       | left as uploaded, unchanged |
| padding to whole words | up to 3 bytes              | none                        |
| capacity               | same                       | same                        |

Capacity is `floor(ceil(totalSlots / slotStride) / 8)` bytes, minus the header:
stream bit `j` needs global slot `j * slotStride` to be inside the image, so
`ceil(totalSlots / slotStride)` slots carry data. With the default `slotStride` of 1,
that's `floor(width * height * slotsPerPixel / 8)`. Only R, G and B carry data, so an
RGBA image holds no more than an RGB image of the same size. The readback drops any
padding.

## Decode

Decode reads the same slots in the same order. The CPU reads the header first, then
works out where the payload starts: stream bit `startBit`, which lives in global slot
`startBit * slotStride`. This is the only division decode needs, on the CPU
(`extractBytes`) and on the GPU (`decodeOnGpu`) alike:

```
startBit             = startByte * 8
startGlobalSlotIndex = startBit * slotStride
startPixel           = floor(startGlobalSlotIndex / slotsPerPixel)
startSlot            = startGlobalSlotIndex mod slotsPerPixel
```

Each extract block spans whole pixels, so it starts at
`startPixel + blockIndex * pixelsPerBlock`, at `startSlot`, and walks forward
`slotStride` slots per bit. Its cursor never leaves the block, so blocks stay
independent. The last block can read past the payload, and with a large
`slotStride`, past the image; those bits are thrown away.
[The kernel walkthrough](gpu-kernels-explained.md#where-the-cursor-starts) shows which
carrier bits make up the first payload byte.
