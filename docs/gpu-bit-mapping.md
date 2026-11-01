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
| `pixelStride`                                   | which pixels carry the stream: every `pixelStride`-th one, starting with pixel 0                               |
| `orderIndex`                                    | a pixel's position among the pixels that carry the stream; it's image pixel `orderIndex * pixelStride`         |
| `pixelStrideBytes`                              | how far apart those pixels are, in bytes: `pixelStride * carrierChannels`                                      |
| `pixelFirstByteIndex`                           | where the current pixel starts: `orderIndex * pixelStrideBytes`, which the CPU keeps as a running total        |
| `filledPixelCount`                              | when encoding: how many pixels the stream reaches, counted in the order                                        |
| `slot`, `channel`, `plane`                      | a slot of the pixel, and the channel and bit-plane it points to                                                |
| `globalByteIndex`                               | when encoding: a byte's position in the image, which the output shares                                         |
| `startOrderIndex`, `startSlot`                  | when decoding: the order index and slot of the payload's first bit, just after the header                      |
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

The pixel stride decides which pixels take part. The stream fills every
`pixelStride`-th pixel, starting with pixel 0, and skips the rest. A pixel's
`orderIndex` is its position among the pixels that take part: the stream's n-th pixel
is image pixel `n * pixelStride`. With the default stride of 1, every pixel takes
part, and a pixel's order index is its own index.

![With pixelStride 2, stream bits 0 to 8 go into pixels 0, 2 and 4; pixels 1, 3 and 5 are skipped](images/bit-mapping-stride.svg)

In general, with `slot` counted from 0 within its pixel:

```
streamBitIndex   = orderIndex * slotsPerPixel + slot
globalPixelIndex = orderIndex * pixelStride
```

Here is what that does to pixel 0. The FULL header starts with `0x53`, the `S` of the
`ST` marker, so pixel 0 takes the bits 0, 1 and 0. No channel changes by more than 1
out of 255.

![One RGBA pixel before and after encoding](images/gpu-pixel-bits.svg)

## The same rule on the CPU and on the GPU

![The CPU walks the stream with one cursor; each GPU worker computes the bits of its own pixel](images/cpu-vs-gpu-mapping.svg)

The CPU (`embedBytes` in `src/lsb.ts`) walks the stream in order with a cursor:
`slot`, and `pixelFirstByteIndex`, where the current pixel starts. Each bit moves the
cursor one slot forward, and when a pixel's slots run out, the cursor moves
`pixelStrideBytes` on, to the next pixel in the order. Every position depends on the
one before, so the loop handles one bit at a time.

GPU workers can't share a cursor. Each worker starts from its own pixels in the order
and, for each slot, computes which stream bit belongs there with the formula above:
one multiplication and one addition, independent of every other worker.

Going the other way takes division: from a bit index to its pixel,
`orderIndex = floor(streamBitIndex / slotsPerPixel)`, and from an image pixel to its
place in the order, `orderIndex = globalPixelIndex / pixelStride`. The kernels do
neither. TypeGPU compiles integer division as `f32` division, which is exact only up
to 2^24, so on large images it would pick the wrong pixel without any error. That's
why both kernels start from order indexes, and why every division the GPU path needs
is done in JavaScript before the kernel runs.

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
block must be a whole number of:

| unit   | so that                                                                  |
| ------ | ------------------------------------------------------------------------ |
| words  | no two workers write the same word, so no locks are needed               |
| pixels | a block's first pixel is `blockIndex * pixelsPerBlock`, a multiplication |

The smallest block that is both is a least common multiple, computed in JavaScript:

- Embed (`blockSizing`) measures in bytes: `lcm(carrierChannels, 4)`. RGBA gives 1
  word and 1 pixel; RGB gives 3 words and 4 pixels. The pixels are counted in the
  order, so at a stride of 1 a block is exactly those words. At a stride of 2 or
  more, no two pixels in the order share a word: the kernel touches a pixel's first
  3 bytes, and the next pixel in the order starts at least 6 bytes later. Any block
  size would keep the workers apart then, and keeping the same one keeps one code
  path.
- Extract (`decodeBlockSizing`) writes payload words, so it measures in bits:
  `lcm(slotsPerPixel, 32)`. That depends on the masks:

| masks                 | `slotsPerPixel` | `pixelsPerBlock` | `wordsPerBlock` |
| --------------------- | --------------- | ---------------- | --------------- |
| `[1, 0, 0]`           | 1               | 32               | 1               |
| `[1, 1, 1]` (default) | 3               | 32               | 3               |
| `[1, 2, 3]`           | 4               | 8                | 1               |
| `[255, 0, 0]`         | 8               | 4                | 1               |
| `[255, 255, 255]`     | 24              | 4                | 3               |

Breaking the words rule causes a race: results change from run to run. Breaking the
pixels rule causes a precision bug: results are wrong only on large images, but every
time, which makes it the harder one to catch.

## The embed arithmetic

The output buffer starts as an upload of the image, so the kernel only has to visit
the pixels the stream reaches: the first `filledPixelCount` pixels in the order. The
host works out the counts, the only divisions involved:

```
filledPixelCount = ceil(totalBits / slotsPerPixel)
blockCount       = ceil(filledPixelCount / pixelsPerBlock)
```

Everything in the kernel is multiplication, addition, and shifts or masks by powers
of two, all exact on `u32`:

```
blockFirstOrderIndex = blockIndex * pixelsPerBlock

for each localPixelIndex in the block:
  orderIndex = blockFirstOrderIndex + localPixelIndex
  skip if orderIndex >= filledPixelCount              (past the end of the stream)
  pixelFirstByteIndex = orderIndex * pixelStrideBytes

  for each channel R, G, B:
    globalByteIndex = pixelFirstByteIndex + channel
    globalWordIndex = globalByteIndex >> 2
    byte = byteOfWord(output[globalWordIndex], globalByteIndex & 3)

    for each slot on this channel:
      streamBitIndex  = orderIndex * slotsPerPixel + slot
      skip if streamBitIndex >= totalBits             (the last pixel's unused slots)
      streamByteIndex = streamBitIndex >> 3
      streamByte      = byteOfWord(stream[streamByteIndex >> 2], streamByteIndex & 3)
      streamBit       = bitOfByte(streamByte, streamBitIndex & 7)
      byte            = setBitPlane(byte, plane, streamBit)

    output[globalWordIndex] = withByte(output[globalWordIndex], globalByteIndex & 3, byte)
```

`byteOfWord` picks a byte out of a word, and `bitOfByte` picks one bit out of a byte,
counting from the most significant. `setBitPlane` and `withByte` write a bit into a
byte and a byte into a word, leaving the rest alone.

The host caps `pixelStrideBytes` at the image's size in bytes, so it fits its `u32`
uniform whatever the stride. The cap changes nothing: a stride at or past the pixel
count reaches pixel 0 only either way.

## Worked example: RGBA, masks `[1, 2, 3]`

![Block 2 with masks [1, 2, 3]: stream bits 8 to 11 go into R2 plane 0, G2 plane 1, and B2 planes 0 and 1](images/worked-example-masks-123.svg)

Masks `[1, 2, 3]` give four slots per pixel. With RGBA, block 2 is order index 2, so
its slots take stream bits 2 × 4 + 0 to 2 × 4 + 3, which is bits 8 to 11, worked out
from the block index alone. Blue gets two bits, both set in the same byte before it's
written back. Alpha gets none.

At the default stride, order index 2 is pixel 2, as drawn. With `pixelStride: 5`,
block 2 takes the same bits 8 to 11, and writes them into pixel 10, which starts at
byte 2 × 5 × 4 = 40.

## RGB and RGBA compared

|                        | RGB                          | RGBA                        |
| ---------------------- | ---------------------------- | --------------------------- |
| bytes                  | `width * height * 3`         | `width * height * 4`        |
| block                  | 4 pixels in the order        | 1 pixel in the order        |
| blocks                 | about `filledPixelCount / 4` | `filledPixelCount`          |
| alpha                  | none                         | left as uploaded, unchanged |
| padding to whole words | up to 3 bytes                | none                        |
| capacity               | same                         | same                        |

Only every `pixelStride`-th pixel carries data, so capacity is
`floor(ceil(width * height / pixelStride) * slotsPerPixel / 8)` bytes, minus the
header. Only R, G and B carry data, so an RGBA image holds no more than an RGB image of
the same size. The readback drops any padding.

## Decode

Decode reads the same slots in the same order. The CPU reads the header first, then
works out where the payload starts. This is the only division decode needs:

```
startOrderIndex = floor(startByte * 8 / slotsPerPixel)
startSlot       = (startByte * 8) mod slotsPerPixel
```

Each extract block starts at order index `startOrderIndex + blockIndex * pixelsPerBlock`,
at `startSlot`, and walks forward one slot at a time, reading each pixel at
`orderIndex * pixelStrideBytes`. Its cursor never leaves the block, so blocks stay
independent. [The kernel walkthrough](gpu-kernels-explained.md#where-the-cursor-starts)
shows which carrier bits make up the first payload byte.
