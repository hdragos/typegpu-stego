# The GPU kernels, line by line

> Design notes for the GPU backend: a guided read of the two compute kernels in
> `src/lsb-gpu.ts`. [gpu-parallelization.md](gpu-parallelization.md) covers how the
> work is split, and [gpu-bit-mapping.md](gpu-bit-mapping.md) the index arithmetic.
> Terms are defined in the [glossary](README.md#glossary).
>
> The snippets use the real identifiers but leave out the `gpuData.u32(...)` casts,
> which only keep every value unsigned.

## The buffers

Both kernels use these buffers directly; nothing is passed as an argument.

| buffer    | access     | contents                                                              |
| --------- | ---------- | --------------------------------------------------------------------- |
| `carrier` | read-only  | the image, packed into 32-bit words (extract only)                    |
| `stream`  | read-only  | the framed payload (embed only)                                       |
| `plan`    | read-only  | the slots, flattened: `[channel, plane, channel, plane, ...]`         |
| `output`  | read-write | the image, uploaded and then edited (embed), or the payload (extract) |
| `params`  | uniform    | sizes and offsets computed on the host                                |

Both kernels run inside the
[grid-stride loop](gpu-parallelization.md#the-grid-stride-loop): each worker handles a
block, then jumps ahead by the total number of workers. The code below is one pass of
that loop, which is one block.

## The embed kernel

A worker owns a block of stream bits. It finds where the block starts, then walks the
bits with a cursor, setting each one in the word it lands in.

### Start from the image

The embed kernel has no `carrier` buffer. The host uploads the image straight into
the output buffer, so before the kernel runs, the output already is the image.
Anything the kernel doesn't change keeps its value: alpha, every slot the stream
doesn't use, and everything past the stream. The kernel only edits the words the
stream's bits land in.

A separate carrier buffer would cost a second image-sized buffer, and a copy of every
word, only for the kernel to leave most of them alone.

### Find the block's start

```ts
const blockFirstBitIndex = blockIndex * params.bitsPerBlock;
let globalPixelIndex = blockIndex * params.pixelsPerBlock;
let slot = 0;
let globalWordIndex = (globalPixelIndex * params.carrierChannels) >> 2;
let word = output[globalWordIndex];
```

A block is `bitsPerBlock` stream bits, which span exactly `pixelsPerBlock` pixels, so
its first bit lands in slot 0 of the block's first pixel. Both are a multiplication
away from the block index. The block's pixels also cover whole words, so the block's
first byte starts a word, and the worker loads it.

### Walk the bits

```ts
for (localBitIndex = 0 .. bitsPerBlock) {
  const streamBitIndex = blockFirstBitIndex + localBitIndex;
  if (streamBitIndex >= params.totalBits) continue;
  const channel = plan[2 * slot];
  const plane = plan[2 * slot + 1];
  const globalByteIndex = globalPixelIndex * params.carrierChannels + channel;
  ...
}
```

The guard skips bits past the end of the stream, which the last block can reach,
because the block count is rounded up. The byte offset multiplies by
`carrierChannels`, 3 or 4, so the same code handles RGB and RGBA. The plan's channels
stop at blue, so no bit ever lands in alpha; there is no alpha check. An RGBA word
holds a pixel's alpha too, and it's written back with the value it was uploaded with.

### Keep the word until the cursor leaves it

```ts
if (globalByteIndex >> 2 !== globalWordIndex) {
  output[globalWordIndex] = word;
  globalWordIndex = globalByteIndex >> 2;
  word = output[globalWordIndex];
}
```

`>> 2` turns a byte offset into a word index. The worker edits a local copy of the
word, and writes it back only when the cursor moves to another word, and once more
after the last bit. The cursor only moves forward, so each word is loaded and stored
once per block, however many of its bits change. With masks `[1, 2, 3]`, blue gets
two bits this way; [the worked example](gpu-bit-mapping.md#worked-example-rgba-masks-1-2-3)
shows that block.

No other worker writes these words, because the block's words are its own (see
[Blocks](gpu-bit-mapping.md#blocks)). Otherwise, two workers could each load a word,
set their own bit and store it, and the second store would erase the first.

### Set the bit

```ts
const streamByteIndex = streamBitIndex >> 3;
const streamByte = byteOfWord(stream[streamByteIndex >> 2], streamByteIndex & 3);
const streamBit = bitOfByte(streamByte, streamBitIndex & 7);
const byte = setBitPlane(byteOfWord(word, globalByteIndex & 3), plane, streamBit);
word = withByte(word, globalByteIndex & 3, byte);
```

The payload is packed into words too, so fetching a bit takes two steps: the word,
then the byte within it. `& 3` picks the byte within the output word.

### Move the cursor

```ts
globalPixelIndex = globalPixelIndex + params.slotStrideWholePixels;
slot = slot + params.slotStrideLeftoverSlots;
if (slot >= params.slotsPerPixel) {
  slot = slot - params.slotsPerPixel;
  globalPixelIndex = globalPixelIndex + 1;
}
```

Each bit moves the cursor `slotStride` slots on. The host has split the slot stride
into whole pixels and leftover slots, so the step is two additions and, when the slot
passes the end of its pixel, a carry. With the default `slotStride` of 1, the step is
just the next slot. This is the same cursor as `embedBytes` on the CPU.

## The extract kernel

An extract worker owns payload words rather than image words. It asks which carrier
bits make up its payload, rather than which payload bits go into its pixels.

### The loops

```ts
for (localWordIndex = 0 .. wordsPerBlock)   // each output word
  for (subByteIndex = 0 .. 4)               // its 4 bytes
    for (bitFromMsb = 0 .. 8)               // each byte's 8 bits, most significant first
```

### A cursor instead of a formula

Extract produces bits in order, and consecutive bits come from slots `slotStride`
apart. Finding the pixel for bit _n_ directly would take
`floor(n * slotStride / slotsPerPixel)`, the division the kernels avoid. So extract
keeps a cursor and moves it the same way the embed kernel does:

```ts
let globalPixelIndex = params.startPixel + blockIndex * params.pixelsPerBlock;
let slot = params.startSlot;
...
globalPixelIndex = globalPixelIndex + params.slotStrideWholePixels;
slot = slot + params.slotStrideLeftoverSlots;
if (slot >= params.slotsPerPixel) {
  slot = slot - params.slotsPerPixel;
  globalPixelIndex = globalPixelIndex + 1;
}
```

The cursor belongs to one worker and starts from its block index, so extraction stays
parallel. The CPU's `extractBytes` walks the same cursor over the whole payload.

### Where the cursor starts

Decoding starts after the framing header, which the CPU has already read and checked.
The host computes the start, the only division in decode, and passes it to the kernel
as a uniform:

```
startBit             = startByte * 8
startGlobalSlotIndex = startBit * slotStride
startPixel           = floor(startGlobalSlotIndex / slotsPerPixel)
startSlot            = startGlobalSlotIndex mod slotsPerPixel
```

With RGBA, the default masks, a `slotStride` of 1 and the 7-byte FULL header (56
bits), the payload starts at pixel 18, slot 2. Its first byte comes from these slots:

![Payload byte 0 comes from B of pixel 18, R, G and B of pixels 19 and 20, and R of pixel 21](images/decode-harvest.svg)

### Read the bits

```ts
const channel = plan[2 * slot];
const plane = plan[2 * slot + 1];
const carrierByteIndex = globalPixelIndex * params.carrierChannels + channel;
const carrierByte = byteOfWord(carrier[carrierByteIndex >> 2], carrierByteIndex & 3);
const carrierBit = (carrierByte >> plane) & 1;
byte = byte | (carrierBit << (7 - bitFromMsb));
```

The bit at `plane` goes into the output byte, most significant first, in the order
embed wrote it. Each finished byte goes into the word with `withByte`, and each
finished word is written once:

```ts
if (globalWordIndex < params.numWords) {
  output[globalWordIndex] = word;
}
```

### Details

- Every block starts at the same slot. Block 1 starts at pixel 18 + 32 = 50, slot 2,
  like block 0, because a block is `lcm(32, slotsPerPixel / gcd(slotsPerPixel, slotStride))`
  bits: here 96 bits, which span 32 pixels of 3 slots and fill exactly 3 output words.
- Extract needs no end bound, so `DecodeParams` has no `totalBits`. The host sizes the
  output to the payload, and the readback keeps exactly the payload's bytes. The last
  block can read past the payload, and with a large `slotStride`, past the image; a
  read past the end of a buffer returns some value from it, or zero, and those bits are
  thrown away.

## The two kernels side by side

|                      | embed                                         | extract                                      |
| -------------------- | --------------------------------------------- | -------------------------------------------- |
| question             | where do my stream bits go?                   | which carrier bits make up my payload bytes? |
| a worker owns        | a block of stream bits, and its pixels' words | a block of payload words                     |
| positions come from  | a cursor, `slotStride` slots per bit          | a cursor, `slotStride` slots per bit         |
| block size           | whole pixels covering whole words             | whole pixels filling whole output words      |
| starts at            | the image's first pixel                       | after the header (`startPixel`, `startSlot`) |
| end bound            | `totalBits`                                   | none; the readback is sized to the payload   |
| the output starts as | the image, so alpha and the tail survive      | nothing; every output bit is written         |
| alpha                | never changed                                 | never read                                   |
| header               | added on the host before the dispatch         | read and checked on the CPU first            |
