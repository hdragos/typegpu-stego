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

| buffer    | access     | contents                                                      |
| --------- | ---------- | ------------------------------------------------------------- |
| `carrier` | read-only  | the image, packed into 32-bit words                           |
| `stream`  | read-only  | the framed payload (embed only)                               |
| `plan`    | read-only  | the slots, flattened: `[channel, plane, channel, plane, ...]` |
| `output`  | read-write | a copy of the image (embed) or the payload (extract)          |
| `params`  | uniform    | sizes and offsets computed on the host                        |

Both kernels run inside the
[grid-stride loop](gpu-parallelization.md#the-grid-stride-loop): each worker handles a
block, then jumps ahead by the total number of workers. The code below is one pass of
that loop, which is one block.

## The embed kernel

For each byte of its block, the worker works out which payload bits belong there, sets
them, and writes the byte back.

### Copy the block

```ts
for (localWordIndex = 0 .. wordsPerBlock) {
  const globalWordIndex = blockFirstWordIndex + localWordIndex;
  if (globalWordIndex < params.numWords) {
    output[globalWordIndex] = carrier[globalWordIndex];
  }
}
```

The worker first copies its words into the output, so anything the kernel doesn't
change, alpha and everything past the payload, keeps its value. The rest of the kernel
edits this copy, which no other worker touches.

### The loops

```ts
for (localPixelIndex = 0 .. pixelsPerBlock)    // each pixel in the block
  for (channel = 0 .. EMBEDDABLE_CHANNELS)     // R, G, B
    for (slot = 0 .. slotsPerPixel)            // each slot of the pixel
```

The channel loop stops after blue, so the code never reaches alpha; there is no alpha
check.

### Find the byte

```ts
const localByteIndex = localPixelIndex * params.carrierChannels + channel;
const globalByteIndex = blockFirstWordIndex * BYTES_PER_WORD + localByteIndex;
if (globalByteIndex >= params.totalBytes) continue;

const globalWordIndex = blockFirstWordIndex + (localByteIndex >> 2);
if (globalWordIndex >= params.numWords) continue;
let byte = byteOfWord(output[globalWordIndex], localByteIndex & 3);
```

The byte offset multiplies by `carrierChannels`, 3 or 4, not by
`EMBEDDABLE_CHANNELS`, so the same code handles RGB and RGBA. `>> 2` and `& 3` split
the offset into a word and a byte within it. The guards skip bytes past the end of the
image, which the last block can reach because the block count is rounded up.

### Set the payload bits

```ts
for (slot = 0 .. slotsPerPixel) {
  if (plan[2 * slot] !== channel) continue;
  const streamBitIndex = globalPixelIndex * params.slotsPerPixel + slot;
  if (streamBitIndex >= params.totalBits) continue;

  const streamByteIndex = streamBitIndex >> 3;
  const streamByte = byteOfWord(stream[streamByteIndex >> 2], streamByteIndex & 3);
  const streamBit = bitOfByte(streamByte, streamBitIndex & 7);
  const plane = plan[2 * slot + 1];
  byte = setBitPlane(byte, plane, streamBit);
}

output[globalWordIndex] = withByte(output[globalWordIndex], localByteIndex & 3, byte);
```

`streamBitIndex` is the formula from [gpu-bit-mapping.md](gpu-bit-mapping.md). The
payload is packed into words too, so fetching a bit takes two steps: the word, then the
byte within it. Past the end of the payload the guard skips the slot, so the carrier
keeps its original bit.

All the bits for one byte are set in a local variable, then the byte is written once.
Two separate read-modify-write cycles could let the second erase the first. With masks
`[1, 2, 3]`, blue gets two bits this way;
[the worked example](gpu-bit-mapping.md#worked-example-rgba-masks-1-2-3) shows that
block.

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

Extract produces bits in order, and consecutive bits come from consecutive slots,
rolling into the next pixel when a pixel's slots run out. Finding the pixel for bit
_n_ directly would take `floor(n / slotsPerPixel)`, the division the kernels avoid. So
extract keeps a cursor and moves it one slot at a time:

```ts
let globalPixelIndex = params.startPixel + blockIndex * params.pixelsPerBlock;
let slot = params.startSlot;
...
slot = slot + 1;
if (slot >= params.slotsPerPixel) {
  slot = 0;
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
startPixel = floor(startByte * 8 / slotsPerPixel)
startSlot  = (startByte * 8) mod slotsPerPixel
```

With RGBA, the default masks and the 7-byte FULL header (56 bits), the payload starts
at pixel 18, slot 2. Its first byte comes from these slots:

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
  like block 0, because `pixelsPerBlock` comes from `lcm(slotsPerPixel, 32)`: 32
  pixels of 3 slots make 96 bits, exactly 3 output words.
- Extract needs no end bound, so `DecodeParams` has no `totalBits`. The host sizes the
  output to the payload, and the readback keeps exactly the payload's bytes.

## The two kernels side by side

|                        | embed                                        | extract                                      |
| ---------------------- | -------------------------------------------- | -------------------------------------------- |
| question               | which payload bits go into my carrier bytes? | which carrier bits make up my payload bytes? |
| a worker owns          | a block of image words                       | a block of payload words                     |
| positions come from    | a formula, per byte                          | a cursor, one slot at a time                 |
| block size             | `lcm(carrierChannels, 4)` bytes              | `lcm(slotsPerPixel, 32)` bits                |
| starts at              | the image's first byte                       | after the header (`startPixel`, `startSlot`) |
| end bound              | `totalBits` and `totalBytes`                 | none; the readback is sized to the payload   |
| copies the input first | yes, so alpha and the tail survive           | no; every output bit is written              |
| alpha                  | never visited                                | never read                                   |
| header                 | added on the host before the dispatch        | read and checked on the CPU first            |
