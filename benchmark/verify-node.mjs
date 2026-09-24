// Headless proof that the GPU backend runs correctly in Node via Dawn: GPU output
// must be byte-identical to the CPU codec. Run with `pnpm verify:node`, which
// builds first so the TGSL kernels carry their compiled metadata (importing src/
// directly would skip the unplugin-typegpu transform and the kernels would fail).

import { getDawnDevice, releaseDawnDevice, formatIdentity } from './device.mjs';
import { createLsbCodec, LsbCodec, createPixelBuffer, Backend } from '../dist/index.js';

const makeImage = (width, height, channels) => {
  const data = new Uint8ClampedArray(width * height * channels);
  for (let i = 0; i < data.length; i++) data[i] = (i * 37 + 11) & 0xff;
  return createPixelBuffer(data, width, height, channels);
};
const equal = (a, b) => a.length === b.length && a.every((value, i) => value === b[i]);

const payload = new Uint8Array([0x53, 0x74, 0x65, 0x67, 0x6f, 0x21]); // "Stego!"
const CASES = [
  ['RGBA 64x64', 64, 64, 4],
  ['RGB  63x63 (partial block)', 63, 63, 3],
  ['RGBA 256x256', 256, 256, 4],
];

const { device, identity } = await getDawnDevice();
console.log('adapter:', formatIdentity(identity));

let passed = 0;
let failed = 0;
for (const [name, width, height, channels] of CASES) {
  const image = makeImage(width, height, channels);
  const gpu = await createLsbCodec({ gpu: device, minGpuBytes: 0 });
  const cpu = new LsbCodec();
  const backend = gpu.backendFor(image);
  const encoded = await gpu.encode(image, payload);
  const matchesCpu = equal(encoded.data, (await cpu.encode(image, payload)).data);
  const roundTrips = equal(await gpu.decode(encoded), payload);
  // A fallback would pass both byte checks trivially, since the "GPU" output would be
  // the CPU's own. So a case only counts if it really ran on the GPU.
  const ok = backend === Backend.GPU && matchesCpu && roundTrips;
  console.log(
    `  ${ok ? 'PASS' : 'FAIL'}  ${name}  (backend=${backend}, encode==CPU=${matchesCpu}, round-trip=${roundTrips})`,
  );
  if (ok) {
    passed++;
  } else {
    failed++;
  }
}

console.log(`\nRESULT: ${passed} passed, ${failed} failed`);

// Release the GPU device rather than calling process.exit(): a live Dawn device
// keeps handles open and Node would never exit on its own. Setting exitCode lets
// the process end naturally with the right status once everything is flushed.
releaseDawnDevice();
process.exitCode = failed === 0 ? 0 : 1;
