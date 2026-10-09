// Headless proof that the GPU backend runs correctly in Node via Dawn: GPU output
// must be byte-identical to the CPU codec. Run with `pnpm verify:node`, which
// builds first so the TGSL kernels carry their compiled metadata (importing src/
// directly would skip the unplugin-typegpu transform and the kernels would fail).

import { getDawnDevice, releaseDawnDevice, formatIdentity } from './device.mjs';
import { makeCarrierImage, equalBytes } from './fixtures.mjs';
import { createLsbCodec, LsbCodec, CodecBackend } from '../dist/index.js';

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
  const image = makeCarrierImage(width, height, channels);
  const gpuCodec = await createLsbCodec({ gpu: device, minGpuBytes: 0 });
  const cpuCodec = new LsbCodec();
  const backend = gpuCodec.backendFor(image);
  const encoded = await gpuCodec.encode(image, payload);
  const matchesCpu = equalBytes(encoded.data, (await cpuCodec.encode(image, payload)).data);
  const roundTrips = equalBytes(await gpuCodec.decode(encoded), payload);
  // A fallback would pass both byte checks trivially, since the "GPU" output would be
  // the CPU's own. So a case only counts if it really ran on the GPU.
  const ok = backend === CodecBackend.GPU && matchesCpu && roundTrips;
  console.log(
    `  ${ok ? 'PASS' : 'FAIL'}  ${name}  (backend=${backend}, encode==CPU=${matchesCpu}, round-trip=${roundTrips})`,
  );
  if (ok) {
    passed++;
  } else {
    failed++;
  }
}

// Many large calls through one codec: each call must free its buffers, and nothing
// may go wrong after the first call.
const STRESS_SIDE = 2048;
const STRESS_ROUND_TRIPS = 100;
const stressImage = makeCarrierImage(STRESS_SIDE, STRESS_SIDE, 4);
const stressCodec = await createLsbCodec({ gpu: device, minGpuBytes: 0 });
const stressStarted = performance.now();
let stressOk = stressCodec.backendFor(stressImage) === CodecBackend.GPU;
for (let roundTrip = 0; stressOk && roundTrip < STRESS_ROUND_TRIPS; roundTrip++) {
  const encoded = await stressCodec.encode(stressImage, payload);
  stressOk = equalBytes(await stressCodec.decode(encoded), payload);
}
const stressSeconds = ((performance.now() - stressStarted) / 1000).toFixed(1);
console.log(
  `  ${stressOk ? 'PASS' : 'FAIL'}  ${STRESS_ROUND_TRIPS} round trips of ${STRESS_SIDE}x${STRESS_SIDE} RGBA through one codec (${stressSeconds} s)`,
);
if (stressOk) {
  passed++;
} else {
  failed++;
}

console.log(`\nRESULT: ${passed} passed, ${failed} failed`);

// Release the GPU device rather than calling process.exit(): a live Dawn device
// keeps handles open and Node would never exit on its own. Setting exitCode lets
// the process end naturally with the right status once everything is flushed.
releaseDawnDevice();
process.exitCode = failed === 0 ? 0 : 1;
