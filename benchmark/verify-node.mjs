// Headless proof that the GPU backend runs correctly in Node via Dawn: GPU output
// must be byte-identical to the CPU codec, and every call must free the GPU buffers
// it creates. Run with `pnpm verify:node`, which builds first so the TGSL kernels
// carry their compiled metadata (importing src/ directly would skip the
// unplugin-typegpu transform and the kernels would fail).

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

// Count the GPU buffers that are alive, by wrapping the device's createBuffer and each
// new buffer's destroy. TypeGPU creates its buffers through the same device, so every
// buffer a call makes is counted, and a call that frees them all leaves the count as
// it found it.
let liveBuffers = 0;
const createBuffer = device.createBuffer.bind(device);
device.createBuffer = (descriptor) => {
  const buffer = createBuffer(descriptor);
  const destroy = buffer.destroy.bind(buffer);
  let destroyed = false;
  buffer.destroy = () => {
    if (!destroyed) {
      destroyed = true;
      liveBuffers--;
    }
    destroy();
  };
  liveBuffers++;
  return buffer;
};

let passed = 0;
let failed = 0;
for (const [name, width, height, channels] of CASES) {
  const image = makeCarrierImage(width, height, channels);
  const gpuCodec = await createLsbCodec({ gpu: device, minGpuBytes: 0 });
  const cpuCodec = new LsbCodec();
  const backend = gpuCodec.backendFor(image);
  const buffersBefore = liveBuffers;
  const encoded = await gpuCodec.encode(image, payload);
  const roundTrips = equalBytes(await gpuCodec.decode(encoded), payload);
  const freesBuffers = liveBuffers === buffersBefore;
  const matchesCpu = equalBytes(encoded.data, (await cpuCodec.encode(image, payload)).data);
  // A fallback would pass both byte checks trivially, since the "GPU" output would be
  // the CPU's own. So a case only counts if it really ran on the GPU.
  const ok = backend === CodecBackend.GPU && matchesCpu && roundTrips && freesBuffers;
  console.log(
    `  ${ok ? 'PASS' : 'FAIL'}  ${name}  (backend=${backend}, encode==CPU=${matchesCpu}, round-trip=${roundTrips}, buffers freed=${freesBuffers})`,
  );
  if (ok) {
    passed++;
  } else {
    failed++;
  }
}

// Many large calls through one codec. Each round trip hides a different payload, so a
// call that reused state from an earlier one would decode the wrong bytes. Each must
// also free every GPU buffer it creates, and every tenth encode must match the CPU's.
const STRESS_SIDE = 2048;
const STRESS_ROUND_TRIPS = 100;
const STRESS_CPU_CHECK_EVERY = 10;
const stressImage = makeCarrierImage(STRESS_SIDE, STRESS_SIDE, 4);
const stressCodec = await createLsbCodec({ gpu: device, minGpuBytes: 0 });
const stressCpuCodec = new LsbCodec();

/** A different payload for each round trip: 1 byte to 64 KiB, with different contents. */
function stressPayload(roundTrip) {
  const bytes = new Uint8Array(1 + ((roundTrip * 7919) % 65536));
  for (let i = 0; i < bytes.length; i++) {
    bytes[i] = (i * 131 + roundTrip * 17) & 0xff;
  }
  return bytes;
}

const stressStarted = performance.now();
let stressFailure =
  stressCodec.backendFor(stressImage) === CodecBackend.GPU ? null : 'fell back to the CPU';
for (let roundTrip = 0; stressFailure === null && roundTrip < STRESS_ROUND_TRIPS; roundTrip++) {
  const roundTripPayload = stressPayload(roundTrip);
  const buffersBefore = liveBuffers;
  const encoded = await stressCodec.encode(stressImage, roundTripPayload);
  const decoded = await stressCodec.decode(encoded);
  if (liveBuffers !== buffersBefore) {
    stressFailure = `round trip ${roundTrip} didn't free ${liveBuffers - buffersBefore} of its GPU buffers`;
  } else if (!equalBytes(decoded, roundTripPayload)) {
    stressFailure = `round trip ${roundTrip} decoded the wrong payload`;
  } else if (
    roundTrip % STRESS_CPU_CHECK_EVERY === 0 &&
    !equalBytes(encoded.data, (await stressCpuCodec.encode(stressImage, roundTripPayload)).data)
  ) {
    stressFailure = `round trip ${roundTrip} encoded differently from the CPU`;
  }
}
const stressSeconds = ((performance.now() - stressStarted) / 1000).toFixed(1);
const stressName = `${STRESS_ROUND_TRIPS} round trips of ${STRESS_SIDE}x${STRESS_SIDE} RGBA through one codec`;
console.log(
  stressFailure === null
    ? `  PASS  ${stressName} (${stressSeconds} s)`
    : `  FAIL  ${stressName}: ${stressFailure}`,
);
if (stressFailure === null) {
  passed++;
} else {
  failed++;
}

// Losing the device: destroying it resolves device.lost, and from then on the codec must
// run every call on the CPU, with the same output. This comes last, since it ends the device.
const lossImage = makeCarrierImage(256, 256, 4);
const lossCodec = await createLsbCodec({ gpu: device, minGpuBytes: 0 });
device.destroy();
await device.lost;
const lossEncoded = await lossCodec.encode(lossImage, payload);
const lossOk =
  !lossCodec.hasGpu &&
  equalBytes(lossEncoded.data, (await new LsbCodec().encode(lossImage, payload)).data) &&
  equalBytes(await lossCodec.decode(lossEncoded), payload);
console.log(`  ${lossOk ? 'PASS' : 'FAIL'}  falls back to the CPU once the device is lost`);
if (lossOk) {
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
