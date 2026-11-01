// Headless proof that the GPU backend runs correctly in Node via Dawn: GPU output
// must be byte-identical to the CPU codec, and every call must free the GPU buffers
// it creates. Run with `pnpm verify:node`, which builds first so the TGSL kernels
// carry their compiled metadata (importing src/ directly would skip the
// unplugin-typegpu transform and the kernels would fail).

import { getDawnDevice, releaseDawnDevice, formatIdentity } from './device.mjs';
import { makeCarrierImage, equalBytes } from './fixtures.mjs';
import {
  createLsbCodec,
  LsbCodec,
  CodecBackend,
  Framing,
  pixelStrideToFill,
} from '../dist/index.js';

const payload = new Uint8Array([0x53, 0x74, 0x65, 0x67, 0x6f, 0x21]); // "Stego!"

/** A payload of `length` bytes whose contents depend on `seed`. */
function patternedPayload(length, seed) {
  const bytes = new Uint8Array(length);
  for (let i = 0; i < bytes.length; i++) {
    bytes[i] = (i * 131 + seed * 17) & 0xff;
  }
  return bytes;
}

// Each case encodes `payload` (default "Stego!") with `options` (default none). A case
// with `strideToFill` also passes the stride pixelStrideToFill gives for its payload.
const CASES = [
  { name: 'RGBA 64x64', width: 64, height: 64, channels: 4 },
  { name: 'RGB  63x63 (partial block)', width: 63, height: 63, channels: 3 },
  { name: 'RGBA 256x256', width: 256, height: 256, channels: 4 },
  {
    name: 'RGB  63x63, stride 2',
    width: 63,
    height: 63,
    channels: 3,
    options: { pixelStride: 2 },
  },
  {
    name: 'RGBA 64x64, stride 37, masks [1, 2, 3]',
    width: 64,
    height: 64,
    channels: 4,
    options: { pixelStride: 37, channelMasks: [1, 2, 3] },
  },
  {
    name: 'RGBA 256x256, stride 1000',
    width: 256,
    height: 256,
    channels: 4,
    options: { pixelStride: 1000 },
  },
  {
    // Reaches pixel 0 only, and exercises the cap on the stride the kernels multiply by.
    name: 'RGBA 64x64, stride past the image, RAW, every plane',
    width: 64,
    height: 64,
    channels: 4,
    options: {
      pixelStride: Number.MAX_SAFE_INTEGER,
      framing: Framing.RAW,
      channelMasks: [255, 255, 255],
    },
    payload: payload.subarray(0, 3),
  },
  {
    name: 'RGB  255x255, stride that fills the image with 2 KiB',
    width: 255,
    height: 255,
    channels: 3,
    payload: patternedPayload(2048, 1),
    strideToFill: true,
  },
  {
    name: 'RGBA 2048x2048, stride that fills the image with 64 KiB',
    width: 2048,
    height: 2048,
    channels: 4,
    payload: patternedPayload(65536, 2),
    strideToFill: true,
  },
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
for (const testCase of CASES) {
  const { name, width, height, channels } = testCase;
  const casePayload = testCase.payload ?? payload;
  const image = makeCarrierImage(width, height, channels);
  const options = testCase.strideToFill
    ? {
        ...testCase.options,
        pixelStride: pixelStrideToFill(image, casePayload.length, testCase.options),
      }
    : (testCase.options ?? {});
  const gpuCodec = await createLsbCodec({ ...options, gpu: device, minGpuBytes: 0 });
  const cpuCodec = new LsbCodec(options);
  const backend = gpuCodec.backendFor(image);
  const buffersBefore = liveBuffers;
  const encoded = await gpuCodec.encode(image, casePayload);
  const roundTrips = equalBytes(await gpuCodec.decode(encoded), casePayload);
  const freesBuffers = liveBuffers === buffersBefore;
  const matchesCpu = equalBytes(encoded.data, (await cpuCodec.encode(image, casePayload)).data);
  // A fallback would pass both byte checks trivially, since the "GPU" output would be
  // the CPU's own. So a case only counts if it really ran on the GPU.
  const ok = backend === CodecBackend.GPU && matchesCpu && roundTrips && freesBuffers;
  const stride = options.pixelStride === undefined ? '' : `stride=${options.pixelStride}, `;
  console.log(
    `  ${ok ? 'PASS' : 'FAIL'}  ${name}  (${stride}backend=${backend}, encode==CPU=${matchesCpu}, round-trip=${roundTrips}, buffers freed=${freesBuffers})`,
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
  return patternedPayload(1 + ((roundTrip * 7919) % 65536), roundTrip);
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
