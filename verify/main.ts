// Browser verification: does the GPU path actually compute the right bytes?
// Imports the BUILT artifact, so this also proves the tsup plugin baked the
// kernel metadata in correctly (i.e. that consumers get working shaders).
import {
  createLsbCodec,
  LsbCodec,
  CodecBackend,
  createPixelBuffer,
  Framing,
  slotStrideToFill,
  type PixelBuffer,
  type ChannelCount,
} from '../dist/index.js';

const out = document.getElementById('out')!;
const lines: string[] = [];
let pass = 0;
let fail = 0;

function log(msg: string, cls = '') {
  lines.push(cls ? `<span class="${cls}">${msg}</span>` : msg);
  out.innerHTML = lines.join('\n');
}
function check(name: string, ok: boolean, detail = '') {
  if (ok) {
    pass++;
    log(`  PASS  ${name}`, 'pass');
  } else {
    fail++;
    log(`  FAIL  ${name} ${detail}`, 'fail');
  }
}

function makeImage(w: number, h: number, channels: ChannelCount): PixelBuffer {
  const data = new Uint8ClampedArray(w * h * channels);
  for (let i = 0; i < data.length; i++) data[i] = (i * 37 + 11) & 0xff;
  return createPixelBuffer(data, w, h, channels);
}
const eq = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
};
const firstDiff = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  for (let i = 0; i < Math.min(a.length, b.length); i++)
    if (a[i] !== b[i]) return `@${i}: ${a[i]} vs ${b[i]}`;
  return `len ${a.length} vs ${b.length}`;
};

async function main() {
  log('=== environment ===', 'head');
  const gpu = (navigator as unknown as { gpu?: unknown }).gpu;
  log(`  navigator.gpu present: ${gpu != null}`);
  if (gpu == null) {
    log('  NO WEBGPU — aborting', 'fail');
    return;
  }
  const adapter = await (gpu as GPU).requestAdapter({ powerPreference: 'high-performance' });
  log(`  adapter: ${adapter ? 'acquired' : 'NONE'}`);
  if (adapter) {
    const info = (adapter as unknown as { info?: Record<string, string> }).info;
    if (info) log(`  ${JSON.stringify(info)}`);
  }

  const probe = await createLsbCodec({ minGpuBytes: 0 });
  log(`  codec.hasGpu: ${probe.hasGpu}`);
  log(`  backendFor(64x64 RGBA): ${probe.backendFor(makeImage(64, 64, 4))}`);
  if (!probe.hasGpu) {
    log('  NO DEVICE — aborting', 'fail');
    return;
  }

  const payload = new Uint8Array(Array.from({ length: 60 }, (_, i) => (i * 7 + 3) & 0xff));

  // name, width, height, channels, masks, framing, and the slot stride (default 1)
  type MatrixCase = [string, number, number, ChannelCount, readonly number[], Framing, number?];
  const matrix: MatrixCase[] = [
    ['RGBA default masks', 64, 64, 4, [1, 1, 1], Framing.FULL],
    ['RGB  default masks', 64, 64, 3, [1, 1, 1], Framing.FULL],
    ['RGBA masks [1,2,3]', 64, 64, 4, [1, 2, 3], Framing.FULL],
    ['RGB  masks [1,2,3]', 64, 64, 3, [1, 2, 3], Framing.FULL],
    ['RGBA all planes [255x3]', 64, 64, 4, [255, 255, 255], Framing.FULL],
    ['RGB  all planes [255x3]', 64, 64, 3, [255, 255, 255], Framing.FULL],
    ['RGBA red only [255,0,0]', 64, 64, 4, [255, 0, 0], Framing.FULL],
    ['RGBA framing LENGTH', 64, 64, 4, [1, 1, 1], Framing.LENGTH],
    ['RGBA framing RAW', 64, 64, 4, [1, 1, 1], Framing.RAW],
    ['RGB  partial block 63x63', 63, 63, 3, [1, 1, 1], Framing.FULL],
    ['RGB  partial block 65x31', 65, 31, 3, [1, 1, 1], Framing.FULL],
    ['RGBA odd size 37x53', 37, 53, 4, [1, 1, 1], Framing.FULL],
    ['RGBA large 512x512', 512, 512, 4, [1, 1, 1], Framing.FULL],
    // Carriers that exceeded maxComputeWorkgroupsPerDimension before the kernels
    // grid-strided. RGBA is one block per pixel, so 2048x2048 asked for 65,536
    // workgroups against a 65,535 limit, and 2560x2160 asks for 86,400.
    ['RGBA 2048x2048 (was over the dispatch limit)', 2048, 2048, 4, [1, 1, 1], Framing.FULL],
    ['RGBA 2560x2160 (well over the limit)', 2560, 2160, 4, [1, 1, 1], Framing.FULL],
    // Slot strides: stream bit j goes into global slot j * slotStride.
    ['RGBA slotStride 7', 64, 64, 4, [1, 1, 1], Framing.FULL, 7],
    ['RGB  slotStride 2', 64, 64, 3, [1, 1, 1], Framing.FULL, 2],
    ['RGBA slotStride 3 (shares a factor)', 64, 64, 4, [1, 1, 1], Framing.FULL, 3],
    ['RGBA masks [1,2,3] slotStride 6', 64, 64, 4, [1, 2, 3], Framing.FULL, 6],
    ['RGB  all planes slotStride 25', 64, 64, 3, [255, 255, 255], Framing.FULL, 25],
    ['RGB  partial block 63x63 slotStride 7', 63, 63, 3, [1, 1, 1], Framing.FULL, 7],
    ['RGBA framing RAW slotStride 11', 64, 64, 4, [1, 1, 1], Framing.RAW, 11],
  ];

  for (const [name, w, h, channels, channelMasks, framing, slotStride] of matrix) {
    log(`=== ${name} ===`, 'head');
    const image = makeImage(w, h, channels);
    const opts = { channelMasks, framing, slotStride };
    const cpu = new LsbCodec(opts);
    const gpuCodec = await createLsbCodec({ ...opts, minGpuBytes: 0 });

    check('picks GPU backend', gpuCodec.backendFor(image) === CodecBackend.GPU);

    try {
      const gEnc = await gpuCodec.encode(image, payload);
      const cEnc = await cpu.encode(image, payload);
      check('GPU encode === CPU encode', eq(gEnc.data, cEnc.data), firstDiff(gEnc.data, cEnc.data));

      if (channels === 4) {
        let alphaOk = true;
        for (let i = 3; i < image.data.length; i += 4)
          if (gEnc.data[i] !== image.data[i]) {
            alphaOk = false;
            break;
          }
        check('alpha byte-exact', alphaOk);
      }
      let inputOk = true;
      for (let i = 0; i < image.data.length; i++)
        if (image.data[i] !== ((i * 37 + 11) & 0xff)) {
          inputOk = false;
          break;
        }
      check('input not mutated', inputOk);

      const expect = framing === Framing.RAW ? payload : payload;
      const gDec = await gpuCodec.decode(gEnc);
      const cDec = await cpu.decode(cEnc);
      if (framing === Framing.RAW) {
        check('GPU decode prefix === payload', eq(gDec.slice(0, payload.length), expect));
        check('GPU decode === CPU decode', eq(gDec, cDec), firstDiff(gDec, cDec));
      } else {
        check('GPU round-trip', eq(gDec, expect), firstDiff(gDec, expect));
        check('GPU decode === CPU decode', eq(gDec, cDec), firstDiff(gDec, cDec));
        const cross1 = await cpu.decode(gEnc);
        check('CPU decodes GPU output', eq(cross1, expect), firstDiff(cross1, expect));
        const cross2 = await gpuCodec.decode(cEnc);
        check('GPU decodes CPU output', eq(cross2, expect), firstDiff(cross2, expect));
      }
    } catch (err) {
      check('no exception', false, String(err));
    }
  }

  log('=== empty and full payloads ===', 'head');
  try {
    const image = makeImage(64, 64, 4);
    const g = await createLsbCodec({ minGpuBytes: 0 });
    const c = new LsbCodec();
    const empty = new Uint8Array(0);
    check('empty payload round-trip', eq(await g.decode(await g.encode(image, empty)), empty));
    const cap = g.capacity(image);
    const full = new Uint8Array(cap).map((_, i) => (i * 13) & 0xff);
    const gFull = await g.encode(image, full);
    check('exact-capacity encode matches CPU', eq(gFull.data, (await c.encode(image, full)).data));
    check('exact-capacity round-trip', eq(await g.decode(gFull), full));
  } catch (err) {
    check('no exception', false, String(err));
  }

  log('=== slotStrideToFill on a large image ===', 'head');
  try {
    // 2048x2048 RGBA with a 64 KiB payload: the slot stride spreads it to the bottom.
    const image = makeImage(2048, 2048, 4);
    const big = new Uint8Array(64 * 1024).map((_, i) => (i * 131 + 7) & 0xff);
    const slotStride = slotStrideToFill(image, big.length);
    log(`  slotStrideToFill: ${slotStride}`);
    const g = await createLsbCodec({ slotStride, minGpuBytes: 0 });
    const c = new LsbCodec({ slotStride });
    check('picks GPU backend', g.backendFor(image) === CodecBackend.GPU);
    const gEnc = await g.encode(image, big);
    const cEnc = await c.encode(image, big);
    check('GPU encode === CPU encode', eq(gEnc.data, cEnc.data), firstDiff(gEnc.data, cEnc.data));
    const gDec = await g.decode(gEnc);
    check('GPU round-trip', eq(gDec, big), firstDiff(gDec, big));
  } catch (err) {
    check('no exception', false, String(err));
  }

  log(`\n=== RESULT: ${pass} passed, ${fail} failed ===`, fail ? 'fail' : 'pass');
  document.title = fail ? `FAIL ${fail}` : `PASS ${pass}`;
}

main().catch((e) => {
  log(`FATAL ${String(e)}\n${(e as Error).stack ?? ''}`, 'fail');
});
