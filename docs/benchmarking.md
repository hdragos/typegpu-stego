# Benchmarking

When the GPU backend first ran, it was 5 to 23 times slower than the CPU at every
carrier size. These benchmarks track that gap (#18), and tell us from which carrier
size the GPU is worth using. Since #23 and #27, on an M2 Pro, the GPU is about even
with the CPU at 512 KiB and faster above that, once a codec has compiled its kernels.

Two things are measured: speed and memory. Each is described below: what it
measures, why we measure it, and how. The results are read by people, in a Markdown
report, and by development agents, which compare a run against a baseline to see
whether a change helped.

## The benchmarks

### Speed

**What.** How long one encode or decode call takes on the CPU and on the GPU, for
carrier images from 64 KiB to 1 MiB (up to 4 MiB in the full profile). The result is
the median time in milliseconds, and the GPU's speedup over the CPU: above 1 the GPU
is faster, below 1 it is slower. From those, the report reads off the smallest
carrier from which the GPU is faster at every larger size, which is the value
`DEFAULT_MIN_GPU_BYTES` should be set from.

**Why.** It shows from which carrier size switching to the GPU pays off, and whether
a change to the GPU path made it faster. On an M2 Pro, with default settings, the GPU
is about as fast as the CPU at 512 KiB, and about 1.5 times as fast at 1 MiB, the
largest size in the quick profile.

**How.** Each case first runs once on both backends, to check that the GPU output
matches the CPU's byte for byte. That run also compiles the GPU kernel, so the
timings are for a codec that has already run once: a codec's first GPU encode and
first GPU decode each take longer, because they compile their kernel. Then come 2
untimed warm-up rounds and 7 timed rounds. Within each round the CPU and GPU calls
alternate, so a change in the machine's speed (heat, background work) affects both
equally. The median of the 7 is kept, because a single garbage-collection pause
would skew an average.

### Memory

**What.** How many bytes one encode or decode call allocates, shown as a multiple of
the carrier's size: 1.0 means the call allocated about one copy of the image.

**Why.** It shows where the GPU path's time goes. Before #23, the GPU path allocated
the equivalent of 36 to 47 copies of the carrier per encode, and 22 to 31 per decode,
all in JavaScript, converting the image between typed arrays and plain arrays of
numbers. That conversion was most of its cost. Since #23 and #27 it allocates 2 to 3
copies per encode and 1 to 2 per decode. The CPU path allocates about one copy per
encode, and a tenth of one per decode, which only allocates the payload.

**How.** Before each measurement, garbage is collected until memory stops changing:
`gc()` returns before typed-array memory is actually released, so measuring too early
undercounts the call. Then memory is read, one call runs, and memory is read again.
The growth is counted in two places: `arrayBuffers`, where typed arrays keep their
data, and the JavaScript heap, for plain arrays of numbers. This is repeated 5 times
and the median kept.

## Running them

Check correctness on the machine first (see [Check correctness first](#check-correctness-first)),
then run:

```bash
pnpm benchmark                     # quick profile
pnpm benchmark -- --profile full   # every combination
```

This writes `benchmark/results/<profile>.json` and a Markdown report next to it.
Results are gitignored: they only mean something on the machine that produced them.

`quick` takes seconds and is meant to be rerun constantly, by a person iterating or by
an agent checking a change. `full` covers both channel counts, two mask sets, seven
sizes and two payload sizes, for a release.

A case fails when the GPU output differs from the CPU's, or when the GPU codec fell
back to the CPU, since a fallback would pass the byte check by producing the CPU's own
output. Failed cases are listed in the result file and the report, left out of the
measurements, and make the run exit non-zero.

### Comparing against a baseline

Save a baseline once, on the code you want to compare against, then compare any later
run with it:

```bash
pnpm benchmark -- --out benchmark/results/baseline.json   # before the change
pnpm benchmark                                            # after the change
pnpm benchmark:compare -- benchmark/results/baseline.json benchmark/results/quick.json
```

It reports, per case, whether speed and memory **improved**, **regressed**, or stayed
**unchanged**. The exit code is the verdict, so an agent can act on it directly:

| exit | meaning                                                                |
| ---- | ---------------------------------------------------------------------- |
| 0    | nothing regressed                                                      |
| 1    | at least one metric regressed                                          |
| 2    | the files can't be compared: different schema or environment, bad data |
| 3    | the current run is incomplete: cases failed or are missing from it     |

An incomplete run outranks a regression: the cases it lost can't be vouched for.

The threshold is noise-aware. A change must clear both a 5% floor and twice that
metric's relative spread in that case, measured separately for speed and for memory,
so a jittery case has to move further than a stable one before anything is claimed
about it.

A comparison is refused (exit 2) when the adapter, the platform, or the typegpu and
webgpu versions differ between the two files. A number measured on other hardware is
a different experiment, not a regression. A missing or malformed number is refused
the same way, rather than read as a regression.

### Known limits

- Large calls usually trigger a garbage collection partway through, which frees some
  of the call's own heap intermediates, so the heap part of the memory figure is net
  growth rather than a strict total. It happens the same way on every run, so the
  figure still compares cleanly between runs. The memory benchmark needs
  `--expose-gc`; `pnpm benchmark` passes it, and the run refuses to start without it.
- Speed thresholds come from the spread _within_ one run. Noise _between_ runs is not
  captured yet, so an occasional false "regressed" on speed is possible.
- The "GPU faster from" size is only as precise as the step between measured sizes.
- VRAM is not observable: WebGPU has no API for it.
- Timing is wall-clock around the public API. That is what a caller pays, but it can't
  say where inside a GPU call the time goes.

## Setup: running the GPU in Node

The benchmarks run headless in Node, using [Dawn](https://dawn.googlesource.com/dawn)
for WebGPU, on an Apple (M2) or an NVIDIA (RTX) machine.

### Why Node + Dawn, not the browser

- **Scriptable**, with no browser automation.
- **Measures host memory** (`process.memoryUsage`), which a browser can't.
- **Close to Chrome.** Chrome uses Dawn too, so the numbers reflect Chrome on each
  platform (Metal on the Mac, D3D12 or Vulkan on the RTX). They don't reflect
  Safari, which has its own WebGPU implementation.

The browser harness in `verify/` remains the way to check real browser overhead and
Safari when that matters.

### Install

It's one devDependency, `webgpu`. Its package includes a prebuilt Dawn binary for each
supported platform, so `pnpm install` needs no download or compile step:

| platform            | bundled prebuilt   | Dawn backend |
| ------------------- | ------------------ | ------------ |
| macOS (arm64 / x64) | `darwin-universal` | Metal        |
| Windows x64         | `win32-x64`        | D3D12        |
| Linux x64           | `linux-x64`        | Vulkan       |
| Linux arm64         | `linux-arm64`      | Vulkan       |

Windows and Linux are covered on x64 only, which suits a desktop RTX machine. The
package picks the right binary when it loads. On macOS its postinstall step only
removes a Gatekeeper quarantine flag, which a command-line install doesn't set, so
`webgpu` doesn't need to be in `onlyBuiltDependencies`.

At run time it needs a real GPU driver, and nothing, such as a sandbox, blocking
access to the GPU.

### Check correctness first

Always confirm correctness before trusting any timing:

```bash
pnpm verify:node
```

This builds the library and runs `benchmark/verify-node.mjs`. It checks that the GPU
codec really ran on the GPU, that its output is byte-identical to the CPU codec's
across RGBA, RGB and a partial block, and that every call frees every GPU buffer it
creates. Then it runs 100 round trips of a 2048x2048 image through one codec, each
with a different payload, and checks the same things. Last, it destroys the device
and checks that the codec falls back to the CPU. It prints the adapter it ran on and
exits non-zero on any failure. On an M2 Pro it reports `apple/apple-m2-pro (metal-3)`
and passes 5/5.

### Acquiring the device

All Node tooling gets its device from `benchmark/device.mjs`:

```js
import { getDawnDevice, releaseDawnDevice, formatIdentity } from './device.mjs';

const { device, identity } = await getDawnDevice(); // hardware, high-performance
console.log(formatIdentity(identity));
// const { device } = await getDawnDevice({ backend: 'vulkan' }); // pin a backend

releaseDawnDevice(); // required — see below
```

`getDawnDevice` also installs WebGPU's global constants, which Node lacks and TypeGPU
needs. It keeps Dawn's GPU instance alive for the life of the process, because the
instance must outlive every device made from it. It reuses one device across calls,
and it refuses a software adapter, whose timings would be meaningless.

Call `releaseDawnDevice()` when the script is done. A live Dawn device keeps Node
from exiting, so a script that just ends would hang. To report a failure, set
`process.exitCode` rather than calling `process.exit()`, which can drop pending
output.

Inject the returned device into the codec the same way any consumer would:
`createLsbCodec({ gpu: device })`.

### Per-platform notes

- **macOS (M2):** Metal. Verified — `pnpm verify:node` passes 5/5.
- **NVIDIA RTX:** Windows uses D3D12, Linux uses Vulkan. The prebuilt is bundled, so
  setup is the same `pnpm install`. If a machine exposes more than one backend, pin
  it — `getDawnDevice({ backend: 'd3d12' })` or `{ backend: 'vulkan' }` — and record
  which, since the two can give different numbers.

  Not verified yet: nothing in this repository has run on an NVIDIA GPU, so this
  setup comes from the package contents. On the first RTX run, run
  `pnpm verify:node` first, then check two things:

  1. The software-adapter guard throws on a machine without a usable GPU. It has
     never been triggered, because Dawn on the Mac ignores `forceFallbackAdapter`.
  2. Which backend Dawn picks by default, and that the `backend` option overrides
     it.

### Reproducibility

For an M2-vs-RTX comparison to mean anything:

- pin the `webgpu` and Node versions, and record both;
- record the full adapter identity per run (`formatIdentity` gives it);
- run on hardware only — the software-adapter guard enforces this;
- note that headless CI runners have no GPU, so they fall back to software or fail.
  Benchmarking needs a real machine — a self-hosted GPU runner, or a manual run per
  release.

### Boundary

This is all dev-only. `webgpu` is a devDependency and never enters the published
package (`files: ["dist"]`), and the library keeps no GPU-native runtime dependency.
A consumer who wants the GPU path in Node installs a WebGPU implementation
themselves and injects the device through the `gpu` option — the same interface the
browser satisfies natively.
