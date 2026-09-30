# Benchmarking

When the GPU backend first ran, it was 5 to 23 times slower than the CPU at every
carrier size. These benchmarks track that gap (#18), and tell us from which carrier
size the GPU is worth using. Since #23, on an M2 Pro, the GPU is about even with the
CPU at 1 MiB and faster above that.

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
is about even with the CPU at 1 MiB, the largest size in the quick profile, and about
twice as fast at 4 MiB, the largest in the full profile.

**How.** Each case first runs once on both backends, to check that the GPU output
matches the CPU's byte for byte. Then come 2 untimed warm-up rounds and 7 timed
rounds. Within each round the CPU and GPU calls alternate, so a change in the
machine's speed (heat, background work) affects both equally. The median of the 7 is
kept, because a single garbage-collection pause would skew an average.

### Memory

**What.** How many bytes one encode or decode call allocates, shown as a multiple of
the carrier's size: 1.0 means the call allocated about one copy of the image.

**Why.** It shows where the GPU path's time goes. Before #23, the GPU path allocated
the equivalent of 36 to 47 copies of the carrier per encode, and 22 to 31 per decode,
all in JavaScript, converting the image between typed arrays and plain arrays of
numbers. That conversion was most of its cost. Since #23 it allocates 3 to 11 copies
per encode and 1.5 to 8 per decode. The CPU path allocates about one copy per encode,
and a tenth of one per decode, which only allocates the payload.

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
- **Measures host memory** (`process.memoryUsage`), which the browser cannot.
- **Faithful to Chrome.** Chrome _is_ Dawn, so the numbers reflect Chrome on each
  platform (Metal on the Mac, D3D12 or Vulkan on the RTX). They do **not** reflect
  Safari — that is WebKit's own implementation.

The browser harness in `verify/` remains the way to check real browser overhead and
Safari when that matters.

### Install

It is one devDependency, `webgpu`. `pnpm install` pulls it, and its tarball bundles
a prebuilt Dawn binary for every supported platform, so there is **no download and
no compile**:

| platform            | bundled prebuilt   | Dawn backend |
| ------------------- | ------------------ | ------------ |
| macOS (arm64 / x64) | `darwin-universal` | Metal        |
| Windows x64         | `win32-x64`        | D3D12        |
| Linux x64           | `linux-x64`        | Vulkan       |
| Linux arm64         | `linux-arm64`      | Vulkan       |

Only **x64** Windows and Linux are covered, which is right for a desktop RTX box.
The package picks the binary for the current platform automatically at load time.
On macOS its postinstall only strips a Gatekeeper quarantine attribute _if present_;
on a command-line install there is none, so it is a no-op — which is why `webgpu`
does not need to be listed in `onlyBuiltDependencies`.

At run time you need a real GPU driver (a given on any dev machine or the RTX box)
and no sandbox blocking GPU access.

### Check correctness first

Always confirm correctness before trusting any timing:

```bash
pnpm verify:node
```

This builds the library and runs `benchmark/verify-node.mjs`, which asserts that the GPU
codec really ran on the GPU and that its output is byte-identical to the CPU codec across RGBA, RGB, and a partial block. It
prints the adapter it ran on and exits non-zero on any mismatch. On an M2 Pro it
reports `apple/apple-m2-pro (metal-3)` and passes 3/3.

### Acquiring the device

All Node tooling gets its device from `benchmark/device.mjs`:

```js
import { getDawnDevice, releaseDawnDevice, formatIdentity } from './device.mjs';

const { device, identity } = await getDawnDevice(); // hardware, high-performance
console.log(formatIdentity(identity));
// const { device } = await getDawnDevice({ backend: 'vulkan' }); // pin a backend

releaseDawnDevice(); // required — see below
```

`getDawnDevice`:

- installs WebGPU's global constants onto `globalThis` (Node lacks them; TypeGPU
  needs them — see the gotchas below),
- pins Dawn's native instance for the process lifetime (also below),
- reads `adapter.info` field by field, and
- **throws on a software adapter** — a benchmark on a software rasterizer reports
  meaningless numbers, so it refuses rather than produce them. The authoritative
  signal is `adapter.info.isFallbackAdapter`; note the adapter object itself has no
  `isFallbackAdapter` property in Dawn, so a check against `adapter.isFallbackAdapter`
  reads `undefined` and silently never fires. Known software-rasterizer names are a
  secondary heuristic, and the flag is recorded in the identity so a result file
  proves it came from hardware, and
- memoises the device, so repeat calls reuse one Dawn instance.

**Call `releaseDawnDevice()` when the script finishes.** While a Dawn device is
alive it holds handles open and Node never exits, so a script that just falls off
the end hangs forever — which in CI reads as a silent timeout rather than a failure.
Destroying the device releases those handles and lets the process exit naturally;
prefer it to `process.exit()`, which would also discard pending output. Set
`process.exitCode` if you need a non-zero status.

Inject the returned device into the codec the same way any consumer would:
`createLsbCodec({ gpu: device })`.

### Per-platform notes

- **macOS (M2):** Metal. Verified — `pnpm verify:node` passes 3/3.
- **NVIDIA RTX:** Windows uses D3D12, Linux uses Vulkan. The prebuilt is bundled, so
  setup is the same `pnpm install`. If a machine exposes more than one backend, pin
  it — `getDawnDevice({ backend: 'd3d12' })` or `{ backend: 'vulkan' }` — and record
  which, since the two can give different numbers.

  > **⚠️ Unverified.** Nothing in this repo has run on an NVIDIA GPU yet. Everything
  > below the Apple line is reasoned from the package contents, not observed, so
  > treat the first RTX run as a test of this setup rather than a routine execution.
  >
  > Two things specifically need confirming there:
  >
  > 1. **The software-adapter guard.** It has never actually rejected anything —
  >    Dawn on the Mac declines `forceFallbackAdapter`, so the refusal path is
  >    unexercised. On a machine with no usable GPU (or a headless runner) it should
  >    throw rather than return a device. If it silently returns one, the guard is
  >    still wrong and any numbers from that run are meaningless.
  > 2. **Backend selection.** Confirm which backend Dawn picks by default and that
  >    the `backend` option overrides it, then record the choice alongside results.
  >
  > Run `pnpm verify:node` first: correctness must pass on that hardware before any
  > timing is worth collecting.

### Reproducibility

For an M2-vs-RTX comparison to mean anything:

- pin the `webgpu` and Node versions, and record both;
- record the full adapter identity per run (`formatIdentity` gives it);
- run on hardware only — the software-adapter guard enforces this;
- note that headless CI runners have no GPU, so they fall back to software or fail.
  Benchmarking needs a real machine — a self-hosted GPU runner, or a manual run per
  release.

### Two Node-specific gotchas (why the helper does what it does)

Do not "simplify" these away — the headless proof segfaulted without them:

1. **Global constants.** The browser exposes `GPUBufferUsage`, `GPUMapMode`, and
   friends ambiently; Node does not, and TypeGPU references them by bare name. The
   helper installs `webgpu`'s globals onto `globalThis` at import.
2. **Instance lifetime.** Dawn's native GPU instance must outlive every device made
   from it. Callers keep only the `device`, so without a reference the instance is
   garbage-collected mid-use and the process crashes. The helper pins the instance
   for the process lifetime.

### Boundary

This is all dev-only. `webgpu` is a devDependency and never enters the published
package (`files: ["dist"]`), and the library keeps no GPU-native runtime dependency.
A consumer who wants the GPU path in Node installs a WebGPU implementation
themselves and injects the device through the `gpu` option — the same interface the
browser satisfies natively.
