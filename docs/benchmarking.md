# Benchmarking the GPU backend

How to run the CPU-vs-GPU benchmark, and the correctness proof it depends on,
headless in Node using [Dawn](https://dawn.googlesource.com/dawn) — and how to set
that up on an Apple (M2) and an NVIDIA (RTX) machine.

The benchmark itself — the size sweeps, timing, and memory reporting — is tracked
in issue #17. This document covers the **Dawn setup** it runs on, which exists
today.

## Why Node + Dawn, not the browser

- **Scriptable**, with no browser automation.
- **Measures host memory** (`process.memoryUsage`), which the browser cannot.
- **Faithful to Chrome.** Chrome _is_ Dawn, so the numbers reflect Chrome on each
  platform (Metal on the Mac, D3D12 or Vulkan on the RTX). They do **not** reflect
  Safari — that is WebKit's own implementation.

The browser harness in `verify/` remains the way to check real browser overhead and
Safari when that matters.

## Setup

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

## Running

Always confirm correctness before trusting any timing:

```bash
pnpm verify:node
```

This builds the library and runs `benchmark/verify-node.mjs`, which asserts that GPU
output is byte-identical to the CPU codec across RGBA, RGB, and a partial block. It
prints the adapter it ran on and exits non-zero on any mismatch. On an M2 Pro it
reports `apple/apple-m2-pro (metal-3)` and passes 3/3.

### The benchmark

```bash
pnpm benchmark                                    # quick profile
pnpm benchmark -- --profile full                  # the whole matrix
```

Writes `benchmark/results/<profile>.json` (the source of truth) and a Markdown
report beside it. Results are gitignored: they describe one machine, so they are
recorded per machine rather than shared.

Two profiles. `quick` stays within seconds and is meant to be re-run constantly —
by a person iterating, or by an agent checking whether a change helped. `full`
sweeps both channel counts, several mask sets, four sizes and both payload
extremes, and is meant for a release.

Every case is **correctness-checked against the CPU codec before its timings are
kept**, so a row in the report means that backend produced the right bytes. A case
also fails if the GPU codec fell back to the CPU, because a fallback would pass the
byte check by producing the CPU's own output. Failed cases are listed in the result
file and the report, left out of the timings, and the run exits non-zero.

### What is measured

- **Time** — median, p95, min and standard deviation over the timed samples. The
  GPU's **cold start** is recorded once per operation, not per case: only the first
  GPU call of each operation in a run pays shader compilation and pipeline
  creation, and every later call reuses them, even from a new codec.
- **Memory** — bytes allocated during the call, reported as an **amplification
  ratio**: bytes per byte of carrier, roughly how many copies of the image a call
  makes. Most of it shows up in `arrayBuffers`, because typed arrays keep their data
  outside the JS heap — a 64 MiB churn of typed arrays registers as 0.01 MiB of
  `heapUsed` and 64 MiB of `arrayBuffers`. Heap growth is added on top for boxed
  `number[]` intermediates. Each figure is the median of five measurements, each
  taken after collecting garbage until memory stops moving: `gc()` returns before
  typed-array memory is actually released, so an unsettled start undercounts the
  call.
- **Workload descriptors** — carrier bytes, payload bytes, slots per pixel. These
  are deterministic given the inputs rather than measurements, and serve both as
  the denominator for throughput and as invariants: if they change for a given case
  id, the workload changed and not just its speed.

CPU and GPU samples are **interleaved** rather than run in separate batches, so
thermal drift lands on both equally instead of on whichever ran second.

### Fixed cost, marginal cost, and the crossover

The report fits `time = fixed + perByte x carrierBytes` across each size sweep by
least squares, over five sizes in `quick` and seven in `full` — enough that one
noisy measurement cannot swing the result. Each group carries the weaker of its two
fits as `rSquared`; below 0.9 the points are scattered enough that the derived
crossover should not be quoted as a number. The intercept is the overhead a call pays regardless of size, the
slope is the marginal cost, and where the two backends' fits intersect is the
**crossover** — the value `DEFAULT_MIN_GPU_BYTES` should be set from.

Deriving it this way needs no instrumentation inside the library, which matters
because that dispatch code is due to be rewritten (#18). A crossover of `null`
means the GPU never wins: its marginal cost is no better than the CPU's, so the
fixed overhead is never repaid.

### Comparing against a baseline

```bash
pnpm benchmark:compare -- benchmark/results/baseline.json benchmark/results/quick.json
```

Reports, per case and metric, whether it **improved**, **regressed**, or is
**unchanged**. This is the mode meant for an automated caller, so the exit code is
the verdict:

| exit | meaning                                                                |
| ---- | ---------------------------------------------------------------------- |
| 0    | nothing regressed                                                      |
| 1    | at least one metric regressed                                          |
| 2    | the files can't be compared: different schema or environment, bad data |
| 3    | the current run is incomplete: cases failed or are missing from it     |

An incomplete run outranks a regression: the cases it lost can't be vouched for.

The threshold is noise-aware. A change must clear both a 5% floor and twice the
relative spread of that metric in that case — time against the spread of its timed
samples, memory against the spread of its allocation samples — so a jittery case has
to move further than a stable one before anything is claimed about it.

Comparison is **refused** (exit 2) when the adapter, platform, or the typegpu and
webgpu versions differ between the two files. A number measured on other hardware
is a different experiment, not a regression, and a comparison that looked
authoritative there would be worse than none. A missing or malformed number is
refused the same way, rather than read as a regression.

### Known limits

- Large calls usually trigger a garbage collection partway through, which frees
  some of the call's own heap intermediates, so the heap part of the memory figure
  is net growth rather than a strict total. It happens the same way on every run,
  so the figure still compares cleanly between runs. The memory measurement needs
  `--expose-gc`; `pnpm benchmark` passes it, and the run refuses to start without
  it.
- Time thresholds come from the spread _within_ one run. Noise _between_ runs is
  not captured yet, so an occasional false "regressed" on time is possible.
- **VRAM is not observable.** WebGPU exposes no API for it, so device-side usage can
  only be computed from the buffers a call allocates, never measured.
- Timing is wall-clock around the public API. That is the right measure for the
  crossover, since end-to-end cost is what a caller pays, but it cannot say _where_
  inside a GPU call the time went. Timestamp queries would answer that and are a
  reasonable later addition.

## Acquiring the device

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

## Per-platform notes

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

## Reproducibility

For an M2-vs-RTX comparison to mean anything:

- pin the `webgpu` and Node versions, and record both;
- record the full adapter identity per run (`formatIdentity` gives it);
- run on hardware only — the software-adapter guard enforces this;
- note that headless CI runners have no GPU, so they fall back to software or fail.
  Benchmarking needs a real machine — a self-hosted GPU runner, or a manual run per
  release.

## Two Node-specific gotchas (why the helper does what it does)

Do not "simplify" these away — the headless proof segfaulted without them:

1. **Global constants.** The browser exposes `GPUBufferUsage`, `GPUMapMode`, and
   friends ambiently; Node does not, and TypeGPU references them by bare name. The
   helper installs `webgpu`'s globals onto `globalThis` at import.
2. **Instance lifetime.** Dawn's native GPU instance must outlive every device made
   from it. Callers keep only the `device`, so without a reference the instance is
   garbage-collected mid-use and the process crashes. The helper pins the instance
   for the process lifetime.

## Boundary

This is all dev-only. `webgpu` is a devDependency and never enters the published
package (`files: ["dist"]`), and the library keeps no GPU-native runtime dependency.
A consumer who wants the GPU path in Node installs a WebGPU implementation
themselves and injects the device through the `gpu` option — the same interface the
browser satisfies natively.
