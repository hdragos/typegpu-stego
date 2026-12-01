# CLAUDE.md — typegpu-stego

Repo-specific instructions for the `typegpu-stego` library — an isomorphic
(browser + Node) TypeScript steganography library with GPU-accelerated
encode/decode and automatic CPU fallback. This file is committed, so it covers
the **code**: conventions and how to review changes.

As **GENERAL RULE**, use plain english when explaining concepts. Do not make assumptions
about what the user knows and doesn't know. The only assumptions that should be made are
the fact that the user is at least familiar with basic DSA concepts (like bitwise operations,
hash maps, lists, graphs, DFS, BFS, tries, backtracking, enums, structs, OOP).

When prompted to explain concepts or code, use the Microsoft Writing Style Guide and if not
possible revert back to plain-english

## Coding conventions

**Isomorphic & dependency-light**

- Must run unchanged in the browser and in Node. No DOM-lib assumptions and no
  `typeof window` branching — detect capabilities structurally off `globalThis`.
- The library never takes a GPU-native _runtime_ dependency. `@webgpu/types` is
  a dev-only ambient type dependency; nothing more.

**No magic strings**

- Any closed set of string values — _especially_ anything a consumer can pass or
  receive — is a named `as const` object map with a matching type, mirroring
  `Framing` and `GpuMode`. Never inline the raw literal in logic.
- That includes values defined outside this repo: the platform's, such as
  `Promise.allSettled`'s `'fulfilled'` and `'rejected'` or WebGPU's error filters, a
  library's, and the command-line flags our scripts accept. Name them once, as
  `SettledStatus`, `ERROR_FILTER` and the benchmark's `Flag` do, and compare against
  the name. In `.mjs` scripts the map is an `Object.freeze` object. The one exception
  is a `typeof` check, which compares against JavaScript's own type names.

**Errors vs. sentinels**

- Malformed or invalid input throws a typed error (`StegoError` and its
  subclasses `CapacityExceededError`, `MalformedStegoError`). Don't return
  sentinels for bad data.
- `null` is reserved for the "no GPU available, fall back to CPU" signal — a
  normal outcome, never surfaced as an error.

**Codec & buffer contracts**

- `Encoder` / `Decoder` / `StegoCodec` are async; `Payload` is `Uint8Array`.
- PixelBuffer is an interleaved RGBA/RGB `Uint8ClampedArray`. Embed into RGB
  channels only; alpha is passed through byte-exact. Index by stride
  (`EMBEDDABLE_CHANNELS = 3`), never by hard-coded offsets.
- The wire format is fixed and versioned: big-endian `uint32` lengths, magic
  bytes, `FORMAT_VERSION`. Changing it is a breaking change — pin it in tests.

**Style**

- Clean and teachable over clever — this is a didactic / CV project.
- Comments explain _why_; use worked examples and ASCII tables for bit/byte and
  data-layout details. Match the surrounding comment density.
- Descriptive, self-explaining names (`slotsPerPixel`, `globalPixelIndex`).
- One name per concept across the CPU code, the GPU code and the docs. The table in
  `docs/gpu-bit-mapping.md` lists them; extend it rather than invent a synonym.
- Keep the public surface deliberate: `index.ts` re-exports selectively;
  internal helpers stay unexported.

**Tooling** — pnpm (via Corepack), TypeScript strict, dual ESM/CJS build via
tsup, Vitest, flat-config ESLint + Prettier. `pnpm run format`, `lint`,
`typecheck`, `test`, and `build` must all be clean before a change is done.

## Reviewing code in this repo

**Test expectations**

- Any interval/boundary logic is tested at _every_ case: `<`, `<=`, `=`, `>=`,
  `>`. For capacity that means payloads bigger than, exactly equal to, and
  smaller than the carrier.
- Test malformed input explicitly: corrupt magic bytes -> error; corrupt length
  -> if it points past the buffer, throw; if shorter, decode up to that length.
- Pin golden/wire values (header bytes, `powerPreference`, ...) so accidental
  format changes fail loudly.
- Mocking should be rarely used. We should use it only when calling the actual
  functions / classes that we are mocking is either expensive, hard to setup
  or has little relevance and benefit to our tests.
- Where applicable, invalid or malicious input (privilege escalation strings, common
  payloads, etc) should be used as test input
- Make sure that all tests run and pass before pushing any code. The user
  can forego this either by force pushing the code themselves or by asking
  specifically to ignore failed tests.

**Pull requests**

- PRs have 5 general sizes
  1. 0 - 50 lines => Tiny
  2. 50 - 250 lines => Small
  3. 250 - 500 lines => Regular
  4. 500 - 1000 lines => Large
  5. 1000+ lines => Colossal
- Avoid opening Colossal PRs. They are hard for review and take a lot of time.
- If a PR would be Colossal, please suggest breaking it down by logical components
  (Example, if a PR implements an abstract base class and the concrete implementation,
   it can be easily split into 2 PRs)

**Review workflow**

- For a substantive PR, run the three-lens review and aggregate the findings
  into a markdown: (1) Correctness/Logic + Security, (2) Performance,
  (3) Maintainability.
- Sort findings by severity (CRITICAL, HIGH, MEDIUM, LOW, NIT) and split them into
  "small fixes" (apply now) vs "decide" (design calls that need sign-off before any code changes).
- Verify claims against the source (types, APIs, behavior) — don't assert from
  memory.
- Do not post reviews on GitHub unless specifically instructed.

**CI gates**

- CI must be green before merge: the `quality` job (format:check, lint,
  typecheck, build) and the `test` job. CI runs on pushes to master and on
  non-draft PRs.

**Releases**

- A release bumps the version and the changelog in a PR, then a `v*` tag builds the
  package and attaches it to a GitHub release. The steps are in
  [docs/releasing.md](docs/releasing.md).
