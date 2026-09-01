// Compares a benchmark run against a baseline and reports, per case, whether it
// improved, regressed, or is indistinguishable from noise. Exits non-zero on a
// regression so it can gate a change automatically.
//
//   pnpm benchmark:compare -- benchmark/results/baseline.json benchmark/results/quick.json

import { readFileSync } from 'node:fs';

/**
 * A change smaller than this is never called a regression, however tight the
 * measurements look. Guards against a run that happens to be unusually stable
 * reporting sub-percent jitter as a real change.
 */
const MINIMUM_MEANINGFUL_CHANGE = 0.05;

/**
 * How many standard deviations a change must clear to count. The threshold for a
 * case is derived from that case's own measured spread, so a noisy case has to
 * move further than a stable one before anything is claimed about it.
 */
const NOISE_MULTIPLIER = 2;

const readReport = (path) => JSON.parse(readFileSync(path, 'utf8'));

/** Which parts of the environment must match before two runs may be compared. */
function environmentMismatches(baseline, current) {
  const fields = {
    adapter: (report) => report.environment.adapterSummary,
    platform: (report) => report.environment.platform,
    typegpu: (report) => report.environment.packages.typegpu,
    webgpu: (report) => report.environment.packages.webgpu,
  };
  return Object.entries(fields)
    .filter(([, read]) => read(baseline) !== read(current))
    .map(([name, read]) => `${name}: ${read(baseline)} -> ${read(current)}`);
}

/**
 * Verdict for one metric. `relativeChange` is negative when the new run is faster
 * or lighter, because every metric here is one where lower is better.
 */
function judge(before, after, relativeNoise) {
  const relativeChange = (after - before) / before;
  const threshold = Math.max(MINIMUM_MEANINGFUL_CHANGE, NOISE_MULTIPLIER * relativeNoise);
  if (Math.abs(relativeChange) <= threshold) {
    return { verdict: 'unchanged', relativeChange, threshold };
  }
  return {
    verdict: relativeChange < 0 ? 'improved' : 'regressed',
    relativeChange,
    threshold,
  };
}

function compareCase(baselineCase, currentCase) {
  const metrics = {};
  for (const backend of ['cpu', 'gpu']) {
    const before = baselineCase.timings[backend];
    const after = currentCase.timings[backend];
    // Spread relative to the measurement itself, taken from whichever run is
    // noisier — the comparison is only as trustworthy as its shakier half.
    const relativeNoise = Math.max(before.stdDev / before.median, after.stdDev / after.median);
    metrics[`${backend}.median`] = judge(before.median, after.median, relativeNoise);
    const allocated = (result) =>
      Math.max(1, result.memory[backend].arrayBufferBytes + result.memory[backend].heapBytes);
    metrics[`${backend}.memory`] = judge(
      allocated(baselineCase),
      allocated(currentCase),
      relativeNoise,
    );
  }
  return metrics;
}

function main() {
  // pnpm forwards the `--` separator into argv; drop it so the paths line up.
  const [baselinePath, currentPath] = process.argv.slice(2).filter((arg) => arg !== '--');
  if (!baselinePath || !currentPath) {
    console.error('usage: compare.mjs <baseline.json> <current.json>');
    process.exitCode = 2;
    return;
  }

  const baseline = readReport(baselinePath);
  const current = readReport(currentPath);

  if (baseline.schemaVersion !== current.schemaVersion) {
    console.error(
      `Schema mismatch (${baseline.schemaVersion} vs ${current.schemaVersion}); regenerate the baseline.`,
    );
    process.exitCode = 2;
    return;
  }

  const mismatches = environmentMismatches(baseline, current);
  if (mismatches.length > 0) {
    // Refuse rather than produce a comparison that looks authoritative and is not:
    // a number measured on other hardware is a different experiment, not a change.
    console.error('Refusing to compare — the environments differ:');
    for (const mismatch of mismatches) console.error(`  ${mismatch}`);
    process.exitCode = 2;
    return;
  }

  const baselineById = new Map(baseline.results.map((result) => [result.id, result]));
  const rows = [];
  let regressions = 0;
  let improvements = 0;

  for (const currentCase of current.results) {
    const baselineCase = baselineById.get(currentCase.id);
    if (!baselineCase) {
      rows.push({ id: currentCase.id, note: 'new case, no baseline' });
      continue;
    }
    const metrics = compareCase(baselineCase, currentCase);
    for (const [metric, judgement] of Object.entries(metrics)) {
      if (judgement.verdict === 'regressed') regressions++;
      if (judgement.verdict === 'improved') improvements++;
      if (judgement.verdict !== 'unchanged') {
        rows.push({
          id: currentCase.id,
          metric,
          verdict: judgement.verdict,
          change: judgement.relativeChange,
        });
      }
    }
  }

  const missing = baseline.results.filter(
    (result) => !current.results.some((candidate) => candidate.id === result.id),
  );

  console.log(`baseline: ${baselinePath}`);
  console.log(`current:  ${currentPath}`);
  console.log(
    `cases:    ${current.results.length} compared, ${missing.length} missing from this run\n`,
  );

  if (rows.length === 0) {
    console.log('No change beyond measurement noise.');
  } else {
    for (const row of rows) {
      if (row.note) {
        console.log(`  ${row.verdict ?? 'new'.padEnd(9)} ${row.id} — ${row.note}`);
        continue;
      }
      const percent = `${(row.change * 100).toFixed(1)}%`;
      console.log(`  ${row.verdict.padEnd(9)} ${row.id} ${row.metric} ${percent}`);
    }
  }

  console.log(`\n${improvements} improved, ${regressions} regressed`);
  process.exitCode = regressions > 0 ? 1 : 0;
}

main();
