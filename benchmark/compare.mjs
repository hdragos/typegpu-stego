// Compares a benchmark run against a baseline and reports, per case, whether each
// metric improved, regressed, or stayed within measurement noise. The exit code is
// the verdict, so a caller can gate a change on it:
//
//   0  nothing regressed
//   1  something regressed
//   2  the files can't be compared: different schema or environment, or bad data
//   3  the current run is incomplete: cases failed the correctness check or are
//      missing
//
//   pnpm benchmark:compare -- benchmark/results/baseline.json benchmark/results/quick.json

import { readFileSync } from 'node:fs';

/** Process exit codes; see the table above. */
const ExitCode = Object.freeze({ OK: 0, REGRESSED: 1, CANNOT_COMPARE: 2, INCOMPLETE: 3 });

/** What a comparison concludes about one metric. */
const Verdict = Object.freeze({
  IMPROVED: 'improved',
  REGRESSED: 'regressed',
  UNCHANGED: 'unchanged',
});

/** What is compared for each backend. */
const Metric = Object.freeze({ TIME: 'time', MEMORY: 'memory' });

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

const VERDICT_WIDTH = Math.max(...Object.values(Verdict).map((verdict) => verdict.length));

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

/** A summary with a positive, finite median and a finite spread. */
const isUsable = (summary) =>
  Number.isFinite(summary?.median) && summary.median > 0 && Number.isFinite(summary?.stdDev);

/**
 * Verdict for one metric, from the baseline's and the current run's summaries.
 * `relativeChange` is negative when the current run is faster or lighter, because
 * lower is better for every metric here.
 */
function judge(before, after) {
  const relativeChange = (after.median - before.median) / before.median;
  // Spread relative to the measurement itself, taken from whichever run is noisier:
  // the comparison is only as trustworthy as its shakier half.
  const relativeNoise = Math.max(before.stdDev / before.median, after.stdDev / after.median);
  const threshold = Math.max(MINIMUM_MEANINGFUL_CHANGE, NOISE_MULTIPLIER * relativeNoise);
  if (Math.abs(relativeChange) <= threshold) {
    return { verdict: Verdict.UNCHANGED, relativeChange };
  }
  return {
    verdict: relativeChange < 0 ? Verdict.IMPROVED : Verdict.REGRESSED,
    relativeChange,
  };
}

/**
 * Judge every metric of one case. Each is measured against its own noise: time
 * against the spread of its timed samples, memory against the spread of its
 * allocation samples.
 */
function compareCase(baselineCase, currentCase) {
  const judgements = [];
  for (const backend of Object.keys(baselineCase.timings)) {
    const summaries = {
      [Metric.TIME]: [baselineCase.timings[backend], currentCase.timings[backend]],
      [Metric.MEMORY]: [
        baselineCase.memory[backend]?.totalBytes,
        currentCase.memory[backend]?.totalBytes,
      ],
    };
    for (const [metric, [before, after]] of Object.entries(summaries)) {
      // A missing or malformed number would otherwise fall through to "regressed".
      if (!isUsable(before) || !isUsable(after)) {
        throw new Error(`${currentCase.id} has no usable ${backend} ${metric} measurement`);
      }
      judgements.push({ metric: `${backend} ${metric}`, ...judge(before, after) });
    }
  }
  return judgements;
}

function compareFiles(baselinePath, currentPath) {
  const baseline = readReport(baselinePath);
  const current = readReport(currentPath);

  if (baseline.schemaVersion !== current.schemaVersion) {
    throw new Error(
      `schema ${baseline.schemaVersion} vs ${current.schemaVersion}; regenerate the baseline`,
    );
  }
  const mismatches = environmentMismatches(baseline, current);
  if (mismatches.length > 0) {
    // A number measured on other hardware is a different experiment, not a change.
    throw new Error(`the environments differ:\n  ${mismatches.join('\n  ')}`);
  }

  const baselineIds = new Set(baseline.results.map((result) => result.id));
  const currentById = new Map(current.results.map((result) => [result.id, result]));
  const failedIds = new Set(current.failures.map((failure) => failure.id));

  const changes = [];
  let compared = 0;
  for (const baselineCase of baseline.results) {
    const currentCase = currentById.get(baselineCase.id);
    if (!currentCase) {
      continue;
    }
    compared++;
    for (const judgement of compareCase(baselineCase, currentCase)) {
      if (judgement.verdict !== Verdict.UNCHANGED) {
        changes.push({ id: baselineCase.id, ...judgement });
      }
    }
  }

  const newIds = [...currentById.keys()].filter((id) => !baselineIds.has(id));
  // A failed case is also absent from the results; report it once, as a failure.
  const missingIds = [...baselineIds].filter((id) => !currentById.has(id) && !failedIds.has(id));

  console.log(`baseline: ${baselinePath}`);
  console.log(`current:  ${currentPath}`);
  console.log(
    `cases:    ${compared} compared, ${newIds.length} new, ` +
      `${missingIds.length} missing, ${current.failures.length} failed\n`,
  );

  if (changes.length === 0) {
    console.log('  No change beyond measurement noise.');
  }
  for (const change of changes) {
    const sign = change.relativeChange > 0 ? '+' : '';
    const percent = `${sign}${(change.relativeChange * 100).toFixed(1)}%`;
    console.log(
      `  ${change.verdict.padEnd(VERDICT_WIDTH)} ${change.id} ${change.metric} ${percent}`,
    );
  }
  for (const failure of current.failures) {
    console.log(`  ${'failed'.padEnd(VERDICT_WIDTH)} ${failure.id} — ${failure.reason}`);
  }
  for (const id of missingIds) {
    console.log(`  ${'missing'.padEnd(VERDICT_WIDTH)} ${id}`);
  }
  for (const id of newIds) {
    console.log(`  ${'new'.padEnd(VERDICT_WIDTH)} ${id} (no baseline yet)`);
  }

  const count = (verdict) => changes.filter((change) => change.verdict === verdict).length;
  const regressions = count(Verdict.REGRESSED);
  console.log(`\n${count(Verdict.IMPROVED)} improved, ${regressions} regressed`);

  // An incomplete run can't vouch for the cases it lost, so it outranks a regression.
  if (current.failures.length > 0 || missingIds.length > 0) {
    return ExitCode.INCOMPLETE;
  }
  return regressions > 0 ? ExitCode.REGRESSED : ExitCode.OK;
}

function main() {
  // pnpm forwards the `--` separator into argv; drop it so the paths line up.
  const [baselinePath, currentPath] = process.argv.slice(2).filter((arg) => arg !== '--');
  if (!baselinePath || !currentPath) {
    console.error('usage: compare.mjs <baseline.json> <current.json>');
    process.exitCode = ExitCode.CANNOT_COMPARE;
    return;
  }
  try {
    process.exitCode = compareFiles(baselinePath, currentPath);
  } catch (error) {
    // Unreadable files, a schema or environment mismatch, or a malformed number: in
    // each case no verdict can be trusted, which is not the same as "regressed".
    console.error(`Cannot compare: ${error.message}`);
    process.exitCode = ExitCode.CANNOT_COMPARE;
  }
}

main();
