// Compares a benchmark run against a baseline and reports, per case, whether speed
// and memory improved, regressed, or stayed within measurement noise. The exit code is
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
import { compareRuns, Verdict } from './analysis.mjs';

/** Process exit codes; see the table above. */
const ExitCode = Object.freeze({ OK: 0, REGRESSED: 1, CANNOT_COMPARE: 2, INCOMPLETE: 3 });

const LABEL_WIDTH = Math.max(...Object.values(Verdict).map((verdict) => verdict.length));

const readResultFile = (path) => JSON.parse(readFileSync(path, 'utf8'));

function printComparison(baselinePath, currentPath, comparison) {
  console.log(`baseline: ${baselinePath}`);
  console.log(`current:  ${currentPath}`);
  console.log(
    `cases:    ${comparison.compared} compared, ${comparison.newIds.length} new, ` +
      `${comparison.missingIds.length} missing, ${comparison.failures.length} failed\n`,
  );

  if (comparison.changes.length === 0) {
    console.log('  No change beyond measurement noise.');
  }
  for (const change of comparison.changes) {
    const sign = change.relativeChange > 0 ? '+' : '';
    const percent = `${sign}${(change.relativeChange * 100).toFixed(1)}%`;
    console.log(`  ${change.verdict.padEnd(LABEL_WIDTH)} ${change.id} ${change.metric} ${percent}`);
  }
  for (const failure of comparison.failures) {
    console.log(`  ${'failed'.padEnd(LABEL_WIDTH)} ${failure.id} — ${failure.reason}`);
  }
  for (const id of comparison.missingIds) {
    console.log(`  ${'missing'.padEnd(LABEL_WIDTH)} ${id}`);
  }
  for (const id of comparison.newIds) {
    console.log(`  ${'new'.padEnd(LABEL_WIDTH)} ${id} (no baseline yet)`);
  }

  console.log(`\n${comparison.improvements} improved, ${comparison.regressions} regressed`);
}

function exitCodeFor(comparison) {
  // An incomplete run can't vouch for the cases it lost, so it outranks a regression.
  if (comparison.failures.length > 0 || comparison.missingIds.length > 0) {
    return ExitCode.INCOMPLETE;
  }
  return comparison.regressions > 0 ? ExitCode.REGRESSED : ExitCode.OK;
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
    const comparison = compareRuns(readResultFile(baselinePath), readResultFile(currentPath));
    printComparison(baselinePath, currentPath, comparison);
    process.exitCode = exitCodeFor(comparison);
  } catch (error) {
    // Unreadable files, a schema or environment mismatch, or a malformed number: in
    // each case no verdict can be trusted, which is not the same as "regressed".
    console.error(`Cannot compare: ${error.message}`);
    process.exitCode = ExitCode.CANNOT_COMPARE;
  }
}

main();
