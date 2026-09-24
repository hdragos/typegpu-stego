// Renders a benchmark result file as Markdown, for human readers. The JSON is the
// source of truth; this is a view of it, never edited by hand.

import { Backend } from '../dist/index.js';

const KIB = 1024;
const MIB = 1024 * 1024;

function formatBytes(bytes) {
  if (bytes === null || bytes === undefined) return 'n/a';
  if (bytes >= MIB) return `${(bytes / MIB).toFixed(1)} MiB`;
  if (bytes >= KIB) return `${(bytes / KIB).toFixed(0)} KiB`;
  return `${bytes} B`;
}

const formatMs = (milliseconds) => `${milliseconds.toFixed(2)} ms`;

function renderEnvironment(environment) {
  return [
    '## Environment',
    '',
    '| | |',
    '| --- | --- |',
    `| Adapter | ${environment.adapterSummary} |`,
    `| Fallback adapter | ${environment.adapter.isFallbackAdapter ? '**yes — results are meaningless**' : 'no'} |`,
    `| Platform | ${environment.platform} |`,
    `| Node | ${environment.node} |`,
    `| typegpu | ${environment.packages.typegpu} |`,
    `| webgpu (Dawn) | ${environment.packages.webgpu} |`,
    '',
    'Numbers are only comparable against a run from the same environment.',
    '',
  ].join('\n');
}

function renderResults(results) {
  const lines = [
    '## Results',
    '',
    'Median of the timed samples. Speedup above 1.00 means the GPU is faster.',
    '',
    '| Case | Carrier | CPU | GPU | Speedup | CPU mem/byte | GPU mem/byte |',
    '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
  ];
  for (const result of results) {
    lines.push(
      `| \`${result.id}\` | ${formatBytes(result.carrierBytes)} ` +
        `| ${formatMs(result.timings[Backend.CPU].median)} ` +
        `| ${formatMs(result.timings[Backend.GPU].median)} | ${result.speedup.toFixed(2)}x ` +
        `| ${result.memoryAmplification[Backend.CPU].toFixed(2)}x ` +
        `| ${result.memoryAmplification[Backend.GPU].toFixed(2)}x |`,
    );
  }
  lines.push('');
  return lines.join('\n');
}

function renderFailures(failures) {
  if (failures.length === 0) {
    return '';
  }
  return [
    '## Failed cases',
    '',
    'These failed the correctness check and are left out of every table below.',
    '',
    '| Case | Why |',
    '| --- | --- |',
    ...failures.map((failure) => `| \`${failure.id}\` | ${failure.reason} |`),
    '',
  ].join('\n');
}

function renderColdStart(coldStartMs) {
  const perOperation = Object.entries(coldStartMs)
    .map(([operation, milliseconds]) => `${operation} ${formatMs(milliseconds)}`)
    .join(', ');
  return [
    '## GPU cold start',
    '',
    `First GPU call of each operation in this run: ${perOperation}. Only that call`,
    'pays shader compilation and pipeline creation; every later call, even from a new',
    'codec, reuses them, so the timings below leave it out.',
    '',
  ].join('\n');
}

function renderGroups(groups) {
  const lines = [
    '## Cost model and crossover',
    '',
    'Least-squares fit of `time = fixed + perByte x carrierBytes` across each size',
    'sweep. The fixed term is the overhead a call pays regardless of size; the',
    'crossover is where the GPU fit overtakes the CPU fit — the value',
    '`DEFAULT_MIN_GPU_BYTES` should be set from.',
    '',
    '| Group | CPU fixed | CPU throughput | GPU fixed | GPU throughput | Crossover | Fit |',
    '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
  ];
  for (const group of groups) {
    const throughput = (fit) =>
      fit?.throughputMBps ? `${fit.throughputMBps.toFixed(0)} MB/s` : 'n/a';
    const fixed = (fit) => (fit ? formatMs(fit.fixedMs) : 'n/a');
    const crossover =
      group.crossoverBytes === null ? '**never**' : formatBytes(group.crossoverBytes);
    const worstFit = [group.cpuFit, group.gpuFit]
      .filter((fit) => fit?.rSquared !== null && fit?.rSquared !== undefined)
      .reduce((worst, fit) => Math.min(worst, fit.rSquared), 1);
    const quality = Number.isFinite(worstFit)
      ? `r²=${worstFit.toFixed(3)}${worstFit < 0.9 ? ' ⚠' : ''}`
      : 'n/a';
    lines.push(
      `| \`${group.group}\` | ${fixed(group.cpuFit)} | ${throughput(group.cpuFit)} ` +
        `| ${fixed(group.gpuFit)} | ${throughput(group.gpuFit)} | ${crossover} | ${quality} |`,
    );
  }
  lines.push('');
  lines.push('A crossover of **never** means the GPU fit has no marginal advantage over');
  lines.push('the CPU at any size — the fixed overhead is never repaid.');
  lines.push('');
  lines.push('`r²` is the weaker of the two fits. Below 0.9 (flagged) the points are');
  lines.push('scattered enough that the derived crossover should not be quoted as a');
  lines.push('number — re-run, or widen the size sweep.');
  lines.push('');
  return lines.join('\n');
}

/** Render a full result file as a Markdown report. */
export function renderMarkdown(report) {
  return [
    '# Benchmark report',
    '',
    `Profile \`${report.profile}\`, generated ${report.generatedAt}.`,
    'Generated from the result JSON by `benchmark/report.mjs` — do not edit by hand.',
    '',
    'Every case is correctness-checked against the CPU codec before its timings are',
    'kept, so a row appearing here means that backend produced the right bytes.',
    '',
    renderEnvironment(report.environment),
    renderFailures(report.failures),
    renderColdStart(report.coldStartMs),
    renderGroups(report.groups),
    renderResults(report.results),
  ].join('\n');
}
