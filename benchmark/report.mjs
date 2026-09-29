// Renders a result file as Markdown for human readers. The JSON is the source of
// truth; this is a view of it, never edited by hand.

import { CodecBackend } from '../dist/index.js';
import { speedup } from './analysis.mjs';

const KIB = 1024;
const MIB = 1024 * 1024;

function formatBytes(bytes) {
  if (bytes >= MIB) return `${(bytes / MIB).toFixed(1)} MiB`;
  if (bytes >= KIB) return `${(bytes / KIB).toFixed(0)} KiB`;
  return `${bytes} B`;
}

const formatMs = (milliseconds) => `${milliseconds.toFixed(2)} ms`;

/** What one call allocated, as a multiple of its carrier's size. */
const copiesOfCarrier = (result, backend) =>
  result.memory[backend].totalBytes.median / result.carrierBytes;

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

function renderGpuFasterFrom(gpuFasterFrom) {
  return [
    '## From what size is the GPU faster?',
    '',
    'For each setting, the smallest carrier from which the GPU beat the CPU at every',
    'larger size measured. It is only as precise as the step between sizes, and it is',
    'the value `DEFAULT_MIN_GPU_BYTES` should be set from.',
    '',
    '| Setting | GPU faster from |',
    '| --- | ---: |',
    ...gpuFasterFrom.map(({ group, fromBytes }) => {
      const answer = fromBytes === null ? 'not within the measured sizes' : formatBytes(fromBytes);
      return `| \`${group}\` | ${answer} |`;
    }),
    '',
  ].join('\n');
}

function renderResults(results) {
  const lines = [
    '## Speed and memory',
    '',
    'Speed is the median time of one call; a speedup above 1.00 means the GPU is',
    'faster. Memory is what one call allocates, as a multiple of the carrier size:',
    'about 1.00 means one copy of the image.',
    '',
    '| Case | Carrier | CPU time | GPU time | Speedup | CPU memory | GPU memory |',
    '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
  ];
  for (const result of results) {
    lines.push(
      `| \`${result.id}\` | ${formatBytes(result.carrierBytes)} ` +
        `| ${formatMs(result.speed[CodecBackend.CPU].median)} ` +
        `| ${formatMs(result.speed[CodecBackend.GPU].median)} ` +
        `| ${speedup(result).toFixed(2)}x ` +
        `| ${copiesOfCarrier(result, CodecBackend.CPU).toFixed(2)}x ` +
        `| ${copiesOfCarrier(result, CodecBackend.GPU).toFixed(2)}x |`,
    );
  }
  lines.push('');
  return lines.join('\n');
}

/** Render a full result file as a Markdown report. */
export function renderMarkdown(resultFile) {
  return [
    '# Benchmark report',
    '',
    `Profile \`${resultFile.profile}\`, generated ${resultFile.generatedAt}.`,
    'Generated from the result JSON by `benchmark/report.mjs`; do not edit by hand.',
    'What each benchmark measures, and why, is explained in `docs/benchmarking.md`.',
    '',
    'Every case is checked against the CPU codec before it is measured, so a row here',
    'means the GPU produced the right bytes.',
    '',
    renderEnvironment(resultFile.environment),
    renderFailures(resultFile.failures),
    renderGpuFasterFrom(resultFile.gpuFasterFrom),
    renderResults(resultFile.results),
  ].join('\n');
}
