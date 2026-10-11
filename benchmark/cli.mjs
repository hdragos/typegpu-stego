// Command-line handling shared by the benchmark scripts.

/**
 * pnpm forwards the `--` that separates its own options from the script's, as in
 * `pnpm benchmark -- --profile full`, so the script sees it in its arguments too.
 */
const PNPM_SEPARATOR = '--';

/** The script's own arguments: everything after the script's path, without pnpm's `--`. */
export function scriptArguments() {
  return process.argv.slice(2).filter((arg) => arg !== PNPM_SEPARATOR);
}
