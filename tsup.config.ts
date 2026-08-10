import { defineConfig } from 'tsup';
import typegpu from 'unplugin-typegpu/esbuild';

export default defineConfig({
  entry: ['src/index.ts'],
  format: ['esm', 'cjs'],
  target: 'es2022',
  dts: true,
  sourcemap: true,
  clean: true,
  // Bakes the GPU kernels' AST metadata into `dist` at our build time, so
  // consumers of the published package do not need this plugin themselves.
  esbuildPlugins: [typegpu()],
});
