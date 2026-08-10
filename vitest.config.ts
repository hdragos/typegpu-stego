import { defineConfig } from 'vitest/config';
import typegpu from 'unplugin-typegpu/vite';

export default defineConfig({
  // TypeGPU compiles the TypeScript kernels in `lsb-gpu.ts` to WGSL. That needs a
  // build-time plugin: it parses each `'use gpu'` function body into the AST the
  // resolver reads. Without it, resolution fails with "Missing metadata for
  // tgpu.fn function body".
  plugins: [typegpu()],
  test: {
    include: ['src/**/*.test.ts'],
    environment: 'node',
  },
});
