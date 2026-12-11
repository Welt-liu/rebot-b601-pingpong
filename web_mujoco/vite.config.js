import { defineConfig } from 'vite';
import { fileURLToPath } from 'node:url';

export default defineConfig({
  base: './',
  optimizeDeps: { exclude: ['@mujoco/mujoco'] },
  build: {
    rollupOptions: {
      input: {
        sandbox: fileURLToPath(new URL('./index.html', import.meta.url)),
        duel: fileURLToPath(new URL('./duel.html', import.meta.url)),
      },
    },
  },
});
