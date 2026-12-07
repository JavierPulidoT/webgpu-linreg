import { defineConfig } from 'vite';

// La carpeta data/ (generada por python/gen_data.py) se sirve tal cual en /data/...
export default defineConfig({
  server: { port: 5173, open: true },
});
