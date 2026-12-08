import { defineConfig } from 'vite';

// npm run dev  -> base "/"                (tu computadora, http://localhost:5173)
// npm run build -> base "/webgpu-linreg/" (GitHub Pages, https://javierpulidot.github.io/webgpu-linreg/)
// En local, la carpeta data/ (generada por python/gen_data.py) se sirve en /data/...
export default defineConfig(({ command }) => ({
  base: command === 'build' ? '/webgpu-linreg/' : '/',
  server: { port: 5173, open: true },
}));
