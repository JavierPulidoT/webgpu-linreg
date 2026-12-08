// data.ts — Carga los datasets generados por python/gen_data.py.

export interface Dataset {
  name: string;
  n: number;
  d: number;
  c: number; // d + 1 (columna de sesgo)
  X: Float32Array; // row-major, n × c
  y: Float32Array;
  thetaRef: number[];
  mseRef: number;
}

// En local BASE_URL es "/"; en GitHub Pages es "/webgpu-linreg/".
const BASE = import.meta.env.BASE_URL;

export const DATASET_NAMES: string[] = [
  ...[1_000, 10_000, 100_000, 1_000_000].flatMap((n) => [2, 10, 100].map((d) => `N${n}_D${d}`)),
  'california',
];

/** Devuelve los datasets que existen en la carpeta data/. */
export async function availableDatasets(): Promise<string[]> {
  const found = await Promise.all(
    DATASET_NAMES.map(async (name) => {
      try {
        const r = await fetch(`${BASE}data/${name}/meta.json`, { method: 'HEAD' });
        const type = r.headers.get('content-type') || '';
        return r.ok && !type.includes('text/html') ? name : null;
      } catch {
        return null;
      }
    }),
  );
  return found.filter((x): x is string => x !== null);
}

export async function loadDataset(name: string): Promise<Dataset> {
  const base = `${BASE}data/${name}`;
  let meta: any;
  try {
    meta = await (await fetch(`${base}/meta.json`)).json();
  } catch {
    throw new Error(`No se encontró data/${name}. Genera los datos con: py python\\gen_data.py`);
  }
  const [xb, yb] = await Promise.all([
    fetch(`${base}/X.bin`).then((r) => r.arrayBuffer()),
    fetch(`${base}/y.bin`).then((r) => r.arrayBuffer()),
  ]);
  const X = new Float32Array(xb);
  const y = new Float32Array(yb);
  if (X.length !== meta.N * meta.cols || y.length !== meta.N) {
    throw new Error(`Los archivos de data/${name} no coinciden con su meta.json. Vuelve a generarlos.`);
  }
  return { name, n: meta.N, d: meta.D, c: meta.cols, X, y, thetaRef: meta.theta_ref, mseRef: meta.mse_ref };
}
