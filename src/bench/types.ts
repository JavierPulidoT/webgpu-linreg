// types.ts — Formato de cada medición (una fila del CSV de resultados).

export type Impl = 'webgpu' | 'tfjs-webgpu' | 'tfjs-webgl' | 'tfjs-cpu';

export interface RunResult {
  impl: Impl;
  dataset: string;
  n: number;
  d: number;
  epochs: number;
  alpha: number;
  rep: number;          // 0 = calentamiento (se descarta en el análisis)
  warmup: boolean;
  workgroupSize: number | '';
  layout: string;
  epochsPerSubmit: number | '';
  initMs: number;
  compileMs: number;
  uploadMs: number;
  trainMs: number;
  msPerEpoch: number;
  gpuMs: number | '';
  readbackMs: number;
  mse: number;          // calculado en CPU (float64) con el theta final
  r2: number;
  mseRef: number;       // solución exacta (NumPy, float64)
  thetaMaxDiff: number; // max |theta − theta_ref|
}

export const CSV_COLUMNS: (keyof RunResult)[] = [
  'impl', 'dataset', 'n', 'd', 'epochs', 'alpha', 'rep', 'warmup', 'workgroupSize', 'layout',
  'epochsPerSubmit', 'initMs', 'compileMs', 'uploadMs', 'trainMs', 'msPerEpoch', 'gpuMs',
  'readbackMs', 'mse', 'r2', 'mseRef', 'thetaMaxDiff',
];
