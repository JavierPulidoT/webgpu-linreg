// metrics.ts — Métricas calculadas en CPU (float64) e iguales para todas las implementaciones.

export function evaluate(X: Float32Array, y: Float32Array, theta: ArrayLike<number>, n: number, c: number) {
  let mean = 0;
  for (let i = 0; i < n; i++) mean += y[i];
  mean /= n;
  let sse = 0;
  let sst = 0;
  for (let i = 0; i < n; i++) {
    let pred = 0;
    const row = i * c;
    for (let j = 0; j < c; j++) pred += X[row + j] * theta[j];
    const e = pred - y[i];
    sse += e * e;
    const dy = y[i] - mean;
    sst += dy * dy;
  }
  return { mse: sse / n, r2: 1 - sse / sst };
}

export function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let m = 0;
  for (let j = 0; j < a.length; j++) m = Math.max(m, Math.abs(a[j] - b[j]));
  return m;
}

export function median(xs: number[]): number {
  const s = [...xs].sort((p, q) => p - q);
  const k = Math.floor(s.length / 2);
  return s.length % 2 ? s[k] : (s[k - 1] + s[k]) / 2;
}
