// tfjs.ts — Baseline: el mismo descenso de gradiente con TensorFlow.js.
// Está separado del núcleo: la implementación WebGPU propia no usa TensorFlow.

import * as tf from '@tensorflow/tfjs';
import '@tensorflow/tfjs-backend-webgpu';

export type TfBackend = 'webgpu' | 'webgl' | 'cpu';

export interface TfResult {
  theta: Float32Array;
  history: { epoch: number; mse: number }[];
  initMs: number;     // activar el backend
  uploadMs: number;   // crear los tensores en el dispositivo
  compileMs: number;  // primera época (TF compila sus shaders de forma perezosa)
  trainMs: number;
  readbackMs: number;
}

export async function runTfjs(
  backend: TfBackend,
  X: Float32Array, y: Float32Array, n: number, c: number,
  epochs: number, alpha: number, logEvery: number,
): Promise<TfResult> {
  const i0 = performance.now();
  const ok = await tf.setBackend(backend);
  if (!ok) throw new Error(`TensorFlow.js no pudo activar el backend "${backend}".`);
  await tf.ready();
  const initMs = performance.now() - i0;

  // Subida de datos: crear tensores y forzar que existan en el dispositivo.
  const u0 = performance.now();
  const Xt = tf.tensor2d(X, [n, c]);
  const yt = tf.tensor2d(y, [n, 1]);
  const touch = tf.add(tf.sum(Xt), tf.sum(yt));
  await touch.data();
  touch.dispose();
  const uploadMs = performance.now() - u0;

  const theta = tf.variable(tf.zeros([c, 1]));
  const scale = alpha / n;

  // Una época: theta := theta − (alpha/n) · Xᵀ(Xθ − y). Devuelve el MSE si se pide.
  const step = (log: boolean): tf.Scalar | null =>
    tf.tidy(() => {
      const r = tf.sub(tf.matMul(Xt, theta), yt);
      const g = tf.matMul(Xt, r, true, false);
      theta.assign(tf.sub(theta, tf.mul(g, scale)));
      return log ? (tf.mean(tf.square(r)) as tf.Scalar) : null;
    });
  const finalMse = (): tf.Scalar =>
    tf.tidy(() => tf.mean(tf.square(tf.sub(tf.matMul(Xt, theta), yt))) as tf.Scalar);

  // Calentamiento: la primera época compila los shaders de TF. Se mide aparte.
  const c0 = performance.now();
  const warm = step(true);
  await warm!.data();
  warm!.dispose();
  const compileMs = performance.now() - c0;
  theta.assign(tf.zeros([c, 1]));

  // Entrenamiento: sin sincronizar con la CPU hasta el final.
  const t0 = performance.now();
  const mseTensors: tf.Scalar[] = [];
  const epochsLogged: number[] = [];
  for (let e = 0; e < epochs; e++) {
    const m = step(e % logEvery === 0);
    if (m) { mseTensors.push(m); epochsLogged.push(e); }
  }
  mseTensors.push(finalMse());
  epochsLogged.push(epochs);
  const thetaData = (await theta.data()) as Float32Array;
  const trainMs = performance.now() - t0;

  const r0 = performance.now();
  const mseValues = await Promise.all(mseTensors.map((m) => m.data()));
  const readbackMs = performance.now() - r0;

  mseTensors.forEach((m) => m.dispose());
  Xt.dispose();
  yt.dispose();
  theta.dispose();

  return {
    theta: new Float32Array(thetaData),
    history: epochsLogged.map((epoch, k) => ({ epoch, mse: mseValues[k][0] })),
    initMs, uploadMs, compileMs, trainMs, readbackMs,
  };
}
