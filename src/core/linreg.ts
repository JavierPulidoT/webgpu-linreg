// linreg.ts — Regresión lineal por descenso de gradiente en WebGPU (sin librerías de ML).
//
// Cada época ejecuta, sin salir de la GPU:
//   1. residual:  r = X·theta − y
//   2. gradient:  sumas parciales de Xᵀ·r (reducción en memoria compartida)
//   3. update:    theta -= (alpha / n) · Σ parciales
// y cada `logEvery` épocas calcula el MSE en la GPU y lo guarda en un historial.

import { GpuContext } from './gpu';
import commonWGSL from './shaders/common.wgsl?raw';
import residualWGSL from './shaders/residual.wgsl?raw';
import gradientWGSL from './shaders/gradient.wgsl?raw';
import updateWGSL from './shaders/update.wgsl?raw';
import mseWGSL from './shaders/mse.wgsl?raw';

export type Layout = 'col' | 'row';

export interface WebGPUOptions {
  workgroupSize: number; // 64, 128, 256, 512...
  layout: Layout;        // 'col' = X por columnas (recomendado), 'row' = por filas
  rowsPerThread: number; // filas que suma cada hilo en las reducciones
}

export interface TrainOptions {
  epochs: number;
  alpha: number;
  logEvery: number;        // registrar MSE cada k épocas
  epochsPerSubmit: number; // épocas por command buffer (0 = todas en uno)
}

export interface TrainResult {
  theta: Float32Array;
  history: { epoch: number; mse: number }[];
  trainMs: number;          // reloj de pared, de la primera orden a la GPU terminada
  gpuMs: number | null;     // tiempo medido dentro de la GPU (timestamp-query)
  readbackMs: number;       // copiar theta e historial de GPU a CPU
}

export class WebGPULinearRegression {
  private dev: GPUDevice;
  private pipes!: Record<'residual' | 'gradient' | 'update' | 'msePartial' | 'mseFinal', GPUComputePipeline>;
  private bufs: GPUBuffer[] = [];
  private b!: Record<'params' | 'X' | 'y' | 'theta' | 'r' | 'part' | 'mpart' | 'hist' | 'counter', GPUBuffer>;
  private groups!: Record<'residual' | 'gradient' | 'update' | 'msePartial' | 'mseFinal', GPUBindGroup>;
  private n = 0;
  private c = 0;
  private chunk = 0;
  private nchunks = 0;
  private histCap = 0;

  constructor(private ctx: GpuContext, private opts: WebGPUOptions) {
    this.dev = ctx.device;
  }

  /** Compila los shaders WGSL y crea los pipelines. Devuelve el tiempo en ms. */
  async compile(): Promise<number> {
    const t0 = performance.now();
    const constants = { WG: this.opts.workgroupSize, ROW_MAJOR: this.opts.layout === 'row' ? 1 : 0 };
    const make = async (src: string, entryPoint: string, label: string) => {
      const module = this.dev.createShaderModule({ label, code: commonWGSL + '\n' + src });
      const info = await module.getCompilationInfo();
      const errors = info.messages.filter((m) => m.type === 'error');
      if (errors.length) {
        throw new Error(`Error compilando ${label}: ` + errors.map((m) => `línea ${m.lineNum}: ${m.message}`).join('; '));
      }
      return this.dev.createComputePipelineAsync({
        label,
        layout: 'auto',
        compute: { module, entryPoint, constants },
      });
    };
    const [residual, gradient, update, msePartial, mseFinal] = await Promise.all([
      make(residualWGSL, 'main', 'residual'),
      make(gradientWGSL, 'main', 'gradient'),
      make(updateWGSL, 'main', 'update'),
      make(mseWGSL, 'mse_partial', 'mse_partial'),
      make(mseWGSL, 'mse_final', 'mse_final'),
    ]);
    this.pipes = { residual, gradient, update, msePartial, mseFinal };
    return performance.now() - t0;
  }

  /**
   * Sube X (row-major, n × c) e y a la GPU y crea los buffers de trabajo.
   * Si layout = 'col', X se transpone en CPU antes de subirlo (tiempo incluido).
   * Devuelve el tiempo total de transferencia en ms.
   */
  async upload(X: Float32Array, y: Float32Array, n: number, c: number, maxLogPoints: number): Promise<number> {
    this.destroyBuffers();
    const t0 = performance.now();
    this.n = n;
    this.c = c;
    this.chunk = this.opts.workgroupSize * this.opts.rowsPerThread;
    this.nchunks = Math.ceil(n / this.chunk);
    this.histCap = maxLogPoints;

    const xBytes = n * c * 4;
    if (xBytes > this.ctx.maxStorageBufferBindingSize) {
      throw new Error(
        `X ocupa ${(xBytes / 2 ** 20).toFixed(0)} MB y tu GPU permite ${(this.ctx.maxStorageBufferBindingSize / 2 ** 20).toFixed(0)} MB por buffer. Usa un dataset más pequeño.`,
      );
    }

    let Xgpu = X;
    if (this.opts.layout === 'col') {
      Xgpu = new Float32Array(n * c);
      for (let i = 0; i < n; i++) {
        const row = i * c;
        for (let j = 0; j < c; j++) Xgpu[j * n + i] = X[row + j];
      }
    }

    const S = GPUBufferUsage;
    const mk = (label: string, size: number, usage: number) => {
      const buf = this.dev.createBuffer({ label, size: Math.max(16, Math.ceil(size / 4) * 4), usage });
      this.bufs.push(buf);
      return buf;
    };
    this.b = {
      params: mk('params', 32, S.UNIFORM | S.COPY_DST),
      X: mk('X', xBytes, S.STORAGE | S.COPY_DST),
      y: mk('y', n * 4, S.STORAGE | S.COPY_DST),
      theta: mk('theta', c * 4, S.STORAGE | S.COPY_DST | S.COPY_SRC),
      r: mk('r', n * 4, S.STORAGE),
      part: mk('part', this.nchunks * c * 4, S.STORAGE),
      mpart: mk('mpart', this.nchunks * 4, S.STORAGE),
      hist: mk('hist', maxLogPoints * 4, S.STORAGE | S.COPY_SRC),
      counter: mk('counter', 4, S.STORAGE | S.COPY_DST),
    };

    const q = this.dev.queue;
    q.writeBuffer(this.b.X, 0, Xgpu);
    q.writeBuffer(this.b.y, 0, y);
    await q.onSubmittedWorkDone();
    const uploadMs = performance.now() - t0;

    const bg = (pipe: GPUComputePipeline, entries: [number, GPUBuffer][]) =>
      this.dev.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: entries.map(([binding, buffer]) => ({ binding, resource: { buffer } })),
      });
    const p = this.pipes;
    const b = this.b;
    this.groups = {
      residual: bg(p.residual, [[0, b.params], [1, b.X], [2, b.y], [3, b.theta], [4, b.r]]),
      gradient: bg(p.gradient, [[0, b.params], [1, b.X], [2, b.r], [3, b.part]]),
      update: bg(p.update, [[0, b.params], [1, b.part], [2, b.theta]]),
      msePartial: bg(p.msePartial, [[0, b.params], [1, b.r], [2, b.mpart]]),
      mseFinal: bg(p.mseFinal, [[0, b.params], [2, b.mpart], [3, b.hist], [4, b.counter]]),
    };
    return uploadMs;
  }

  /** Entrena desde theta = 0. Todo el bucle de épocas corre en la GPU. */
  async train(t: TrainOptions): Promise<TrainResult> {
    const { epochs, alpha, logEvery } = t;
    const perSubmit = t.epochsPerSubmit > 0 ? t.epochsPerSubmit : epochs;
    const logEpochs: number[] = [];
    for (let e = 0; e < epochs; e += logEvery) logEpochs.push(e);
    logEpochs.push(epochs); // MSE final, después de la última actualización
    if (logEpochs.length > this.histCap) throw new Error('Historial de MSE más grande que el buffer reservado.');

    const q = this.dev.queue;
    const params = new ArrayBuffer(32);
    new Uint32Array(params, 0, 4).set([this.n, this.c, this.chunk, this.nchunks]);
    new Float32Array(params, 16, 1)[0] = alpha / this.n;
    q.writeBuffer(this.b.params, 0, params);
    q.writeBuffer(this.b.theta, 0, new Float32Array(this.c));
    q.writeBuffer(this.b.counter, 0, new Uint32Array(1));
    await q.onSubmittedWorkDone();

    const nSubmits = Math.ceil(epochs / perSubmit);
    const useTs = this.ctx.hasTimestamps && 2 * nSubmits <= 4096;
    let querySet: GPUQuerySet | null = null;
    if (useTs) querySet = this.dev.createQuerySet({ type: 'timestamp', count: 2 * nSubmits });

    const wg = this.opts.workgroupSize;
    const rowGroups = Math.ceil(this.n / wg);
    const g = this.groups;
    const p = this.pipes;
    const dispatch = (pass: GPUComputePassEncoder, pipe: GPUComputePipeline, group: GPUBindGroup, x: number, y = 1) => {
      pass.setPipeline(pipe);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(x, y);
    };
    const logMse = (pass: GPUComputePassEncoder) => {
      dispatch(pass, p.msePartial, g.msePartial, this.nchunks);
      dispatch(pass, p.mseFinal, g.mseFinal, 1);
    };

    const t0 = performance.now();
    for (let s = 0; s < nSubmits; s++) {
      const enc = this.dev.createCommandEncoder();
      const pass = enc.beginComputePass(
        querySet ? { timestampWrites: { querySet, beginningOfPassWriteIndex: 2 * s, endOfPassWriteIndex: 2 * s + 1 } } : {},
      );
      const eEnd = Math.min(epochs, (s + 1) * perSubmit);
      for (let e = s * perSubmit; e < eEnd; e++) {
        dispatch(pass, p.residual, g.residual, rowGroups);
        if (e % logEvery === 0) logMse(pass);
        dispatch(pass, p.gradient, g.gradient, this.c, this.nchunks);
        dispatch(pass, p.update, g.update, this.c);
      }
      if (s === nSubmits - 1) {
        dispatch(pass, p.residual, g.residual, rowGroups);
        logMse(pass);
      }
      pass.end();
      q.submit([enc.finish()]);
    }
    await q.onSubmittedWorkDone();
    const trainMs = performance.now() - t0;

    // Lectura de resultados (GPU -> CPU)
    const r0 = performance.now();
    const S = GPUBufferUsage;
    const thetaRead = this.dev.createBuffer({ size: this.c * 4, usage: S.MAP_READ | S.COPY_DST });
    const histRead = this.dev.createBuffer({ size: logEpochs.length * 4, usage: S.MAP_READ | S.COPY_DST });
    const enc = this.dev.createCommandEncoder();
    enc.copyBufferToBuffer(this.b.theta, 0, thetaRead, 0, this.c * 4);
    enc.copyBufferToBuffer(this.b.hist, 0, histRead, 0, logEpochs.length * 4);
    q.submit([enc.finish()]);
    await Promise.all([thetaRead.mapAsync(GPUMapMode.READ), histRead.mapAsync(GPUMapMode.READ)]);
    const theta = new Float32Array(thetaRead.getMappedRange().slice(0));
    const hist = new Float32Array(histRead.getMappedRange().slice(0));
    thetaRead.destroy();
    histRead.destroy();
    const readbackMs = performance.now() - r0;

    let gpuMs: number | null = null;
    if (querySet) gpuMs = await this.readTimestamps(querySet, nSubmits);

    return {
      theta,
      history: logEpochs.map((epoch, k) => ({ epoch, mse: hist[k] })),
      trainMs,
      gpuMs,
      readbackMs,
    };
  }

  private async readTimestamps(querySet: GPUQuerySet, nSubmits: number): Promise<number> {
    const count = 2 * nSubmits;
    const S = GPUBufferUsage;
    const resolve = this.dev.createBuffer({ size: count * 8, usage: S.QUERY_RESOLVE | S.COPY_SRC });
    const read = this.dev.createBuffer({ size: count * 8, usage: S.MAP_READ | S.COPY_DST });
    const enc = this.dev.createCommandEncoder();
    enc.resolveQuerySet(querySet, 0, count, resolve, 0);
    enc.copyBufferToBuffer(resolve, 0, read, 0, count * 8);
    this.dev.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const ts = new BigUint64Array(read.getMappedRange());
    let ns = 0n;
    for (let s = 0; s < nSubmits; s++) {
      const a = ts[2 * s];
      const b = ts[2 * s + 1];
      if (b > a) ns += b - a;
    }
    read.unmap();
    read.destroy();
    resolve.destroy();
    querySet.destroy();
    return Number(ns) / 1e6;
  }

  destroyBuffers(): void {
    for (const buf of this.bufs) buf.destroy();
    this.bufs = [];
  }
}
