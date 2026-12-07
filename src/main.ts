// main.ts — Interfaz del benchmark: ejecuta las implementaciones, grafica el MSE
// y exporta los resultados para el análisis en Python.

import Chart from 'chart.js/auto';
import { GpuContext, initGpu } from './core/gpu';
import { Layout, WebGPULinearRegression } from './core/linreg';
import { runTfjs, TfBackend } from './baselines/tfjs';
import { availableDatasets, Dataset, loadDataset } from './bench/data';
import { evaluate, maxAbsDiff, median } from './bench/metrics';
import { Impl, RunResult } from './bench/types';
import { downloadCsv, downloadHistories } from './bench/export';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

const IMPL_LABEL: Record<Impl, string> = {
  'webgpu': 'WebGPU propio',
  'tfjs-webgpu': 'TF.js (WebGPU)',
  'tfjs-webgl': 'TF.js (WebGL)',
  'tfjs-cpu': 'TF.js (CPU)',
};

let gpu: GpuContext | null = null;
let stopRequested = false;
const runErrors: string[] = [];
const results: RunResult[] = [];
const histories: Record<string, { epoch: number; mse: number }[]> = {};
let chart: Chart | null = null;

// ---------- Estado de la interfaz ----------

function setStatus(msg: string, isError = false) {
  const el = $('status');
  el.textContent = msg;
  el.classList.toggle('error', isError);
}

function setRunning(running: boolean) {
  for (const id of ['run-one', 'run-grid']) ($(id) as HTMLButtonElement).disabled = running;
  ($('stop') as HTMLButtonElement).disabled = !running;
  const has = results.length > 0;
  for (const id of ['dl-csv', 'dl-json', 'clear']) ($(id) as HTMLButtonElement).disabled = running || !has;
}

const tick = () => new Promise((r) => setTimeout(r, 0));

function readSettings() {
  const num = (id: string) => Number(($(id) as HTMLInputElement).value);
  const impls = [...document.querySelectorAll<HTMLInputElement>('input[name="impl"]:checked')].map((i) => i.value as Impl);
  return {
    epochs: Math.max(1, Math.floor(num('epochs'))),
    alpha: num('alpha'),
    logEvery: Math.max(1, Math.floor(num('logEvery'))),
    reps: Math.max(1, Math.floor(num('reps'))),
    impls,
    wg: num('wg'),
    layout: ($('layout') as HTMLSelectElement).value as Layout,
    perSubmit: num('perSubmit'),
  };
}

// ---------- Gráfica de convergencia ----------

function cssVar(name: string) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function implColor(impl: Impl) {
  return { 'webgpu': cssVar('--gpu'), 'tfjs-webgpu': cssVar('--tf'), 'tfjs-webgl': '#9b6bd3', 'tfjs-cpu': '#7a8494' }[impl];
}

function drawChart(datasetName: string) {
  $('chart-dataset').textContent = datasetName;
  const series = (Object.keys(IMPL_LABEL) as Impl[])
    .filter((impl) => histories[`${impl}|${datasetName}`])
    .map((impl) => ({
      label: IMPL_LABEL[impl],
      data: histories[`${impl}|${datasetName}`].map((p) => ({ x: p.epoch, y: p.mse })),
      borderColor: implColor(impl),
      backgroundColor: implColor(impl),
      borderWidth: impl === 'webgpu' ? 2.5 : 1.5,
      borderDash: impl === 'webgpu' ? [] : [6, 4],
      pointRadius: 0,
    }));
  const text = cssVar('--muted');
  const grid = cssVar('--rule');
  if (chart) chart.destroy();
  chart = new Chart($('chart') as HTMLCanvasElement, {
    type: 'line',
    data: { datasets: series },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      parsing: false,
      scales: {
        x: { type: 'linear', title: { display: true, text: 'Época', color: text }, ticks: { color: text }, grid: { color: grid } },
        y: { type: 'logarithmic', title: { display: true, text: 'MSE (escala log)', color: text }, ticks: { color: text }, grid: { color: grid } },
      },
      plugins: { legend: { labels: { color: text } } },
    },
  });
}

// ---------- Tabla de resultados ----------

function fmt(x: number, digits = 2) {
  if (!Number.isFinite(x)) return '—';
  if (Math.abs(x) >= 1000) return x.toLocaleString('es', { maximumFractionDigits: 0 });
  return x.toFixed(digits);
}

function renderTable() {
  const measured = results.filter((r) => !r.warmup);
  const groups = new Map<string, RunResult[]>();
  for (const r of measured) {
    const k = `${r.dataset}|${r.impl}`;
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k)!.push(r);
  }
  const rows = [...groups.values()].map((rs) => {
    const r = rs[rs.length - 1];
    const med = (k: keyof RunResult) => median(rs.map((x) => Number(x[k])));
    const cls = r.impl === 'webgpu' ? 'impl-webgpu' : 'impl-tf';
    return `<tr>
      <td>${r.dataset}</td>
      <td class="${cls}">${IMPL_LABEL[r.impl]}</td>
      <td class="num">${fmt(med('msPerEpoch'), 3)}</td>
      <td class="num">${fmt(med('trainMs'))}</td>
      <td class="num">${fmt(med('uploadMs'))}</td>
      <td class="num">${fmt(r.compileMs)}</td>
      <td class="num">${r.mse.toExponential(4)}</td>
      <td class="num">${r.r2.toFixed(5)}</td>
      <td class="num">${r.thetaMaxDiff.toExponential(1)}</td>
    </tr>`;
  });
  $('results').innerHTML = rows.join('');
  $('empty').hidden = rows.length > 0;
}

// ---------- Ejecución ----------

function record(base: Omit<RunResult, 'mse' | 'r2' | 'thetaMaxDiff' | 'mseRef' | 'msPerEpoch'>, ds: Dataset, theta: Float32Array) {
  const { mse, r2 } = evaluate(ds.X, ds.y, theta, ds.n, ds.c);
  results.push({
    ...base,
    msPerEpoch: base.trainMs / base.epochs,
    mse, r2,
    mseRef: ds.mseRef,
    thetaMaxDiff: maxAbsDiff(theta, ds.thetaRef),
  });
}

async function runOnDataset(name: string) {
  const s = readSettings();
  if (s.impls.length === 0) throw new Error('Marca al menos una implementación.');
  setStatus(`Cargando ${name}…`);
  await tick();
  const ds = await loadDataset(name);
  const histCap = Math.floor((s.epochs - 1) / s.logEvery) + 2;
  const common = { dataset: name, n: ds.n, d: ds.d, epochs: s.epochs, alpha: s.alpha };

  for (const impl of s.impls) {
    if (stopRequested) return;
    try {
      if (impl === 'webgpu') {
        if (!gpu) throw new Error('WebGPU no está disponible en este navegador.');
        const model = new WebGPULinearRegression(gpu, { workgroupSize: s.wg, layout: s.layout, rowsPerThread: 16 });
        setStatus(`${name}: compilando shaders WGSL…`);
        const compileMs = await model.compile();
        for (let rep = 0; rep <= s.reps && !stopRequested; rep++) {
          setStatus(`${name}: ${IMPL_LABEL[impl]}, ${rep === 0 ? 'calentamiento' : `repetición ${rep} de ${s.reps}`}…`);
          await tick();
          const uploadMs = await model.upload(ds.X, ds.y, ds.n, ds.c, histCap);
          const res = await model.train({ epochs: s.epochs, alpha: s.alpha, logEvery: s.logEvery, epochsPerSubmit: s.perSubmit });
          model.destroyBuffers();
          record({
            ...common, impl, rep, warmup: rep === 0,
            workgroupSize: s.wg, layout: s.layout, epochsPerSubmit: s.perSubmit,
            initMs: gpu.initMs, compileMs, uploadMs, trainMs: res.trainMs,
            gpuMs: res.gpuMs ?? '', readbackMs: res.readbackMs,
          }, ds, res.theta);
          histories[`${impl}|${name}`] = res.history;
        }
      } else {
        const backend = impl.replace('tfjs-', '') as TfBackend;
        if (backend === 'cpu' && ds.n * ds.c > 2_000_000) {
          setStatus(`${name}: se omite TF.js CPU porque tardaría demasiado con este tamaño.`);
          continue;
        }
        for (let rep = 0; rep <= s.reps && !stopRequested; rep++) {
          setStatus(`${name}: ${IMPL_LABEL[impl]}, ${rep === 0 ? 'calentamiento' : `repetición ${rep} de ${s.reps}`}…`);
          await tick();
          const res = await runTfjs(backend, ds.X, ds.y, ds.n, ds.c, s.epochs, s.alpha, s.logEvery);
          record({
            ...common, impl, rep, warmup: rep === 0,
            workgroupSize: '', layout: 'row', epochsPerSubmit: '',
            initMs: res.initMs, compileMs: res.compileMs, uploadMs: res.uploadMs, trainMs: res.trainMs,
            gpuMs: '', readbackMs: res.readbackMs,
          }, ds, res.theta);
          histories[`${impl}|${name}`] = res.history;
        }
      }
    } catch (err) {
      console.error(err);
      const msg = `${name}, ${IMPL_LABEL[impl]}: ${(err as Error).message}`;
      runErrors.push(msg);
      setStatus(msg, true);
      await new Promise((r) => setTimeout(r, 1500));
    }
    renderTable();
    drawChart(name);
    await tick();
  }
}

async function run(names: string[]) {
  stopRequested = false;
  runErrors.length = 0;
  setRunning(true);
  try {
    for (const name of names) {
      if (stopRequested) break;
      await runOnDataset(name);
    }
    const done = stopRequested
      ? 'Medición detenida.'
      : `Listo. ${results.filter((r) => !r.warmup).length} mediciones guardadas; descarga el CSV para el análisis.`;
    if (runErrors.length) setStatus(`${done} Fallaron ${runErrors.length}: ${runErrors.join(' | ')}`, true);
    else setStatus(done);
  } catch (err) {
    setStatus((err as Error).message, true);
  } finally {
    setRunning(false);
  }
}

// ---------- Arranque ----------

async function boot() {
  try {
    gpu = await initGpu();
    $('dev-gpu').textContent = `${gpu.vendor} ${gpu.architecture}`.trim();
    $('dev-ts').textContent = gpu.hasTimestamps ? 'disponibles' : 'no disponibles';
    $('dev-buf').textContent = `${(gpu.maxStorageBufferBindingSize / 2 ** 30).toFixed(1)} GB`;
  } catch (err) {
    $('dev-gpu').textContent = 'sin WebGPU';
    setStatus((err as Error).message, true);
  }

  const wgSel = $('wg') as HTMLSelectElement;
  const maxWg = gpu?.maxWorkgroupSize ?? 256;
  for (const v of [64, 128, 256, 512, 1024].filter((v) => v <= maxWg)) {
    wgSel.add(new Option(String(v), String(v), v === 256, v === 256));
  }

  const names = await availableDatasets();
  const dsSel = $('dataset') as HTMLSelectElement;
  for (const n of names) dsSel.add(new Option(n, n));
  $('dataset-hint').textContent = names.length
    ? `${names.length} datasets encontrados en data/.`
    : 'No hay datos. En la terminal corre: py python\\gen_data.py --quick y recarga la página.';
  if (!names.length) ($('run-one') as HTMLButtonElement).disabled = ($('run-grid') as HTMLButtonElement).disabled = true;

  $('run-one').onclick = () => run([dsSel.value]);
  $('run-grid').onclick = () => run(names);
  $('stop').onclick = () => { stopRequested = true; setStatus('Deteniendo al terminar la repetición actual…'); };
  $('dl-csv').onclick = () => downloadCsv(results);
  $('dl-json').onclick = () => downloadHistories(histories);
  $('clear').onclick = () => {
    results.length = 0;
    for (const k of Object.keys(histories)) delete histories[k];
    renderTable();
    chart?.destroy();
    chart = null;
    setRunning(false);
    setStatus('Resultados borrados.');
  };
  renderTable();
}

boot();
