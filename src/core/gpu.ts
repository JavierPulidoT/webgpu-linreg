// gpu.ts — Inicialización del dispositivo WebGPU.

export interface GpuContext {
  device: GPUDevice;
  vendor: string;
  architecture: string;
  description: string;
  hasTimestamps: boolean;
  maxStorageBufferBindingSize: number;
  maxBufferSize: number;
  maxWorkgroupSize: number;
  initMs: number;
}

export async function initGpu(): Promise<GpuContext> {
  if (!('gpu' in navigator)) {
    throw new Error(
      'Este navegador no expone WebGPU. Abre la app en Chrome o Edge reciente, desde localhost o HTTPS.',
    );
  }
  const t0 = performance.now();
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) {
    throw new Error('No se encontró un adaptador WebGPU. Revisa que la aceleración por hardware esté activada en Chrome.');
  }

  const hasTimestamps = adapter.features.has('timestamp-query');
  const L = adapter.limits;

  // Pedimos los límites máximos del adaptador: los valores por defecto (128 MB por
  // binding) no alcanzan para N = 10^6 con D = 100 (~400 MB).
  const device = await adapter.requestDevice({
    requiredFeatures: hasTimestamps ? ['timestamp-query'] : [],
    requiredLimits: {
      maxStorageBufferBindingSize: L.maxStorageBufferBindingSize,
      maxBufferSize: L.maxBufferSize,
      maxComputeWorkgroupSizeX: L.maxComputeWorkgroupSizeX,
      maxComputeInvocationsPerWorkgroup: L.maxComputeInvocationsPerWorkgroup,
      maxComputeWorkgroupStorageSize: L.maxComputeWorkgroupStorageSize,
    },
  });

  device.lost.then((info) => console.error('Dispositivo WebGPU perdido:', info.message));
  device.addEventListener('uncapturederror', (ev) => {
    console.error('Error WebGPU:', (ev as GPUUncapturedErrorEvent).error.message);
  });

  const initMs = performance.now() - t0;
  const info = adapter.info;
  return {
    device,
    vendor: info?.vendor || 'desconocido',
    architecture: info?.architecture || 'desconocida',
    description: info?.description || '',
    hasTimestamps,
    maxStorageBufferBindingSize: L.maxStorageBufferBindingSize,
    maxBufferSize: L.maxBufferSize,
    maxWorkgroupSize: Math.min(L.maxComputeWorkgroupSizeX, L.maxComputeInvocationsPerWorkgroup),
    initMs,
  };
}
