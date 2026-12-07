// mse.wgsl — MSE = mean(r²) calculado en la GPU, en dos etapas.
// El resultado se guarda en hist[] para no leer de vuelta a la CPU en cada época.

@group(0) @binding(1) var<storage, read> r: array<f32>;
@group(0) @binding(2) var<storage, read_write> mpart: array<f32>;
@group(0) @binding(3) var<storage, read_write> hist: array<f32>;
@group(0) @binding(4) var<storage, read_write> counter: array<u32>;

// Etapa 1: cada workgroup suma r² sobre su bloque de filas.
@compute @workgroup_size(WG)
fn mse_partial(@builtin(workgroup_id) wg: vec3u,
               @builtin(local_invocation_index) lid: u32) {
  let start = wg.x * P.chunk;
  let end = min(start + P.chunk, P.n);
  var acc = 0.0;
  for (var i = start + lid; i < end; i += WG) {
    let e = r[i];
    acc += e * e;
  }
  let s = wg_reduce(lid, acc);
  if (lid == 0u) {
    mpart[wg.x] = s;
  }
}

// Etapa 2: un solo workgroup suma las parciales y guarda el MSE en el historial.
@compute @workgroup_size(WG)
fn mse_final(@builtin(local_invocation_index) lid: u32) {
  var acc = 0.0;
  for (var k = lid; k < P.nchunks; k += WG) {
    acc += mpart[k];
  }
  let s = wg_reduce(lid, acc);
  if (lid == 0u) {
    let idx = counter[0];
    hist[idx] = s / f32(P.n);
    counter[0] = idx + 1u;
  }
}
