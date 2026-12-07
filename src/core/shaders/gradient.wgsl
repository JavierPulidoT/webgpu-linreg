// gradient.wgsl — Kernel 2: sumas parciales de g = Xᵀ·r
// Rejilla 2D de workgroups: (columna j, bloque de filas k).
// Cada workgroup suma X[i, j]·r[i] sobre su bloque de filas con una
// reducción en memoria compartida y escribe una suma parcial.

@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> r: array<f32>;
@group(0) @binding(3) var<storage, read_write> part: array<f32>;

fn xat(i: u32, j: u32) -> f32 {
  if (ROW_MAJOR) { return X[i * P.c + j]; }
  return X[j * P.n + i];
}

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3u,
        @builtin(local_invocation_index) lid: u32) {
  let j = wg.x;
  let k = wg.y;
  let start = k * P.chunk;
  let end = min(start + P.chunk, P.n);

  var acc = 0.0;
  for (var i = start + lid; i < end; i += WG) {
    acc += xat(i, j) * r[i];
  }

  let s = wg_reduce(lid, acc);
  if (lid == 0u) {
    part[k * P.c + j] = s;
  }
}
