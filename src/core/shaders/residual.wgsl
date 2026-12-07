// residual.wgsl — Kernel 1: r = X·theta − y
// Un hilo por fila. Cada hilo hace el producto punto de su fila con theta.

@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> y: array<f32>;
@group(0) @binding(3) var<storage, read> theta: array<f32>;
@group(0) @binding(4) var<storage, read_write> r: array<f32>;

fn xat(i: u32, j: u32) -> f32 {
  if (ROW_MAJOR) { return X[i * P.c + j]; }
  return X[j * P.n + i];
}

@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= P.n) { return; }
  var acc = 0.0;
  for (var j = 0u; j < P.c; j++) {
    acc += xat(i, j) * theta[j];
  }
  r[i] = acc - y[i];
}
