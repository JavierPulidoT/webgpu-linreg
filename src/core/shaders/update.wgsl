// update.wgsl — Kernel 3: suma las parciales y actualiza theta
// Un workgroup por parámetro j:  theta[j] -= (alpha / n) · sum_k part[k, j]

@group(0) @binding(1) var<storage, read> part: array<f32>;
@group(0) @binding(2) var<storage, read_write> theta: array<f32>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3u,
        @builtin(local_invocation_index) lid: u32) {
  let j = wg.x;
  var acc = 0.0;
  for (var k = lid; k < P.nchunks; k += WG) {
    acc += part[k * P.c + j];
  }
  let g = wg_reduce(lid, acc);
  if (lid == 0u) {
    theta[j] = theta[j] - P.scale * g;
  }
}
