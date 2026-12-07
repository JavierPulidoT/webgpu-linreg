// common.wgsl — Declaraciones compartidas por todos los kernels.
// Se antepone a cada shader desde linreg.ts.

// Constantes "override": se fijan al crear el pipeline, sin recompilar el código.
override WG: u32 = 256u;           // hilos por workgroup (potencia de 2)
override ROW_MAJOR: bool = false;  // false = X por columnas (accesos coalescentes)

struct Params {
  n: u32,        // filas (instancias)
  c: u32,        // columnas = D + 1 (incluye el sesgo)
  chunk: u32,    // filas que procesa cada workgroup en las reducciones
  nchunks: u32,  // número de bloques de filas = ceil(n / chunk)
  scale: f32,    // alpha / n
}

@group(0) @binding(0) var<uniform> P: Params;

// Memoria compartida del workgroup para las reducciones paralelas.
var<workgroup> sh: array<f32, WG>;

// Reducción en árbol dentro del workgroup: suma los WG valores en log2(WG) pasos.
fn wg_reduce(lid: u32, v: f32) -> f32 {
  sh[lid] = v;
  workgroupBarrier();
  for (var s = WG / 2u; s > 0u; s = s >> 1u) {
    if (lid < s) {
      sh[lid] = sh[lid] + sh[lid + s];
    }
    workgroupBarrier();
  }
  return sh[0];
}
