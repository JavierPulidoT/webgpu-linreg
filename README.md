# Regresión lineal vectorizada en WebGPU

Implementación del descenso de gradiente para regresión lineal escrita directamente en
**WGSL** (WebGPU Shading Language), sin librerías de machine learning, y comparada contra
**TensorFlow.js** (backends WebGPU, WebGL y CPU) y contra **NumPy, TensorFlow y PyTorch**
en Python, sobre la misma máquina.

Proyecto final de la Maestría en Inteligencia Artificial.

## Demo en línea

**https://javierpulidot.github.io/webgpu-linreg/**

La página se ejecuta por completo en tu navegador y con tu propia GPU: detecta el adaptador WebGPU
de tu equipo y mide ahí mismo. Requiere un navegador con WebGPU (Chrome o Edge recientes).
La versión en línea incluye los datasets de hasta 10⁵ filas y California Housing; los de 10⁶ filas
se generan localmente con `python/gen_data.py`. GitHub Actions publica la página en cada push a `main`
(`.github/workflows/deploy.yml`).

## Qué hace

En cada época se aplica la actualización vectorizada

    θ := θ − (α / m) · Xᵀ (Xθ − y)

con tres compute shaders que corren por completo en la GPU:

| Kernel | Archivo | Qué calcula | Paralelismo |
|---|---|---|---|
| Residuo | `src/core/shaders/residual.wgsl` | r = Xθ − y | un hilo por fila |
| Gradiente | `src/core/shaders/gradient.wgsl` | sumas parciales de Xᵀr | rejilla (columna × bloque de filas), reducción en memoria compartida |
| Actualización | `src/core/shaders/update.wgsl` | θ −= (α/m)·Σ parciales | un workgroup por parámetro |
| MSE | `src/core/shaders/mse.wgsl` | mean(r²) en dos etapas | se guarda en un historial en la GPU |

Decisiones de diseño:

- **X por columnas.** La matriz se sube transpuesta (columna por columna) para que los hilos
  vecinos lean direcciones contiguas en los dos kernels principales. La disposición por filas
  sigue disponible para comparar.
- **Sin ida y vuelta a la CPU.** Todas las épocas se codifican en uno o varios command buffers;
  θ y el historial de MSE se leen una sola vez al final.
- **Parámetros ajustables sin recompilar el código:** el tamaño de workgroup y la disposición de X
  son constantes `override` de WGSL.
- **Medición precisa:** si la GPU expone `timestamp-query`, se mide el tiempo dentro de la GPU
  además del tiempo de reloj.

## Requisitos

- Node.js 20 o superior
- Python 3.12 con `numpy pandas matplotlib scikit-learn tensorflow torch`
- Chrome o Edge reciente con WebGPU (compruébalo en https://webgpucheck.com)

## Cómo reproducir el experimento

```powershell
# 1. Instalar dependencias
npm install
py -m pip install numpy pandas matplotlib scikit-learn tensorflow torch

# 2. Generar los datos (sintéticos con semilla fija; --california agrega el dataset real)
py python\gen_data.py
py python\gen_data.py --california

# 3. Benchmark en el navegador
npm run dev
```

En la página que se abre:

1. Marca las implementaciones a comparar y pulsa **Medir todos los datasets**.
2. Al terminar, descarga **web_results.csv** y **web_histories.json** y guárdalos en `results/`.

```powershell
# 4. Baseline en Python (misma máquina, mismos datos y parámetros)
py python\baseline.py

# 5. Tablas y figuras para el artículo
py python\plots.py
```

Las figuras quedan en `paper/figs/` y las tablas (`summary.csv`, `speedup.csv`, `break_even.csv`) en `results/`.

Para que los tiempos de GPU sean precisos en Chrome, activa `chrome://flags` → **WebGPU Developer Features**.
Conecta la laptop a la corriente y cierra otras aplicaciones durante las mediciones.

## Protocolo de medición

- Mismos datos binarios (float32), α, número de épocas y θ inicial = 0 en todas las implementaciones.
- Cada configuración se repite R + 1 veces; la primera es de calentamiento y se descarta. Se reporta la mediana y el rango intercuartílico.
- Tiempos registrados: inicialización del dispositivo, compilación de shaders, subida de datos CPU→GPU, entrenamiento, tiempo por época, tiempo dentro de la GPU y lectura GPU→CPU.
- Precisión: MSE y R² calculados en float64 sobre el θ final de cada implementación, y la diferencia máxima con la solución exacta de mínimos cuadrados (`theta_ref`, NumPy en float64).

## Estructura

```
src/
  core/            implementación propia (sin librerías de ML)
    gpu.ts         inicialización de WebGPU y límites del dispositivo
    linreg.ts      buffers, pipelines y bucle de entrenamiento
    shaders/       kernels WGSL
  baselines/tfjs.ts  baseline TensorFlow.js
  bench/           carga de datos, métricas y exportación
  main.ts          interfaz del benchmark
python/
  gen_data.py      generador de datasets
  baseline.py      baseline NumPy / TensorFlow / PyTorch
  plots.py         tablas y figuras
results/           CSV de resultados
paper/             artículo en Typst (formato Springer LNCS)
```

La carpeta `data/` no se sube al repositorio: se regenera con `gen_data.py` (semilla 42).
