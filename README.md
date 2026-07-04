# Detector geométrico de obstáculos y bordillos con LiDAR 3D

Pipeline de percepción LiDAR 3D de cuatro etapas para la detección de suelo,
bordillos y obstáculos en navegación autónoma. Método **puramente geométrico,
determinista y no supervisado**: sin aprendizaje profundo, sin GPU y sin
reentrenamiento. Generaliza entre sensores (Velodyne HDL-64E ↔ Velodyne Alpha
Prime VLS-128) y entre dominios (urbano ↔ *off-road*) sin reajuste manual, con
una caída de F1 de solo **0.03 pp** al pasar de SemanticKITTI a GOOSE. Ejecuta
en tiempo real sobre CPU (**11.2 Hz** en HDL-64E, **10.1 Hz** en VLS-128) gracias
a la aceleración nativa en C++.

## Arquitectura del pipeline

El sistema encadena cuatro etapas geométricas. La entrada es la nube de puntos
cruda de un único *frame* y la salida son las máscaras de obstáculo y bordillo,
los *clusters* de obstáculos y sus cajas delimitadoras orientadas (OBB).

![Flujo de datos del pipeline](docs/flujo_metodologia.png)

1. **Etapa 1 — Segmentación del suelo.** Patchwork++ ajusta planos locales por
   bin del CZM y un módulo de rechazo híbrido de paredes (WR) recupera los
   puntos verticales bajos que el ajuste plano tiende a absorber como suelo.
2. **Etapa 2 — Detección de bordillos.** Discontinuidad de altura entre anillos
   contiguos (Δz inter-anillo) validada por PCA local sobre el vecindario.
3. **Etapa 3 — Agrupamiento.** Componentes conexos sobre rejilla voxelizada
   (C++) o DBSCAN como *fallback* en Python puro.
4. **Etapa 4 — Extracción de OBB.** PCA por *cluster* para obtener una caja
   orientada compacta (centro, dimensiones, *yaw* y esquinas).

Salidas: `obs_mask` (N,) bool · `curb_mask` (N,) bool · `cluster_labels` (N,) int
· `pred_obbs` (lista de cajas orientadas).

## Resultados principales

Evaluación sobre SemanticKITTI *val* (seq 08) y GOOSE 3D *val* (961 *frames*,
8 escenarios *off-road* y suburbanos), con aceleración C++ activa. Las cifras
proceden de la memoria del TFG.

### Métricas principales (ambos datasets)

| Métrica | SemanticKITTI val | GOOSE val |
|---|---|---|
| **F1 obstáculo/suelo** | **94.9 %** | **93.4 %** |
| **IoU obstáculo/suelo** | **90.2 %** | **87.7 %** |
| Precisión de navegación (OBB) | 87.0 % | **95.9 %** |
| *Physical Curb Set Recall* (h ≥ 10 cm) | **54.1 %** | 43.3 % |
| Latencia (mediana, CPU) | **11.2 Hz** | **10.1 Hz** |

El rechazo híbrido de paredes reduce un **35 %** el *obstacle leak* (obstáculos
omitidos como suelo) sobre SemanticKITTI. En el VLS-128 (128 canales), el P95 de
latencia (118.6 ms) agota el margen de tiempo real, mientras que la mediana se
mantiene por encima de 10 Hz. La aceleración nativa en C++ es ×4.7 más rápida que
el *fallback* en Python puro.

### Contribución incremental por etapa (SemanticKITTI val)

| Configuración | F1 obs | IoU obs | CurbR |
|---|---|---|---|
| A) Patchwork++ aislado | 94.3 % | 89.2 % | 2.6 % |
| B) + Wall Rejection | **94.9 %** | **90.2 %** | 7.5 % |
| C) + Detección de bordillos | 93.5 % | 87.9 % | **30.7 %** |
| D) + Agrupamiento voxelizado | 93.5 % | 87.9 % | 30.7 % |
| E) + Extracción de OBB | 93.5 % | 87.9 % | 30.7 % |

La Etapa 2 intercambia ~1.4 pp de F1 obstáculo/suelo por la capacidad de
detectar bordillos (CurbR ×4).

### Detección de bordillos por altura (SemanticKITTI val)

| Altura del bordillo | *Physical Curb Set Recall* (*top25*) |
|---|---|
| h ≥ 10 cm (urbano típico) | **54.1 %** |
| h ≥ 15 cm (alto) | **74.8 %** |

La inyección sintética de un escalón confirma que el techo es **físico, no
algorítmico**: el recall satura en torno al 95 % cuando la altura llega a ~29 cm,
es decir, está limitado por el muestreo *single-frame* del sensor.

### Agrupamiento y OBB (SemanticKITTI val)

Cascada de *recall* a nivel de instancia E1 → E2 → E3:
**98.9 % → 95.5 % → 79.7 %**. El cuello de botella está en la extracción de OBB
de la Etapa 4 (−15.8 pp), no en el agrupamiento de la Etapa 3 (−3.4 pp).

### Validación con cajas 3D reales (KITTI-360)

*Drive* `2013_05_28_drive_0000_sync` (1152 *frames*, 32 970 instancias con caja
3D anotada a mano):

| Subconjunto | GT | Recall @ IoU 0.25 | Recall *center* |
|---|---|---|---|
| Dinámicos (vehículos, peatones…) | 11 717 | 29.3 % | **54.0 %** |
| Estáticos (edificios, postes…) | 21 253 | 1.4 % | 22.7 % |

Frente a cajas que envuelven el volumen completo del objeto, el *recall center*
(centroide de la caja real dentro de una OBB predicha) es la métrica funcional
adecuada: el LiDAR *single-frame* solo observa la cara visible, por lo que el IoU
3D queda estructuralmente penalizado en infraestructura estática. El *recall
center* global es del **33.8 %**.

### Comparación con aprendizaje profundo (obstáculo/suelo)

En su dominio de entrenamiento (SemanticKITTI), los modelos profundos superan al
*pipeline* por menos de 3 pp de F1 (Cylinder3D +2.96 pp, SalsaNext +1.80 pp). La
diferencia decisiva aparece al **cambiar de dominio a GOOSE sin reentrenamiento**:

| Sistema | Caída de F1 (SemanticKITTI → GOOSE) |
|---|---|
| **Pipeline geométrico** | **−3.3 pp** |
| Cylinder3D | −35.9 pp |
| SalsaNext | −36.4 pp |

El *pipeline* es aproximadamente **un orden de magnitud más robusto** al cambio de
dominio: en el escenario *off-road* más extremo (*feldwege*) alcanza el 90.20 % de
F1 frente al 60.55 % de Cylinder3D (+29.65 pp), y supera al mejor modelo profundo
por +11.66 pp en el agregado global. Además, ningún modelo profundo de los
comparados detecta bordillos.

## Instalación

Requiere **Python ≥ 3.10**.

```bash
# 1. Clonar e instalar dependencias
git clone https://github.com/laura8m/TFG-lidar-detector.git
cd TFG-lidar-detector
pip install -r requirements.txt

# Patchwork++ (se compila desde fuente, no está en pip)
git clone https://github.com/url-kaist/patchwork-plusplus
cd patchwork-plusplus && pip install .
cd ..

# 2. (Opcional) Compilar la aceleración C++ (~4.7x más rápido)
pip install pybind11
cd cpp && cmake -B build -Dpybind11_DIR=$(python3 -m pybind11 --cmakedir)
cmake --build build -j4
cd ..

# 3. Configurar el entorno (cada vez que se abre una terminal nueva)
source setup_env.sh
```

## Configuración de los datos

Los datasets no se incluyen en el repositorio. Descárgalos de su fuente oficial
y apunta el código a su ubicación mediante variables de entorno o el fichero
`config/data_paths.yaml`.

```bash
# Opción A: variables de entorno
export KITTI_DATA_ROOT=/ruta/a/datos/kitti      # carpeta con data_odometry_velodyne/
export GOOSE_DATA_ROOT=/ruta/a/datos/goose      # carpeta con velodyne/val/ (opcional)
export KITTI360_DATASET=/ruta/a/KITTI-360       # solo para los tests de KITTI-360

# Opción B: fichero de configuración
cp config/data_paths.yaml.example config/data_paths.yaml   # y editar las rutas
```

### Datasets

- **SemanticKITTI** — <http://semantic-kitti.org/dataset.html> (velodyne + labels).
- **3D-Curb** — <https://github.com/guoyangzhao/CurbNet> (mapear con `scripts/map_3dcurb_labels.py`).
- **GOOSE** — <https://goose-dataset.de/> (opcional, sensor de 128 canales).
- **KITTI-360** — <https://www.cvlibs.net/datasets/kitti-360/> (opcional, cajas 3D reales).

### Estructura de datos esperada

```
{KITTI_DATA_ROOT}/
├── data_odometry_velodyne/dataset/sequences/{00-10}/velodyne/*.bin
├── data_odometry_labels/dataset/sequences/{00-10}/labels/*.label
└── data_curb_mapped_labels/dataset/sequences/{00-10}/labels/*.label   # generado con scripts/map_3dcurb_labels.py

{GOOSE_DATA_ROOT}/
├── velodyne/val/<escenario>/*_vls128.bin
└── labels/val/<escenario>/*_goose.label
```

## Uso

Todos los comandos se ejecutan desde la carpeta `detector/`, tras `source setup_env.sh`.

### Visualización en RViz (requiere ROS 2)

```bash
# KITTI con detección de bordillos
python3 run_viz.py --config config/kitti.yaml --seq 08 --scan 20 --curb

# GOOSE
python3 run_viz.py --config config/goose.yaml --scenario 2023-05-17_neubiberg_sunny --scan 5 --curb

### Uso programático

```python
import numpy as np
from pipeline_params import get_kitti_config
from lidar_pipeline_suite import LidarPipelineSuite

cfg = get_kitti_config(curb=True)
pipe = LidarPipelineSuite(cfg)

points = np.fromfile("scan.bin", dtype=np.float32).reshape(-1, 4)[:, :3]

# Etapas 1-3: máscaras + clustering
result = pipe.stage3_complete(points)
obs_mask = result['obs_mask']            # (N,) bool
curb_mask = result['curb_mask']          # (N,) bool
cluster_labels = result['cluster_labels']  # (N,) int

# Etapa 4: cajas orientadas
result, pred_obbs = pipe.stage4_complete(points)
```

## Tests

Requieren `KITTI_DATA_ROOT` y/o `GOOSE_DATA_ROOT` configurados. Cada test se
ejecuta de forma independiente. Ejemplos representativos:

```bash
# Segmentación obstáculo/suelo: ablación incremental por etapa
python3 tests/evaluation/test_kitti_ablation_stages_f1.py --seq 08 --stride 5

# Recall a nivel de instancia E1/E2/E3
python3 tests/evaluation/test_kitti_instance_recall_e1e2e3.py --seq 08 --stride 5

# Recall @ IoU 3D
python3 tests/evaluation/test_kitti_recall_iou3d.py --seq 08 --stride 5

# Bordillos: Physical Curb Set Recall
python3 tests/evaluation/test_kitti_curb_physical_set.py --stride 5

# Validación con cajas 3D reales de KITTI-360
python3 tests/evaluation/test_kitti360_recall_iou3d.py --stride 10

# Portabilidad cross-sensor sobre GOOSE
python3 tests/evaluation/test_goose_ablation_stages_f1.py
python3 tests/evaluation/test_goose_curb_physical_set.py

# Comparación con aprendizaje profundo (predicciones DL ya generadas)
python3 tests/comparison_dl/test_dl_vs_pipeline_f1_goose.py \
    --pred_root /ruta/a/predicciones --manifest /ruta/manifest.json --model_name SalsaNext
```

- `tests/evaluation/` — evaluación de cada etapa sobre los conjuntos de validación.
- `tests/grid_search/` — búsquedas en rejilla de hiperparámetros (sobre *train*).
- `tests/comparison_dl/` — comparación frente a modelos de aprendizaje profundo.

## Estructura del proyecto

```
detector/
├── lidar_pipeline_suite.py      # Pipeline principal (Etapas 1-4)
├── pipeline_params.py           # Carga de YAML → PipelineConfig
├── data_paths.py                # Rutas de datos y mapeos de etiquetas
├── obb_metrics.py               # Métricas de IoU 3D y matching de OBB
├── run_viz.py                   # Visualizador unificado en RViz
├── setup_env.sh                 # Configuración del entorno
├── requirements.txt
├── viz.rviz                     # Configuración de RViz
│
├── config/                      # Perfiles de configuración (YAML)
│   ├── default.yaml             #   Parámetros compartidos (PW++, WR, clustering)
│   ├── kitti.yaml               #   Perfil Velodyne HDL-64E
│   ├── goose.yaml               #   Perfil Velodyne VLS-128
│   ├── goose_binary.yaml        #   Mapeo binario para la comparación con DL
│   └── data_paths.yaml.example  #   Plantilla de rutas de datos
│
├── cpp/                         # Módulos C++ acelerados (pybind11)
│   ├── curb_detection.cpp       #   Detector de bordillos (nanoflann + PCA, OpenMP)
│   ├── voxel_cluster.cpp        #   Agrupamiento por componentes conexos voxelizados
│   ├── obb_extraction.cpp       #   Extracción de OBB por PCA
│   ├── nanoflann.hpp            #   KDTree (header-only)
│   └── CMakeLists.txt
│
├── scripts/                     # Utilidades de preparación y medida
│   ├── map_3dcurb_labels.py             #   Mapeo de etiquetas 3D-Curb → SemanticKITTI
│   ├── prepare_goose_semantickitti_format.py  #   Conversión de GOOSE a formato SemanticKITTI
│   └── measure_ring_id_linear_accuracy.py     #   Precisión de la discretización de anillo
│
├── tests/
│   ├── evaluation/              # Evaluación por etapa sobre val (KITTI, GOOSE, KITTI-360)
│   ├── grid_search/             # Búsquedas en rejilla de hiperparámetros (train)
│   └── comparison_dl/           # Comparación frente a aprendizaje profundo
│
└── docs/
    └── flujo_metodologia.png    # Diagrama del flujo de datos del pipeline
```

## Referencias

- **Patchwork++** — Lee et al., *Patchwork++: Fast and Robust Ground Segmentation*, IROS 2022.
- **3D-Curb / CurbNet** — Zhao et al., *3D-Curb dataset and curb detection benchmark*.
- **Cylinder3D** — Zhu et al., *Cylindrical and Asymmetrical 3D Convolution Networks*, CVPR 2021.
- **SalsaNext** — Cortinhal et al., *SalsaNext: Fast Semantic Segmentation of LiDAR Point Clouds*, 2020.
- **SemanticKITTI** — Behley et al., *SemanticKITTI: A Dataset for Semantic Scene Understanding*, ICCV 2019.
- **GOOSE** — Mortimer et al., *The GOOSE Dataset for Perception in Unstructured Environments*, 2024.
- **KITTI-360** — Liao et al., *KITTI-360: A Novel Dataset and Benchmarks*, TPAMI 2022.

## Licencia

Este proyecto se distribuye bajo licencia **MIT** (ver [`LICENSE`](LICENSE)).
Desarrollado como Trabajo Fin de Grado con fines académicos y de investigación.
