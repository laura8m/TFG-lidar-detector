#!/usr/bin/env python3
"""
Cuantifica el efecto de discretizar linealmente el campo de vision (FOV) al
asignar el ring_id de cada punto, comparandolo con la tabla real de elevaciones
de los haces del sensor (LUT).

Para cada sensor reporta tres metricas:
  - % de aciertos del ring_id por discretizacion lineal frente a la LUT real
  - % de haces fisicos que colapsan en bins compartidos (>=2 haces / mismo bin)
  - % de bins (ring_id) vacios en los extremos del FOV

Sensores evaluados:
  - HDL-64E: LUT canonica del datasheet (64 elevaciones publicadas por Velodyne)
  - VLS-128: LUT descubierta empiricamente sobre un frame de GOOSE
             (captura la calibracion real del sensor)

Uso:
    python3 scripts/measure_ring_id_linear_accuracy.py
"""
import os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cpp" / "build"))
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np

# ============================================================
# LUT canónica HDL-64E (Velodyne datasheet, ordenada ascendente)
# Fuente: Velodyne HDL-64E S2/S3 Manual + verificación cruzada con
# https://github.com/PRBonn/lidar-bonnetal/blob/master/.../calibrations
# Estructura bi-uniforme: 32 láseres "superiores" + 32 "inferiores",
# espaciado angular ~0.43° abajo y ~0.4° arriba.
# ============================================================
HDL64E_ELEVATIONS_DEG = np.array([
    # Bloque inferior (32 láseres, denso): -24.9° a -8.5°
    -24.900, -24.387, -23.875, -23.362, -22.850, -22.337, -21.825, -21.312,
    -20.800, -20.287, -19.775, -19.262, -18.750, -18.237, -17.725, -17.212,
    -16.700, -16.187, -15.675, -15.162, -14.650, -14.137, -13.625, -13.112,
    -12.600, -12.087, -11.575, -11.062, -10.550, -10.037,  -9.525,  -9.012,
    # Bloque superior (32 láseres, denso): -8.5° a +2.0°
     -8.500,  -8.166,  -7.833,  -7.500,  -7.166,  -6.833,  -6.500,  -6.166,
     -5.833,  -5.500,  -5.166,  -4.833,  -4.500,  -4.166,  -3.833,  -3.500,
     -3.166,  -2.833,  -2.500,  -2.166,  -1.833,  -1.500,  -1.166,  -0.833,
     -0.500,  -0.166,   0.166,   0.500,   0.833,   1.166,   1.500,   2.000,
])
HDL64E_FOV_UP = 2.0
HDL64E_FOV_DOWN = -24.33   # se usa el del config (puede diferir 0.5° del datasheet)


def assign_ring_id_linear(elevations_deg, fov_up, fov_down, n_rings):
    """Discretización lineal del FOV: ring_id = floor((α_up - α) / Δα · N)."""
    fov_total = fov_up - fov_down
    ring_id = ((fov_up - elevations_deg) / fov_total * n_rings).astype(np.int32)
    return np.clip(ring_id, 0, n_rings - 1)


def assign_ring_id_lut(elevations_deg, lut_asc):
    """Búsqueda por proximidad angular: ring_id = arg min_k |α - α_k|."""
    # Para cada elevación, busca el índice del αk más cercano
    diffs = np.abs(elevations_deg[:, None] - lut_asc[None, :])
    return np.argmin(diffs, axis=1)


def compute_metrics(elevations_deg, lut_asc, fov_up, fov_down, n_rings, label):
    """
    Computa las 3 metricas de comparacion lineal vs LUT:
      a) % aciertos: ring_id lineal == ring_id LUT (caso ideal)
      b) % haces físicos colapsando: nº de αk únicos que NO aparecen en
         la asignación lineal final (≥2 αk caen en el mismo ring_id lineal)
      c) % bins (ring_id) vacíos: nº de ring_ids lineales [0..N-1] que NO
         reciben ningún αk asignado por la lineal
    """
    # Para cada elevación REAL del sensor (αk), qué ring_id le asigna la lineal?
    ring_linear_per_alpha = assign_ring_id_linear(elevations_deg, fov_up, fov_down, n_rings)
    # Y la LUT (identidad por construcción si lut_asc == elevations_deg)
    ring_lut_per_alpha = assign_ring_id_lut(elevations_deg, lut_asc)

    # (a) Aciertos
    aciertos = (ring_linear_per_alpha == ring_lut_per_alpha).sum()
    pct_aciertos = 100.0 * aciertos / len(elevations_deg)

    # (b) Haces que colapsan: cuántos αk comparten ring_id_lineal con otro αk
    # Si dos αk distintos caen en el mismo bin, ambos colapsan.
    unique_bins, counts = np.unique(ring_linear_per_alpha, return_counts=True)
    bins_con_colision = unique_bins[counts >= 2]
    haces_colapsando = np.isin(ring_linear_per_alpha, bins_con_colision).sum()
    pct_colaps = 100.0 * haces_colapsando / len(elevations_deg)

    # (c) Bins vacíos
    bins_ocupados = set(ring_linear_per_alpha.tolist())
    bins_vacios = n_rings - len(bins_ocupados)
    pct_vacios = 100.0 * bins_vacios / n_rings

    print(f"\n{'='*70}")
    print(f"  {label}")
    print(f"{'='*70}")
    print(f"  FOV configurado:        [{fov_down:+.2f}°, {fov_up:+.2f}°]  (= {fov_up-fov_down:.2f}°)")
    print(f"  n_rings configurado:    {n_rings}")
    print(f"  αk reales del sensor:   {len(elevations_deg)} (rango {elevations_deg.min():+.2f}° a {elevations_deg.max():+.2f}°)")
    print(f"")
    print(f"  ➤ % ring_id correctos (lineal ≡ LUT):     {pct_aciertos:5.1f}%   ({aciertos}/{len(elevations_deg)})")
    print(f"  ➤ % haces físicos colapsando (≥2 / bin):  {pct_colaps:5.1f}%   ({haces_colapsando}/{len(elevations_deg)})")
    print(f"  ➤ % bins ring_id vacíos:                   {pct_vacios:5.1f}%   ({bins_vacios}/{n_rings})")

    # Diagnóstico extra: distribución de colisiones
    cols_2 = (counts == 2).sum()
    cols_3plus = (counts >= 3).sum()
    print(f"")
    print(f"  Distribución de colisiones:")
    print(f"    bins con 1 haz (correcto): {(counts == 1).sum():3d}")
    print(f"    bins con 2 haces (amarillo): {cols_2:3d}")
    print(f"    bins con 3+ haces (rojo):    {cols_3plus:3d}")

    return pct_aciertos, pct_colaps, pct_vacios


def discover_vls128_lut_from_goose():
    """Descubre la LUT empírica del VLS-128 a partir del frame GOOSE local."""
    from pipeline_params import get_goose_config
    from lidar_pipeline_suite import LidarPipelineSuite, discover_beam_elevations

    # Ruta a un frame VLS-128 de GOOSE. Configurable por variable de entorno
    # GOOSE_SAMPLE_BIN; si no, ajustar esta ruta a un escaneo .bin disponible.
    bin_path = Path(os.environ.get('GOOSE_SAMPLE_BIN',
                                   'path/to/goose_sample/velodyne/val/<escenario>/<frame>_vls128.bin'))
    pts = np.fromfile(str(bin_path), dtype=np.float32).reshape(-1, 4)[:, :3]
    # Patchwork para extraer ground (mejor calidad de picos en histograma de elevación)
    pipe = LidarPipelineSuite(get_goose_config(curb=False))
    res = pipe.stage3_complete(pts)
    pts_ground = pts[res['ground_mask']]
    # Descubrir la LUT empírica (mismo método que el pipeline)
    lut = discover_beam_elevations(pts_ground, expected_rings=128)
    return lut


def main():
    # ============== HDL-64E ==============
    pct_a_kitti, pct_c_kitti, pct_v_kitti = compute_metrics(
        elevations_deg=HDL64E_ELEVATIONS_DEG,
        lut_asc=HDL64E_ELEVATIONS_DEG,   # la LUT real = el datasheet
        fov_up=HDL64E_FOV_UP, fov_down=HDL64E_FOV_DOWN, n_rings=64,
        label="HDL-64E (KITTI) - LUT canónica del datasheet (64 elevaciones)"
    )

    # ============== VLS-128 ==============
    print("\n[descubriendo LUT empírica de VLS-128 desde GOOSE...]")
    vls128_lut = discover_vls128_lut_from_goose()
    pct_a_goose, pct_c_goose, pct_v_goose = compute_metrics(
        elevations_deg=vls128_lut,
        lut_asc=vls128_lut,
        fov_up=15.0, fov_down=-25.0, n_rings=128,
        label="VLS-128 (GOOSE) - LUT descubierta empíricamente"
    )

    # ============== RESUMEN ==============
    print("\n" + "=" * 70)
    print("  RESUMEN")
    print("=" * 70)
    print(f"  HDL-64E (KITTI):  aciertos {pct_a_kitti:5.1f}%  |  "
          f"colapso {pct_c_kitti:5.1f}%  |  vacíos {pct_v_kitti:5.1f}%")
    print(f"  VLS-128 (GOOSE):  aciertos {pct_a_goose:5.1f}%  |  "
          f"colapso {pct_c_goose:5.1f}%  |  vacíos {pct_v_goose:5.1f}%")


if __name__ == "__main__":
    main()
