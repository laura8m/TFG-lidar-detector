#!/usr/bin/env python3
"""
Medición empírica de la fracción de bins CZM sospechosos por frame.

Cuantifica qué porcentaje de los bins del modelo concéntrico por zonas (CZM)
contiene estructuras verticales contaminantes, para caracterizar la dispersión
de los bins afectados por paredes a lo largo de la secuencia.

Protocolo:
  Para cada frame de la secuencia:
    1. Ejecutar la segmentación de suelo para obtener los puntos de suelo
       iniciales.
    2. Agrupar esos puntos en bins CZM (4 zonas x 4 anillos x 32 sectores =
       512 bins máximos), replicando la asignación que usa el rechazo de paredes.
    3. Para cada bin con suficientes puntos, calcular Δz = P95(z) - P5(z).
    4. Marcar como "sospechoso" todo bin con Δz por encima del umbral de altura.
    5. Reportar también los bins en los que el rechazo de paredes confirma
       puntos de pared.

Salida:
  Estadísticos agregados (media, mediana, percentiles, mínimo/máximo) e
  histograma de la fracción de bins con paredes confirmadas por frame.

Uso:
    python3 -u tests/evaluation/test_kitti_czm_suspicious_bins.py --stride 20
    python3 -u tests/evaluation/test_kitti_czm_suspicious_bins.py --seq 08
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "cpp" / "build"))
os.environ.setdefault("OMP_NUM_THREADS", "4")

from lidar_pipeline_suite import LidarPipelineSuite
from pipeline_params import get_kitti_config
from data_paths import get_scan_file, get_labels_dir, get_velodyne_dir


# Parametros CZM (replicados de la asignacion de bins del rechazo de paredes)
ZONE_BOUNDARIES = [2.7, 30.0, 50.0, 80.0]
N_RINGS_PER_ZONE = 4
N_SECTORS = 32
N_BINS_MAX = 4 * N_RINGS_PER_ZONE * N_SECTORS  # 512


def assign_czm_bins(ground_pts):
    """Replica la asignacion de bins CZM del rechazo de paredes."""
    x, y, z = ground_pts[:, 0], ground_pts[:, 1], ground_pts[:, 2]
    r = np.sqrt(x ** 2 + y ** 2)
    theta = np.arctan2(y, x)
    theta = np.where(theta < 0, theta + 2 * np.pi, theta)

    zone_idx = np.digitize(r, ZONE_BOUNDARIES) - 1
    zone_idx = np.clip(zone_idx, 0, 3)

    sector_idx = (theta / (2 * np.pi) * N_SECTORS).astype(np.int32)
    sector_idx = np.clip(sector_idx, 0, N_SECTORS - 1)

    ring_idx = np.zeros(len(ground_pts), dtype=np.int32)
    for zone_id in range(4):
        mask = zone_idx == zone_id
        if not np.any(mask):
            continue
        r_zone = r[mask]
        r_min = ZONE_BOUNDARIES[zone_id]
        r_max = ZONE_BOUNDARIES[zone_id + 1] if zone_id < 3 else 80.0
        ring_idx[mask] = np.clip(
            ((r_zone - r_min) / max(r_max - r_min, 1e-6) * N_RINGS_PER_ZONE)
            .astype(np.int32), 0, N_RINGS_PER_ZONE - 1
        )

    bin_id = zone_idx * 128 + ring_idx * 32 + sector_idx
    return bin_id, z


def fraction_suspicious_bins(ground_pts, tau_z=0.15, min_pts=5):
    """
    Calcula fraccion de bins CZM sospechosos.

    Returns:
        n_valid: bins con >= min_pts puntos
        n_suspect: bins con Δz > tau_z (subset de n_valid)
        n_total: 512 (fijo segun configuracion CZM)
    """
    if len(ground_pts) == 0:
        return 0, 0, N_BINS_MAX

    bin_id, z = assign_czm_bins(ground_pts)

    # Ordenar por bin_id, luego por z dentro de cada bin
    sort_idx = np.lexsort((z, bin_id))
    sorted_bins = bin_id[sort_idx]
    sorted_z = z[sort_idx]

    unique_bins, bin_starts = np.unique(sorted_bins, return_index=True)
    bin_ends = np.append(bin_starts[1:], len(sorted_bins))
    bin_counts = bin_ends - bin_starts

    enough_mask = bin_counts >= min_pts
    p5_idx = np.clip((0.05 * (bin_counts - 1)).astype(np.int32),
                    0, bin_counts - 1)
    p95_idx = np.clip((0.95 * (bin_counts - 1)).astype(np.int32),
                    0, bin_counts - 1)
    bin_p5 = sorted_z[bin_starts + p5_idx]
    bin_p95 = sorted_z[bin_starts + p95_idx]
    bin_delta_z = bin_p95 - bin_p5

    suspect_mask = enough_mask & (bin_delta_z > tau_z)

    n_valid = int(enough_mask.sum())
    n_suspect = int(suspect_mask.sum())
    return n_valid, n_suspect, N_BINS_MAX


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=str, default="08")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--tau_z", type=float, default=0.15,
                    help="Umbral Δz para bin sospechoso (default 0.15, "
                         "= wall_height_diff_threshold)")
    ap.add_argument("--min_pts", type=int, default=5,
                    help="Puntos minimos por bin para considerarlo evaluable")
    args = ap.parse_args()

    cfg = get_kitti_config()
    # Activar el rechazo de paredes para medir bins con paredes confirmadas
    cfg.enable_hybrid_wall_rejection = True
    cfg.enable_curb_detection = False
    cfg.verbose = False
    pipe = LidarPipelineSuite(cfg)

    vel_dir = get_velodyne_dir(args.seq)
    lab_dir = get_labels_dir(args.seq, use_curb=True)
    label_files = sorted(lab_dir.glob("*.label"))[::args.stride]

    print("=" * 80)
    print("FRACCION DE BINS CZM SOSPECHOSOS — KITTI val")
    print("=" * 80)
    print(f"  seq:        {args.seq}")
    print(f"  Frames:     {len(label_files)} (stride={args.stride})")
    print(f"  tau_z:      {args.tau_z} m (wall_height_diff_threshold)")
    print(f"  min_pts:    {args.min_pts} puntos/bin")
    print(f"  N_bins max: {N_BINS_MAX} (4 zonas x 4 rings x 32 sectores)")
    print()

    # Acumuladores
    frac_suspect_of_total = []         # bins sospechosos por Δz / 512
    frac_suspect_of_valid = []         # bins sospechosos / validos
    frac_walls_of_total = []           # bins con paredes confirmadas / 512
    frac_walls_of_valid = []           # bins CON paredes / validos
    n_valid_list = []
    n_suspect_list = []
    n_walls_list = []
    n_wall_pts_list = []
    n_ground_pts_list = []

    t0 = time.time()
    for i, lf in enumerate(label_files):
        scan_id = int(lf.stem)
        sf = vel_dir / f"{scan_id:06d}.bin"
        pts = np.fromfile(str(sf), dtype=np.float32).reshape(-1, 4)[:, :3]

        # Segmentación de suelo con rechazo de paredes activo
        result = pipe.stage1_complete(pts)
        ground_idx_post_wr = result["ground_indices"]  # ground limpio (sin paredes)
        rejected_wall_idx = result.get("rejected_walls",
                                       np.array([], dtype=np.int32))
        # Reconstruir el suelo previo al rechazo de paredes:
        # ground_pre = ground_post U rejected_walls
        ground_idx_pre_wr = np.concatenate([ground_idx_post_wr, rejected_wall_idx])

        # Bins de los puntos suelo previos al rechazo de paredes
        ground_pts_pre = pts[ground_idx_pre_wr]
        n_valid, n_suspect, n_total = fraction_suspicious_bins(
            ground_pts_pre, tau_z=args.tau_z, min_pts=args.min_pts)

        # Bins que contienen algún punto de pared confirmado
        if len(rejected_wall_idx) > 0:
            wall_pts = pts[rejected_wall_idx]
            wall_bin_ids, _ = assign_czm_bins(wall_pts)
            unique_wall_bins = np.unique(wall_bin_ids)
            n_walls = int(len(unique_wall_bins))
        else:
            n_walls = 0

        if n_valid > 0:
            frac_suspect_of_total.append(n_suspect / n_total)
            frac_suspect_of_valid.append(n_suspect / n_valid)
            frac_walls_of_total.append(n_walls / n_total)
            frac_walls_of_valid.append(n_walls / n_valid)
            n_valid_list.append(n_valid)
            n_suspect_list.append(n_suspect)
            n_walls_list.append(n_walls)
            n_wall_pts_list.append(len(rejected_wall_idx))
            n_ground_pts_list.append(len(ground_idx_pre_wr))

        if (i + 1) % 200 == 0:
            print(f"  [{i+1:>4}/{len(label_files)}]  "
                  f"sospechosos: {n_suspect}/{n_valid} "
                  f"({100 * n_suspect / max(n_valid, 1):.1f}%)  "
                  f"con paredes confirmadas: {n_walls} "
                  f"({100 * n_walls / n_total:.1f}% del total)")

    elapsed = time.time() - t0

    # Estadisticas finales
    arr_total = np.array(frac_suspect_of_total) * 100
    arr_valid = np.array(frac_suspect_of_valid) * 100
    arr_walls_total = np.array(frac_walls_of_total) * 100
    arr_walls_valid = np.array(frac_walls_of_valid) * 100
    arr_n_valid = np.array(n_valid_list)
    arr_n_suspect = np.array(n_suspect_list)
    arr_n_walls = np.array(n_walls_list)
    arr_n_wall_pts = np.array(n_wall_pts_list)
    arr_n_ground_pts = np.array(n_ground_pts_list)

    print()
    print("=" * 80)
    print(f"RESULTADOS — {len(arr_total)} frames procesados en {elapsed:.1f} s "
          f"({len(arr_total) / max(elapsed, 1e-3):.1f} f/s)")
    print("=" * 80)
    print()
    print(f"  Bins validos por frame (con >= {args.min_pts} pts):")
    print(f"    media={arr_n_valid.mean():.0f}  "
          f"mediana={int(np.median(arr_n_valid))}  "
          f"min={arr_n_valid.min()}  max={arr_n_valid.max()}")
    print()
    print(f"  Bins sospechosos por Δz > {args.tau_z} m:")
    print(f"    media: {arr_n_suspect.mean():.1f} bins/frame "
          f"({arr_total.mean():.2f}% del total nominal de 512)")
    print(f"    rango: {int(arr_n_suspect.min())}-{int(arr_n_suspect.max())} bins/frame "
          f"({arr_total.min():.1f}%-{arr_total.max():.1f}%)")
    print()
    print(f"  Bins con paredes confirmadas:")
    print(f"    media: {arr_n_walls.mean():.1f} bins/frame "
          f"({arr_walls_total.mean():.2f}% del total nominal de 512)")
    print(f"    mediana: {int(np.median(arr_n_walls))} bins/frame "
          f"({np.median(arr_walls_total):.2f}%)")
    print(f"    P5: {np.percentile(arr_walls_total, 5):.2f}%  "
          f"P95: {np.percentile(arr_walls_total, 95):.2f}%")
    print(f"    rango: {int(arr_n_walls.min())}-{int(arr_n_walls.max())} bins/frame "
          f"({arr_walls_total.min():.1f}%-{arr_walls_total.max():.1f}%)")
    print()
    print(f"  Puntos pared confirmados por frame:")
    print(f"    media: {arr_n_wall_pts.mean():.0f} de {arr_n_ground_pts.mean():.0f} "
          f"({100 * arr_n_wall_pts.mean() / arr_n_ground_pts.mean():.2f}% de los puntos suelo)")
    print()

    # Histograma de bins con paredes confirmadas (sobre total nominal 512)
    print("  Histograma fraccion BINS CON PAREDES CONFIRMADAS / 512:")
    edges = [0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 100]
    hist, _ = np.histogram(arr_walls_total, bins=edges)
    for i in range(len(edges) - 1):
        bar = "#" * int(50 * hist[i] / max(hist.max(), 1))
        print(f"    [{edges[i]:>3}-{edges[i+1]:>3}%]  "
              f"{hist[i]:>5} frames  {bar}")
    print()
    print("=" * 80)


if __name__ == "__main__":
    main()
