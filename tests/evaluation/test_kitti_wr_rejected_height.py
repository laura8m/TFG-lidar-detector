#!/usr/bin/env python3
"""
Análisis de altura de los puntos reclasificados por el rechazo de paredes — KITTI.

Estudia los puntos que el rechazo de paredes reclasifica de suelo a no-suelo
(obstáculo). Compara Patchwork++ a secas frente a Patchwork++ con rechazo de
paredes y mide la altura sobre el suelo (z menos la mediana del suelo) de los
puntos rescatados. Si hay etiquetas de SemanticKITTI, separa los verdaderos
positivos (rescate sobre obstáculo real) de los falsos positivos (rescate sobre
suelo real) y muestra su distribución por altura.

Permite comprobar empíricamente que los puntos rescatados se encuentran a
alturas compatibles con estructuras verticales y no con ruido de suelo.

Uso:
    python3 -u tests/evaluation/test_kitti_wr_rejected_height.py --seq 08 --stride 1
    python3 -u tests/evaluation/test_kitti_wr_rejected_height.py --stride 20
"""

import sys
import os
import numpy as np
from pathlib import Path
import argparse
import time

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "cpp" / "build"))
os.environ.setdefault("OMP_NUM_THREADS", "4")

from lidar_pipeline_suite import LidarPipelineSuite, PipelineConfig
from data_paths import get_scan_file, get_label_file, OBSTACLE_LABELS, IGNORE_LABELS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seq', default='08')
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--max_frames', type=int, default=None)
    args = parser.parse_args()

    seq = args.seq
    stride = args.stride

    config_v = PipelineConfig(enable_hybrid_wall_rejection=False, verbose=False)
    config_w = PipelineConfig(verbose=False)
    pipe_v = LidarPipelineSuite(config_v)
    pipe_w = LidarPipelineSuite(config_w)

    # Contar frames disponibles
    scan_ids = list(range(0, 99999, stride))
    first_scan = get_scan_file(seq, scan_ids[0])
    if not first_scan.exists():
        print(f"No se encontró la secuencia {seq}")
        return

    valid_ids = []
    for sid in scan_ids:
        if get_scan_file(seq, sid).exists():
            valid_ids.append(sid)
    scan_ids = valid_ids
    if args.max_frames:
        scan_ids = scan_ids[:args.max_frames]

    print("=" * 80)
    print(f"ANALISIS DE ALTURA — Puntos reclasificados por Wall Rejection")
    print(f"Secuencia: {seq} | Frames: {len(scan_ids)} (stride={stride})")
    print("=" * 80, flush=True)

    all_h = []         # altura sobre suelo (z - mediana_ground)
    all_z = []         # Z absoluta
    all_gt_tp = []     # altura de TPs (obstáculo real rescatado)
    all_gt_fp = []     # altura de FPs (ground real rescatado como obstáculo)
    t0 = time.time()

    for i, scan_id in enumerate(scan_ids):
        scan_file = get_scan_file(seq, scan_id)
        label_file = get_label_file(seq, scan_id)

        pts = np.fromfile(scan_file, dtype=np.float32).reshape(-1, 4)[:, :3]

        r_v = pipe_v.stage2_complete(pts)
        r_w = pipe_w.stage2_complete(pts)

        # Puntos rescatados: marcados como no-suelo con rechazo de paredes pero como suelo sin el
        rescued = r_w['obs_mask'] & ~r_v['obs_mask']

        if not np.any(rescued):
            continue

        z_rescued = pts[rescued, 2]
        all_z.append(z_rescued)

        # Altura sobre suelo: usar mediana de ground (vanilla) como referencia
        ground_z = np.median(pts[r_v['ground_mask'], 2]) if np.any(r_v['ground_mask']) else -1.73
        h_rescued = z_rescued - ground_z
        all_h.append(h_rescued)

        # Si hay labels, separar TP de FP
        if label_file.exists():
            labels = np.fromfile(label_file, dtype=np.uint32) & 0xFFFF
            gt_obs = np.isin(labels, OBSTACLE_LABELS)
            valid = ~np.isin(labels, IGNORE_LABELS)

            rescued_valid = rescued & valid
            tp_mask = rescued_valid & gt_obs
            fp_mask = rescued_valid & ~gt_obs

            if np.any(tp_mask):
                all_gt_tp.append(pts[tp_mask, 2] - ground_z)
            if np.any(fp_mask):
                all_gt_fp.append(pts[fp_mask, 2] - ground_z)

        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(scan_ids)} frames...", flush=True)

    elapsed = time.time() - t0
    if not all_z:
        print("\n  No se rescataron puntos en ningun frame.")
        return

    z = np.concatenate(all_z)
    h = np.concatenate(all_h)

    print(f"\n  Procesado en {elapsed:.1f}s")

    print("\n" + "=" * 80)
    print("PUNTOS RECLASIFICADOS POR WALL REJECTION")
    print("=" * 80)
    print(f"  Total: {len(h):,}")
    print(f"  Z absoluta — media: {np.mean(z):.2f}m, mediana: {np.median(z):.2f}m")
    print(f"  Altura sobre suelo — media: {np.mean(h):.3f}m, mediana: {np.median(h):.3f}m")
    print(f"  P5: {np.percentile(h, 5):.3f}m, P25: {np.percentile(h, 25):.3f}m, "
          f"P75: {np.percentile(h, 75):.3f}m, P95: {np.percentile(h, 95):.3f}m")
    print(f"  Z min: {np.min(z):.2f}m, Z max: {np.max(z):.2f}m")

    print(f"\n  Distribucion por altura sobre suelo:")
    bins = [(-0.10, 0.05), (0.05, 0.10), (0.10, 0.15), (0.15, 0.20),
            (0.20, 0.30), (0.30, 0.50), (0.50, 1.00), (1.00, 3.00)]
    cum_below = 0
    for lo, hi in bins:
        n = np.sum((h >= lo) & (h < hi))
        cum_below += n
        print(f"    h [{lo:>5.2f}, {hi:>5.2f})m: {n:>8,} ({n/len(h)*100:>5.1f}%) "
              f"[acumulado {cum_below/len(h)*100:>5.1f}%]")

    if all_gt_tp and all_gt_fp:
        h_tp = np.concatenate(all_gt_tp)
        h_fp = np.concatenate(all_gt_fp)
        total_eval = len(h_tp) + len(h_fp)
        print(f"\n" + "=" * 80)
        print("ANALISIS TP vs FP (puntos reclasificados)")
        print("=" * 80)
        print(f"  TPs (obstaculo real reclasificado):  {len(h_tp):>8,} ({len(h_tp)/total_eval*100:.1f}%)")
        print(f"    Altura media: {np.mean(h_tp):.3f}m, mediana: {np.median(h_tp):.3f}m")
        print(f"  FPs (ground real como obstaculo):    {len(h_fp):>8,} ({len(h_fp)/total_eval*100:.1f}%)")
        print(f"    Altura media: {np.mean(h_fp):.3f}m, mediana: {np.median(h_fp):.3f}m")

        print(f"\n  Distribucion por altura — TP vs FP:")
        print(f"  {'Rango':<22} {'TP':>10} {'%TP':>7} {'FP':>10} {'%FP':>7}")
        print(f"  {'-'*58}")
        for lo, hi in bins:
            n_tp = np.sum((h_tp >= lo) & (h_tp < hi))
            n_fp = np.sum((h_fp >= lo) & (h_fp < hi))
            pct_tp = n_tp / len(h_tp) * 100 if len(h_tp) > 0 else 0
            pct_fp = n_fp / len(h_fp) * 100 if len(h_fp) > 0 else 0
            print(f"  [{lo:>5.2f}, {hi:>5.2f})m {n_tp:>10,} {pct_tp:>6.1f}% {n_fp:>10,} {pct_fp:>6.1f}%")


if __name__ == '__main__':
    main()
