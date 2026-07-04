#!/usr/bin/env python3
"""
Grid search de los dos hiperparámetros que afectan a la latencia del pipeline.

Propósito:
  Estudiar el compromiso entre calidad de detección y latencia al variar:
    - curb_normal_k:      vecinos para el PCA de normales en la etapa de bordillos.
    - cluster_voxel_size: tamaño del vóxel en la etapa de agrupación.
  El objetivo es elegir la combinación más rápida que no degrade la calidad.

Para cada combinación reporta:
  - F1 obstáculo/suelo punto a punto (no debe degradarse).
  - CurbF1 (no debe degradarse de forma apreciable).
  - Latencia media por etapa y total, y FPS del pipeline completo.

Protocolo SemanticKITTI:
  Por defecto usa TRAIN (00-07, 09-10), separado de val para evitar overfitting.

Uso:
    python3 tests/grid_search/test_latency_tuning_grid.py --stride 30 --max_frames_per_seq 50
    python3 tests/grid_search/test_latency_tuning_grid.py --split val
"""

import argparse, sys, time
from itertools import product
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from lidar_pipeline_suite import LidarPipelineSuite
from pipeline_params import get_kitti_config
from data_paths import (get_scan_file, get_label_file, get_velodyne_dir,
                        OBSTACLE_LABELS, IGNORE_LABELS, CURB_LABEL)


SEMANTICKITTI_TRAIN = ['00', '01', '02', '03', '04', '05', '06', '07', '09', '10']
SEMANTICKITTI_VAL = ['08']


def evaluate_config(scan_list, curb_normal_k, cluster_voxel_size, n_warmup=3):
    """Evalúa una combinación midiendo F1, CurbF1, latencia."""
    cfg = get_kitti_config(curb=True); cfg.verbose = False
    cfg.curb_normal_k = curb_normal_k
    cfg.cluster_voxel_size = cluster_voxel_size
    cfg.cluster_eps = float(np.sqrt(3) * cluster_voxel_size)
    pipe = LidarPipelineSuite(cfg)

    tp, fp, fn = 0, 0, 0
    curb_tp, curb_total = 0, 0
    t_s2_list, t_s3_list, t_total_list = [], [], []

    for i, (seq, sid) in enumerate(scan_list):
        bf = get_scan_file(seq, sid)
        lf = get_label_file(seq, sid, use_curb=True)
        if not bf.exists() or not lf.exists():
            continue
        pts = np.fromfile(str(bf), dtype=np.float32).reshape(-1, 4)[:, :3]
        lbl = np.fromfile(str(lf), dtype=np.uint32) & 0xFFFF
        n = min(len(pts), len(lbl))
        pts, lbl = pts[:n], lbl[:n]

        # Medir por stage
        t0 = time.perf_counter()
        r1 = pipe.stage1_complete(pts)
        t1 = time.perf_counter()
        N = len(pts)
        obs_mask = np.zeros(N, dtype=bool)
        obs_mask[r1['nonground_indices']] = True
        ground_mask = ~obs_mask
        curb_mask = pipe.detect_curbs(pts, ground_mask)
        obs_mask |= curb_mask
        ground_mask = ~obs_mask
        t2 = time.perf_counter()
        r2 = {**r1, 'obs_mask': obs_mask, 'ground_mask': ground_mask, 'curb_mask': curb_mask}
        r3 = pipe.stage3_cluster_filtering(pts, r2)
        t3 = time.perf_counter()
        obbs = pipe.stage4_extract_obbs(pts, stage3_result=r3)
        t4 = time.perf_counter()

        if i < n_warmup:
            continue

        t_s2_list.append((t2 - t1) * 1000)
        t_s3_list.append((t3 - t2) * 1000)
        t_total_list.append((t4 - t0) * 1000)

        # Métricas: F1 obs y CurbR usando obs_mask (post-curb)
        gt_obs = np.isin(lbl, OBSTACLE_LABELS)
        valid = ~np.isin(lbl, IGNORE_LABELS)
        g = gt_obs & valid
        p = obs_mask & valid
        tp += int(np.sum(g & p))
        fp += int(np.sum(~g & p))
        fn += int(np.sum(g & ~p))

        curb_zone = (lbl == CURB_LABEL)
        nc = int(curb_zone.sum())
        curb_total += nc
        if nc > 0:
            curb_tp += int(np.sum(curb_zone & obs_mask))

    prec = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    curb_r = curb_tp / curb_total * 100 if curb_total > 0 else 0

    return {
        'curb_normal_k': curb_normal_k,
        'cluster_voxel_size': cluster_voxel_size,
        'f1_obs': f1, 'p_obs': prec, 'r_obs': rec,
        'curb_recall_pipeline': curb_r,
        't_s2_mean': float(np.mean(t_s2_list)) if t_s2_list else 0,
        't_s3_mean': float(np.mean(t_s3_list)) if t_s3_list else 0,
        't_total_mean': float(np.mean(t_total_list)) if t_total_list else 0,
        't_total_p95': float(np.percentile(t_total_list, 95)) if t_total_list else 0,
        'fps': 1000.0 / float(np.mean(t_total_list)) if t_total_list else 0,
        'n_frames': len(t_total_list),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='train', choices=['train', 'val'])
    ap.add_argument('--stride', type=int, default=30,
                    help='Subsampling de frames en cada secuencia')
    ap.add_argument('--max_frames_per_seq', type=int, default=50,
                    help='Limitar frames por secuencia')
    args = ap.parse_args()

    seqs = SEMANTICKITTI_TRAIN if args.split == 'train' else SEMANTICKITTI_VAL
    print('=' * 100)
    print(f'GRID SEARCH LATENCIA — split={args.split.upper()}, '
          f'stride={args.stride}, max_per_seq={args.max_frames_per_seq}')
    print('=' * 100)
    print(f'  Secuencias: {seqs}')
    if args.split == 'val':
        print('  ⚠️ MODO VAL — solo exploración. Final report debe ser TRAIN-tune + VAL-report.')

    # Recolectar scan_ids
    scan_list = []
    for seq in seqs:
        vel_dir = get_velodyne_dir(seq)
        if not vel_dir.exists():
            continue
        ids = sorted(int(f.stem) for f in vel_dir.glob('*.bin'))[::args.stride]
        if args.max_frames_per_seq:
            ids = ids[:args.max_frames_per_seq]
        scan_list.extend((seq, sid) for sid in ids)
    print(f'  Total scans: {len(scan_list)}')

    # Grid
    grid_k = [6, 7, 8, 10, 12]
    grid_voxel = [0.40, 0.45, 0.50, 0.55, 0.60]
    n_combos = len(grid_k) * len(grid_voxel)
    print(f'  Combinaciones: {n_combos} (k × voxel_size)')

    print(f"\n  {'k':>3} {'voxel':>6} | {'F1 obs':>7} {'CurbR':>7} | "
           f"{'S2 ms':>7} {'S3 ms':>7} {'Total ms':>9} {'FPS':>5} | {'p95':>6}")
    print('  ' + '-' * 95)

    results = []
    t0 = time.time()
    for i, (k, vs) in enumerate(product(grid_k, grid_voxel)):
        t_combo = time.time()
        r = evaluate_config(scan_list, k, vs)
        elapsed_c = time.time() - t_combo
        results.append(r)
        print(f"  {r['curb_normal_k']:>3} {r['cluster_voxel_size']:>5.2f}m | "
              f"{r['f1_obs']:>6.2f}% {r['curb_recall_pipeline']:>6.2f}% | "
              f"{r['t_s2_mean']:>6.1f} {r['t_s3_mean']:>6.1f} {r['t_total_mean']:>8.1f} "
              f"{r['fps']:>4.1f}Hz | {r['t_total_p95']:>5.1f}  [{elapsed_c:.0f}s]")

    print(f'\n  Tiempo total grid: {(time.time()-t0)/60:.1f} min')

    # Análisis Pareto: filtrar configs que mantienen F1 obs ≥ baseline−0.5 pp
    print('\n' + '=' * 100)
    print('  ANÁLISIS PARETO')
    print('=' * 100)
    baseline = next((r for r in results
                      if r['curb_normal_k'] == 10 and r['cluster_voxel_size'] == 0.45), None)
    if baseline:
        print(f"  BASELINE (k=10, voxel=0.45): F1={baseline['f1_obs']:.2f}%  "
              f"CurbR={baseline['curb_recall_pipeline']:.2f}%  "
              f"Latencia={baseline['t_total_mean']:.1f}ms ({baseline['fps']:.1f}Hz)")

    # Configs que mantienen F1 obs y CurbR aceptable
    f1_floor = (baseline['f1_obs'] - 0.5) if baseline else 92.0
    curb_floor = (baseline['curb_recall_pipeline'] - 2.0) if baseline else 25.0
    eligible = [r for r in results
                 if r['f1_obs'] >= f1_floor and r['curb_recall_pipeline'] >= curb_floor]
    eligible_sorted = sorted(eligible, key=lambda r: r['t_total_mean'])

    print(f'\n  Configs que mantienen F1 obs ≥ {f1_floor:.2f}% y CurbR ≥ {curb_floor:.2f}%:')
    print(f"  {'k':>3} {'voxel':>6} | {'F1 obs':>7} {'CurbR':>7} | {'Total ms':>9} {'FPS':>5}")
    print('  ' + '-' * 70)
    for r in eligible_sorted[:10]:
        marker = ' ← MEJOR LATENCIA' if r is eligible_sorted[0] else ''
        print(f"  {r['curb_normal_k']:>3} {r['cluster_voxel_size']:>5.2f}m | "
              f"{r['f1_obs']:>6.2f}% {r['curb_recall_pipeline']:>6.2f}% | "
              f"{r['t_total_mean']:>8.1f} {r['fps']:>4.1f}Hz{marker}")

    # Recomendación
    if eligible_sorted:
        best = eligible_sorted[0]
        print(f'\n  RECOMENDACIÓN: curb_normal_k={best["curb_normal_k"]}, '
               f'cluster_voxel_size={best["cluster_voxel_size"]}')
        print(f'    → F1 obs={best["f1_obs"]:.2f}% (Δ={best["f1_obs"]-baseline["f1_obs"]:+.2f}), '
               f'CurbR={best["curb_recall_pipeline"]:.2f}% '
               f'(Δ={best["curb_recall_pipeline"]-baseline["curb_recall_pipeline"]:+.2f})')
        print(f'    → Latencia={best["t_total_mean"]:.1f}ms ({best["fps"]:.1f}Hz), '
               f'mejora={(baseline["t_total_mean"]-best["t_total_mean"]):.1f}ms')


if __name__ == '__main__':
    main()
