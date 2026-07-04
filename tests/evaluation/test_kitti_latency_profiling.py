#!/usr/bin/env python3
"""
Profiling de latencia por etapa del pipeline sobre SemanticKITTI.

Encadena las cuatro etapas del pipeline sobre un conjunto de frames (sin
reejecutar etapas previas) y mide, por etapa y para el total, el tiempo medio,
mediano y percentil 95 en milisegundos, junto con los FPS equivalentes. Permite
valorar la viabilidad en tiempo real frente al objetivo de 10 Hz (100 ms/frame)
de un LiDAR Velodyne.

Uso:
    python3 tests/evaluation/test_kitti_latency_profiling.py --seq 08 --n_frames 200
"""

import argparse, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from lidar_pipeline_suite import LidarPipelineSuite
from pipeline_params import get_kitti_config
from data_paths import get_scan_file, get_labels_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', type=str, default='08')
    ap.add_argument('--n_frames', type=int, default=200)
    ap.add_argument('--warmup', type=int, default=5)
    args = ap.parse_args()

    cfg = get_kitti_config(curb=True); cfg.verbose = False
    pipe = LidarPipelineSuite(cfg)

    label_files = sorted(get_labels_dir(args.seq, use_curb=True).glob('*.label'))
    label_files = label_files[:args.n_frames + args.warmup]

    print(f'LATENCIA — KITTI val seq {args.seq} | {args.n_frames} frames')
    print('=' * 60)

    # Acumuladores: lista de ms por etapa
    t_s1, t_s2, t_s3, t_s4, t_total = [], [], [], [], []

    for i, lf in enumerate(label_files):
        bf = get_scan_file(args.seq, int(lf.stem))
        if not bf.exists():
            continue
        pts = np.fromfile(str(bf), dtype=np.float32).reshape(-1, 4)[:, :3]

        # Encadenar stages sin repetir ejecución
        t0 = time.perf_counter()
        r1 = pipe.stage1_complete(pts)
        t1 = time.perf_counter()

        # Stage 2 usa resultado de Stage 1 (no re-ejecuta Stage 1)
        N = len(pts)
        obs_mask = np.zeros(N, dtype=bool)
        obs_mask[r1['nonground_indices']] = True
        ground_mask = ~obs_mask
        curb_mask = np.zeros(N, dtype=bool)
        if pipe.config.enable_curb_detection:
            curb_mask = pipe.detect_curbs(pts, ground_mask)
            obs_mask |= curb_mask
            ground_mask = ~obs_mask
        t2 = time.perf_counter()

        # Stage 3 usa resultado de Stage 2
        r2 = {**r1, 'obs_mask': obs_mask, 'ground_mask': ground_mask, 'curb_mask': curb_mask}
        r3 = pipe.stage3_cluster_filtering(pts, r2)
        t3 = time.perf_counter()

        # Stage 4 usa resultado de Stage 3
        obbs = pipe.stage4_extract_obbs(pts, stage3_result=r3)
        t4 = time.perf_counter()

        if i < args.warmup:
            continue

        t_s1.append((t1 - t0) * 1000)
        t_s2.append((t2 - t1) * 1000)
        t_s3.append((t3 - t2) * 1000)
        t_s4.append((t4 - t3) * 1000)
        t_total.append((t4 - t0) * 1000)

    def stats(name, arr):
        a = np.array(arr)
        print(f'  {name:<14} mean={a.mean():6.1f}  median={np.median(a):6.1f}  '
              f'p95={np.percentile(a,95):6.1f}  min={a.min():6.1f}  max={a.max():6.1f} ms')

    print(f'  n = {len(t_total)} frames (warmup={args.warmup})\n')
    stats('Stage 1 PW++',    t_s1)
    stats('Stage 2 Curb',    t_s2)
    stats('Stage 3 DBSCAN',  t_s3)
    stats('Stage 4 OBB',     t_s4)
    stats('Pipeline total',  t_total)

    mean_total = np.mean(t_total)
    print(f'\n  FPS medio: {1000/mean_total:.1f} Hz')
    print(f'  Objetivo tiempo real (10 Hz): {"OK" if mean_total <= 100 else "NO"}')


if __name__ == '__main__':
    main()
