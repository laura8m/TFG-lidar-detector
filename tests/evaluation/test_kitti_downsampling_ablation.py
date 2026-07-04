#!/usr/bin/env python3
"""
Ablation study del downsampling (voxelizacion) previo al pipeline.

Evalua F1/latencia al reducir la densidad de la nube con distintos voxel_size.
Protocolo: pipeline completo sobre puntos downsampled, metricas evaluadas
sobre puntos originales via vecino mas cercano (KDTree).

Uso:
    python3 tests/evaluation/test_kitti_downsampling_ablation.py --stride 5 --seq 08
    python3 tests/evaluation/test_kitti_downsampling_ablation.py --voxel_sizes 0 0.05 0.10 0.20
"""

import sys
import time
import argparse
import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from lidar_pipeline_suite import LidarPipelineSuite, HAS_CPP
from pipeline_params import get_kitti_config
from data_paths import (get_scan_file, get_label_file, get_velodyne_dir,
                        get_labels_dir, OBSTACLE_LABELS, IGNORE_LABELS)

SEMANTICKITTI_VAL = ['08']
VOXEL_SIZES = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]


def voxel_downsample(pts, voxel_size):
    """Voxel downsampling: un punto por voxel (el primero que cae en cada celda)."""
    if voxel_size <= 0:
        return pts
    keys = np.floor(pts / voxel_size).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return pts[idx]


def propagate_mask_to_original(pts_orig, pts_down, mask_down):
    """Propaga obs_mask de la nube downsampled a la original via vecino mas cercano."""
    tree = cKDTree(pts_down)
    _, nn_idx = tree.query(pts_orig, k=1)
    return mask_down[nn_idx]


def discover_scan_ids(seq, stride, use_curb=True):
    vel_dir = get_velodyne_dir(seq)
    lab_dir = get_labels_dir(seq, use_curb=use_curb)
    if not vel_dir.exists() or not lab_dir.exists():
        return []
    vel_ids = {int(f.stem) for f in vel_dir.glob('*.bin')}
    lab_ids = {int(f.stem) for f in lab_dir.glob('*.label')}
    return sorted(vel_ids & lab_ids)[::stride]


def evaluate_voxel_size(pipe, frames, voxel_size):
    tp = fp = fn = 0
    t_down_total = t_pipe_total = 0.0
    n_pts_orig = n_pts_down = 0

    for bf, lf in frames:
        pts = np.fromfile(bf, dtype=np.float32).reshape(-1, 4)[:, :3]
        lbl = np.fromfile(lf, dtype=np.uint32) & 0xFFFF
        gt = np.isin(lbl, OBSTACLE_LABELS)
        valid = ~np.isin(lbl, IGNORE_LABELS)

        t0 = time.time()
        pts_down = voxel_downsample(pts, voxel_size)
        t_down_total += (time.time() - t0) * 1000

        t0 = time.time()
        r = pipe.stage3_complete(pts_down)
        t_pipe_total += (time.time() - t0) * 1000

        if voxel_size > 0:
            obs = propagate_mask_to_original(pts, pts_down, r['obs_mask'])
        else:
            obs = r['obs_mask']

        g = gt & valid
        p = obs & valid
        tp += int(np.sum(g & p))
        fp += int(np.sum(~g & p))
        fn += int(np.sum(g & ~p))
        n_pts_orig += len(pts)
        n_pts_down += len(pts_down)

    prec = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
    iou = tp / (tp + fp + fn) * 100 if (tp + fp + fn) > 0 else 0
    reduction = 100 * (1 - n_pts_down / n_pts_orig) if n_pts_orig else 0
    n = len(frames)

    return {
        'prec': prec, 'rec': rec, 'f1': f1, 'iou': iou,
        'reduction': reduction,
        't_down': t_down_total / n, 't_pipe': t_pipe_total / n,
        'n_down_avg': n_pts_down / n, 'n_orig_avg': n_pts_orig / n,
    }


def main():
    parser = argparse.ArgumentParser(
        description='Ablation study de voxel downsampling previo al pipeline')
    parser.add_argument('--stride', type=int, default=5)
    parser.add_argument('--seq', nargs='*', default=SEMANTICKITTI_VAL)
    parser.add_argument('--voxel_sizes', nargs='*', type=float, default=VOXEL_SIZES,
                        help='Tamanos de voxel a evaluar (0 = sin downsampling)')
    parser.add_argument('--use_original_labels', action='store_true',
                        help='Usar labels originales SemanticKITTI (sin curb=3)')
    args = parser.parse_args()

    print("=" * 105)
    print("ABLATION STUDY — VOXEL DOWNSAMPLING")
    print("=" * 105)
    print(f"Aceleracion C++: {'SI' if HAS_CPP else 'NO (Python fallback)'}")

    use_curb = not args.use_original_labels
    frames = []
    for seq in args.seq:
        for sid in discover_scan_ids(seq, args.stride, use_curb=use_curb):
            frames.append((str(get_scan_file(seq, sid)),
                           str(get_label_file(seq, sid, use_curb=use_curb))))
    print(f"Frames: {len(frames)} (seq={args.seq}, stride={args.stride})")

    cfg = get_kitti_config(curb=use_curb)
    cfg.verbose = False
    pipe = LidarPipelineSuite(cfg)

    print(f"\n  {'voxel':>8s} | {'pts_avg':>8s} {'red%':>6s} | "
          f"{'P':>6s} {'R':>6s} {'F1':>6s} {'dF1':>7s} {'IoU':>6s} | "
          f"{'t_down':>7s} {'t_pipe':>7s} {'t_tot':>7s}")
    print(f"  {'-' * 100}")

    base_f1 = None
    t_start = time.time()
    for vs in args.voxel_sizes:
        res = evaluate_voxel_size(pipe, frames, vs)
        if base_f1 is None:
            base_f1 = res['f1']
        df1 = f"{res['f1'] - base_f1:+6.2f}%"
        vs_str = 'baseline' if vs <= 0 else f"{vs:.2f}m"
        print(f"  {vs_str:>8s} | {res['n_down_avg']:8.0f} {res['reduction']:5.1f}% | "
              f"{res['prec']:5.1f}% {res['rec']:5.1f}% {res['f1']:5.1f}% {df1:>7s} {res['iou']:5.1f}% | "
              f"{res['t_down']:5.1f}ms {res['t_pipe']:5.1f}ms "
              f"{res['t_down'] + res['t_pipe']:6.1f}ms")

    print(f"\n  Tiempo total evaluacion: {time.time() - t_start:.0f}s")
    print("=" * 105)


if __name__ == '__main__':
    main()
