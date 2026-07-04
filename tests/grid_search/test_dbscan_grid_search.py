#!/usr/bin/env python3
"""
Grid search de los parámetros de clustering DBSCAN de la etapa de agrupación.

Propósito:
  Explorar el efecto de los parámetros de DBSCAN (radio de vecindad, mínimo de
  muestras y tamaño mínimo de cluster) sobre el F1 de obstáculos, midiendo si el
  filtrado por clustering aporta o resta respecto a no aplicarlo.

Protocolo SemanticKITTI:
  Cachea las etapas previas (Patchwork++, rechazo de muros y bordillos) una vez
  por frame y solo varía DBSCAN. Train (seq 00-07, 09-10) y val (seq 08).

Parámetros explorados:
  - cluster_eps:         [0.4, 0.6, 0.8, 1.0, 1.2, 1.5]
  - cluster_min_samples: [5, 8, 12, 16]
  - cluster_min_pts:     [5, 10, 15, 20, 30]

Produce:
  Ranking por F1 frente al baseline sin DBSCAN.

Uso:
    python3 tests/grid_search/test_dbscan_grid_search.py --stride 5
    python3 tests/grid_search/test_dbscan_grid_search.py --stride 5 --seq 08
"""

import sys
import numpy as np
from pathlib import Path
import argparse
import time
from itertools import product
from sklearn.cluster import DBSCAN

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from lidar_pipeline_suite import LidarPipelineSuite, PipelineConfig
from pipeline_params import get_kitti_config
from data_paths import (get_scan_file, get_label_file, get_velodyne_dir, get_labels_dir,
                        VELODYNE_ROOT, OBSTACLE_LABELS, IGNORE_LABELS, CURB_LABEL)

SEMANTICKITTI_TRAIN = ['00', '01', '02', '03', '04', '05', '06', '07', '09', '10']
SEMANTICKITTI_VAL = ['08']


def discover_scan_ids(seq, stride=5):
    vel_dir = get_velodyne_dir(seq)
    lab_dir = get_labels_dir(seq, use_curb=True)
    if not vel_dir.exists() or not lab_dir.exists():
        return []
    vel_ids = {int(f.stem) for f in vel_dir.glob('*.bin')}
    lab_ids = {int(f.stem) for f in lab_dir.glob('*.label')}
    return sorted(vel_ids & lab_ids)[::stride]


def replay_dbscan(points, obs_mask, curb_mask, eps, min_samples, min_pts):
    """Aplica DBSCAN sobre obs_mask, preservando curb_mask."""
    obs_indices = np.where(obs_mask)[0]
    n_obs = len(obs_indices)
    if n_obs == 0:
        return obs_mask.copy()

    obs_pts = points[obs_indices]

    # Voxel downsampling
    voxel_size = eps * 0.3
    vox_coords = np.floor(obs_pts / voxel_size).astype(np.int32)
    vox_keys = (vox_coords[:, 0].astype(np.int64) * 1000003 +
                vox_coords[:, 1].astype(np.int64) * 1009 +
                vox_coords[:, 2].astype(np.int64))

    unique_keys, inverse, counts = np.unique(vox_keys, return_inverse=True, return_counts=True)
    n_voxels = len(unique_keys)
    voxel_centroids = np.column_stack([
        np.bincount(inverse, weights=obs_pts[:, d], minlength=n_voxels)
        for d in range(3)
    ]) / counts[:, np.newaxis]

    db = DBSCAN(eps=eps, min_samples=max(2, min_samples // 2), n_jobs=1)
    voxel_labels = db.fit_predict(voxel_centroids.astype(np.float32))
    cluster_labels_obs = voxel_labels[inverse]

    max_label = cluster_labels_obs.max()
    N = len(points)
    if max_label >= 0:
        cluster_sizes = np.bincount(cluster_labels_obs[cluster_labels_obs >= 0],
                                     minlength=max_label + 1)
        point_cluster_size = np.where(
            cluster_labels_obs >= 0,
            cluster_sizes[cluster_labels_obs.clip(0)], 0)
        valid_mask_obs = point_cluster_size >= min_pts
    else:
        valid_mask_obs = np.zeros(n_obs, dtype=bool)

    obs_mask_new = np.zeros(N, dtype=bool)
    obs_mask_new[obs_indices[valid_mask_obs]] = True
    # Preservar curb detections
    obs_mask_new |= curb_mask
    return obs_mask_new


def main():
    parser = argparse.ArgumentParser(description='Grid Search DBSCAN (Stage 3) con labels curb=3')
    parser.add_argument('--stride', type=int, default=5)
    parser.add_argument('--seq', nargs='*', default=None)
    args = parser.parse_args()

    # Determinar secuencias
    available = set()
    if VELODYNE_ROOT.exists():
        available = {d.name for d in VELODYNE_ROOT.iterdir() if d.is_dir()}

    if args.seq:
        train_seqs = [s for s in args.seq if s in SEMANTICKITTI_TRAIN and s in available]
        val_seqs = [s for s in args.seq if s in SEMANTICKITTI_VAL and s in available]
        if not train_seqs and not val_seqs:
            val_seqs = [s for s in args.seq if s in available]
    else:
        train_seqs = [s for s in SEMANTICKITTI_TRAIN if s in available]
        val_seqs = [s for s in SEMANTICKITTI_VAL if s in available]

    eval_seqs = val_seqs if val_seqs else train_seqs

    print("=" * 100)
    print("GRID SEARCH — DBSCAN (Stage 3) con labels curb=3")
    print("=" * 100)

    # Grid
    eps_values = [0.4, 0.6, 0.8, 1.0, 1.2, 1.5]
    min_samples_values = [5, 8, 12, 16]
    min_pts_values = [5, 10, 15, 20, 30]
    combos = list(product(eps_values, min_samples_values, min_pts_values))

    print(f"\nSeqs evaluación: {eval_seqs}")
    print(f"Stride: {args.stride}")
    print(f"Combos: {len(combos)}")

    # Precomputar Stage 1+2 (PW++ + WR + Curb)
    print(f"\nPrecomputando Stage 1+2 (PW++ + WR + Curb)...")
    cfg = get_kitti_config(curb=True)
    cfg.enable_cluster_filtering = False
    cfg.verbose = False
    pipe = LidarPipelineSuite(cfg)

    cached = []
    for seq in eval_seqs:
        sids = discover_scan_ids(seq, args.stride)
        for sid in sids:
            pts = np.fromfile(str(get_scan_file(seq, sid)), dtype=np.float32).reshape(-1, 4)[:, :3]
            lbl = np.fromfile(str(get_label_file(seq, sid, use_curb=True)), dtype=np.uint32) & 0xFFFF
            r = pipe.stage2_complete(pts)
            gt_obs = np.isin(lbl, OBSTACLE_LABELS)
            valid = ~np.isin(lbl, IGNORE_LABELS)
            gt_curb = lbl == CURB_LABEL
            cached.append({
                'pts': pts, 'obs_mask': r['obs_mask'], 'curb_mask': r.get('curb_mask', np.zeros(len(pts), dtype=bool)),
                'gt_obs': gt_obs, 'valid': valid, 'gt_curb': gt_curb,
            })

    print(f"  {len(cached)} frames cacheados")

    # Baseline sin DBSCAN
    tp, fp, fn = 0, 0, 0
    for d in cached:
        g, p = d['gt_obs'] & d['valid'], d['obs_mask'] & d['valid']
        tp += int(np.sum(g & p)); fp += int(np.sum(~g & p)); fn += int(np.sum(g & ~p))
    bl_f1 = 2*tp/(2*tp+fp+fn)*100
    bl_p = tp/(tp+fp)*100
    bl_r = tp/(tp+fn)*100
    print(f"\n  Baseline (sin DBSCAN): F1={bl_f1:.1f}% P={bl_p:.1f}% R={bl_r:.1f}%")

    # Grid search
    print(f"\n--- GRID SEARCH: {len(combos)} combos ---")
    results = []
    t0 = time.time()

    for idx, (eps, ms, mp) in enumerate(combos):
        tp, fp, fn, ct, cn = 0, 0, 0, 0, 0
        for d in cached:
            obs_dbscan = replay_dbscan(d['pts'], d['obs_mask'], d['curb_mask'], eps, ms, mp)
            g, p = d['gt_obs'] & d['valid'], obs_dbscan & d['valid']
            tp += int(np.sum(g & p)); fp += int(np.sum(~g & p)); fn += int(np.sum(g & ~p))
            nc = int(d['gt_curb'].sum())
            if nc > 0:
                ct += int(np.sum(d['gt_curb'] & obs_dbscan)); cn += nc

        prec = tp/(tp+fp)*100 if (tp+fp)>0 else 0
        rec = tp/(tp+fn)*100 if (tp+fn)>0 else 0
        f1 = 2*prec*rec/(prec+rec) if (prec+rec)>0 else 0
        cr = ct/cn*100 if cn>0 else 0
        results.append({'eps': eps, 'ms': ms, 'mp': mp, 'f1': f1, 'prec': prec, 'rec': rec, 'curb_r': cr})

        if (idx+1) % 20 == 0:
            elapsed = time.time() - t0
            eta = elapsed/(idx+1) * (len(combos)-idx-1)
            print(f"  [{idx+1}/{len(combos)}] ETA: {eta:.0f}s")

    results.sort(key=lambda x: x['f1'], reverse=True)
    elapsed = time.time() - t0

    # Resultados
    print(f"\n  {len(combos)} combos en {elapsed:.0f}s")
    print(f"\n--- TOP 15 (por F1) ---")
    print(f"  {'#':>3} {'eps':>5} {'ms':>4} {'mp':>4} | {'F1':>7} {'P':>7} {'R':>7} {'CurbR':>7} {'ΔF1':>7}")
    print(f"  {'-'*60}")
    for i, r in enumerate(results[:15]):
        df1 = r['f1'] - bl_f1
        print(f"  {i+1:3d} {r['eps']:5.1f} {r['ms']:4d} {r['mp']:4d} | {r['f1']:6.1f}% {r['prec']:6.1f}% {r['rec']:6.1f}% {r['curb_r']:6.1f}% {df1:+6.2f}%")

    best = results[0]
    print(f"\n{'='*100}")
    print(f"MEJOR: eps={best['eps']}, min_samples={best['ms']}, min_pts={best['mp']}")
    print(f"  F1={best['f1']:.1f}% P={best['prec']:.1f}% R={best['rec']:.1f}% CurbR={best['curb_r']:.1f}%")
    print(f"  Baseline (sin DBSCAN): F1={bl_f1:.1f}%")
    print(f"  ΔF1: {best['f1']-bl_f1:+.2f}%")
    print(f"{'='*100}")


if __name__ == '__main__':
    main()
