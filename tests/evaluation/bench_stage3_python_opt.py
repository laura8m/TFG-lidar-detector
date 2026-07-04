#!/usr/bin/env python3
"""
Mide de forma aislada la latencia de la etapa de clustering (Etapa 3) en sus
tres variantes y reporta el speedup relativo entre ellas:

  Python naive      : sklearn DBSCAN sobre la nube de obstaculos completa.
  Python optimizado : voxel downsampling + DBSCAN sobre centroides con varios
                      hilos (la misma estrategia que el fallback en Python).
  C++               : modulo voxel_cluster_cpp.

Uso (desde la raiz del detector, con PYTHONPATH=cpp/build):
    python3 -u tests/evaluation/bench_stage3_python_opt.py --dataset kitti --seq 08 --n_frames 200
    python3 -u tests/evaluation/bench_stage3_python_opt.py --dataset goose --n_frames 200
"""
import argparse, sys, time, glob
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from lidar_pipeline_suite import LidarPipelineSuite
from pipeline_params import get_kitti_config, get_goose_config
from data_paths import get_velodyne_dir, GOOSE_DATA_ROOT
from sklearn.cluster import DBSCAN as SkDBSCAN
import voxel_cluster_cpp

ap = argparse.ArgumentParser()
ap.add_argument('--dataset', choices=['kitti', 'goose'], default='kitti')
ap.add_argument('--seq', default='08')
ap.add_argument('--n_frames', type=int, default=200)
ap.add_argument('--warmup', type=int, default=5)
ap.add_argument('--data_dir', default=None)
args = ap.parse_args()

cfg = get_kitti_config(curb=True) if args.dataset == 'kitti' else get_goose_config(curb=True)
cfg.verbose = False

if args.dataset == 'kitti':
    files = sorted(get_velodyne_dir(args.seq).glob('*.bin'))[:args.n_frames + args.warmup]
    scan_paths = [str(f) for f in files]
else:
    root = Path(args.data_dir) if args.data_dir else GOOSE_DATA_ROOT
    pat = str(root / 'lidar' / 'val' / '**' / '*_vls128.bin')
    scan_paths = sorted(glob.glob(pat, recursive=True))[:args.n_frames + args.warmup]

pipe = LidarPipelineSuite(cfg)
print(f'Frames: {len(scan_paths)} | dataset={args.dataset} | '
      f'eps={cfg.cluster_eps} min_samples={cfg.cluster_min_samples} '
      f'voxel={cfg.cluster_voxel_size} min_pts={cfg.cluster_min_pts}')

t_naive, t_opt, t_cpp = [], [], []
for i, p in enumerate(scan_paths):
    pts = np.fromfile(p, dtype=np.float32).reshape(-1, 4)[:, :3]
    r1 = pipe.stage1_complete(pts)
    om = np.zeros(len(pts), dtype=bool)
    om[r1['nonground_indices']] = True
    obs_pts = pts[om].astype(np.float32)
    if len(obs_pts) == 0:
        continue

    # --- C++ ---
    t0 = time.perf_counter()
    voxel_cluster_cpp.voxel_cluster(obs_pts, cfg.cluster_voxel_size, cfg.cluster_min_pts)
    t1 = time.perf_counter()

    # --- Python NAÏVE: DBSCAN sobre la nube completa ---
    SkDBSCAN(eps=cfg.cluster_eps, min_samples=cfg.cluster_min_samples).fit_predict(obs_pts)
    t2 = time.perf_counter()

    # --- Python OPTIMIZADO: voxel + DBSCAN sobre centroides ---
    vs = cfg.cluster_eps * 0.3
    vc = np.floor(obs_pts / vs).astype(np.int32)
    keys = (vc[:, 0].astype(np.int64) * 1000003 +
            vc[:, 1].astype(np.int64) * 1009 +
            vc[:, 2].astype(np.int64))
    uk, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    nv = len(uk)
    cents = np.column_stack([
        np.bincount(inv, weights=obs_pts[:, d], minlength=nv) for d in range(3)
    ]) / cnt[:, None]
    cents = cents.astype(np.float32)
    lab = SkDBSCAN(eps=cfg.cluster_eps,
                   min_samples=max(2, cfg.cluster_min_samples // 2),
                   n_jobs=-1).fit_predict(cents)
    _ = lab[inv]
    t3 = time.perf_counter()

    if i < args.warmup:
        continue
    t_cpp.append((t1 - t0) * 1000)
    t_naive.append((t2 - t1) * 1000)
    t_opt.append((t3 - t2) * 1000)


def s(a, l):
    a = np.array(a)
    print(f'  {l:<46} mediana={np.median(a):7.2f}  mean={a.mean():7.2f}  p95={np.percentile(a,95):7.2f} ms')


print('\nEtapa 3 — clustering (latencia por frame):')
s(t_naive, 'Python NAÏVE (sklearn DBSCAN nube completa)')
s(t_opt,   'Python OPTIMIZADO (voxel + DBSCAN centroides)')
s(t_cpp,   'voxel_cluster_cpp (C++)')
print(f'\n  Speedup C++ vs Python optimizado: {np.median(t_opt)/np.median(t_cpp):.2f}×')
print(f'  Speedup C++ vs Python naive:      {np.median(t_naive)/np.median(t_cpp):.2f}×')
print(f'  Speedup optimizado vs naive:      {np.median(t_naive)/np.median(t_opt):.2f}×')
