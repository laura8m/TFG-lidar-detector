#!/usr/bin/env python3
"""
Benchmark de latencia Python frente a C++, por etapa y para el pipeline completo.

Mide la latencia (media, mediana, p95) de cada etapa en sus distintas
implementaciones, cuando existen ambas:

  Stage 1 (segmentación de suelo): solo C++ (Patchwork++ no tiene versión Python).
  Stage 2 (bordillos):             C++ con OpenMP frente a la versión Python.
  Stage 3 (clustering):            versión C++ frente a DBSCAN de sklearn en Python.
  Stage 4 (cajas orientadas):      versión C++ frente a versión vectorizada con
                                   numpy frente a la versión Python por clúster.

Para el pipeline completo compara las variantes íntegramente en Python frente a
la acelerada con C++, reportando latencia, aceleración relativa y frames por segundo.

Uso:
    python3 tests/evaluation/test_python_vs_cpp_benchmark.py --dataset kitti --seq 08 --n_frames 100
    python3 tests/evaluation/test_python_vs_cpp_benchmark.py --dataset goose --n_frames 100
"""

import argparse, sys, time, glob
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
import lidar_pipeline_suite as lps
from lidar_pipeline_suite import LidarPipelineSuite
from pipeline_params import get_kitti_config, get_goose_config
from data_paths import (get_scan_file, get_velodyne_dir, GOOSE_DATA_ROOT)

# Módulos C++
try:
    import curb_detection_cpp
    HAS_CURB = True
except ImportError:
    HAS_CURB = False

try:
    import obb_extraction_cpp
    HAS_OBB = True
except ImportError:
    HAS_OBB = False

try:
    import voxel_cluster_cpp
    HAS_VOX = True
except ImportError:
    HAS_VOX = False


def iter_scans(dataset, args):
    """Devuelve lista de paths .bin."""
    if dataset == 'kitti':
        vel_dir = get_velodyne_dir(args.seq)
        files = sorted(vel_dir.glob('*.bin'))[:args.n_frames + args.warmup]
        return [str(f) for f in files]
    else:
        data_dir = Path(args.data_dir) if args.data_dir else GOOSE_DATA_ROOT
        pattern = str(data_dir / 'lidar' / 'val' / '**' / '*_vls128.bin')
        return sorted(glob.glob(pattern, recursive=True))[:args.n_frames + args.warmup]


def stats_str(arr, label):
    a = np.array(arr) if arr else np.array([0.0])
    return (f"  {label:<40} mean={a.mean():>7.2f}  median={np.median(a):>7.2f}  "
            f"p95={np.percentile(a,95):>7.2f}  min={a.min():>6.2f}  max={a.max():>6.2f} ms")


def benchmark_stage2(pts_list, gmasks, cfg, warmup):
    """Stage 2 Curb: Python fallback vs C++ (curb_detection_cpp, OpenMP)."""
    print('\n' + '=' * 100)
    print('  Stage 2 Curb — Python fallback vs C++ (curb_detection_cpp, OpenMP)')
    print('=' * 100)
    if not HAS_CURB:
        print('  curb_detection_cpp no disponible — skip')
        return

    pipe = LidarPipelineSuite(cfg)
    beam_elev = np.empty(0, dtype=np.float32)
    if cfg.use_empirical_ring_lut:
        lut = pipe._ensure_ring_lut(pts_list[0])
        if lut is not None:
            beam_elev = lut.astype(np.float32)

    t_cpp, t_py = [], []
    for i, (pts, gm) in enumerate(zip(pts_list, gmasks)):
        pts_f = pts.astype(np.float32)

        # C++ (OpenMP)
        t0 = time.perf_counter()
        _ = curb_detection_cpp.detect_curbs(
            pts_f, gm, beam_elev,
            n_rings=cfg.n_rings, fov_up_deg=cfg.fov_up_deg, fov_down_deg=cfg.fov_down_deg,
            curb_height_min=cfg.curb_height_min, curb_height_max=cfg.curb_height_max,
            curb_min_consecutive=cfg.curb_min_consecutive, ring_gap=cfg.curb_ring_gap,
            max_range=cfg.curb_max_range, normal_angle_max=cfg.curb_normal_angle_max,
            normal_k=cfg.curb_normal_k)
        t1 = time.perf_counter()
        # Python (fallback): forzamos desactivando HAS_CPP global
        orig = lps.HAS_CPP
        lps.HAS_CPP = False
        _ = pipe.detect_curbs(pts, gm)
        lps.HAS_CPP = orig
        t2 = time.perf_counter()

        if i < warmup:
            continue
        t_cpp.append((t1 - t0) * 1000)
        t_py.append((t2 - t1) * 1000)

    print(stats_str(t_py,  'Python (sin C++)'))
    print(stats_str(t_cpp, 'C++ (curb_detection_cpp, OpenMP)'))
    if t_py and t_cpp:
        print(f'\n  Speedup C++ vs Python: {np.mean(t_py)/np.mean(t_cpp):.2f}×')


def benchmark_stage3(pts_list, obs_masks, cfg, warmup):
    """Stage 3 DBSCAN: sklearn Python vs voxel_cluster_cpp."""
    print('\n' + '=' * 100)
    print('  Stage 3 DBSCAN — sklearn Python vs voxel_cluster_cpp')
    print('=' * 100)
    if not HAS_VOX:
        print('  voxel_cluster_cpp no disponible — skip')
        return

    from sklearn.cluster import DBSCAN as SkDBSCAN

    t_cpp, t_py, t_pyopt = [], [], []
    for i, (pts, om) in enumerate(zip(pts_list, obs_masks)):
        obs_pts = pts[om].astype(np.float32)
        if len(obs_pts) == 0:
            if i >= warmup:
                t_cpp.append(0); t_py.append(0); t_pyopt.append(0)
            continue

        # C++
        t0 = time.perf_counter()
        _, _ = voxel_cluster_cpp.voxel_cluster(
            obs_pts, cfg.cluster_voxel_size, cfg.cluster_min_pts)
        t1 = time.perf_counter()
        # Python NAÏVE: sklearn DBSCAN sobre la nube de obstáculos COMPLETA
        _ = SkDBSCAN(eps=cfg.cluster_eps, min_samples=cfg.cluster_min_samples).fit_predict(obs_pts)
        t2 = time.perf_counter()
        # Python OPTIMIZADO: voxel downsampling + DBSCAN sobre centroides + n_jobs=-1
        #   (réplica exacta del fallback de producción, lidar_pipeline_suite.py stage3)
        voxel_size = cfg.cluster_eps * 0.3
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
        voxel_centroids = voxel_centroids.astype(np.float32)
        voxel_labels = SkDBSCAN(
            eps=cfg.cluster_eps,
            min_samples=max(2, cfg.cluster_min_samples // 2),
            n_jobs=-1).fit_predict(voxel_centroids)
        _ = voxel_labels[inverse]
        t3 = time.perf_counter()

        if i < warmup:
            continue
        t_cpp.append((t1 - t0) * 1000)
        t_py.append((t2 - t1) * 1000)
        t_pyopt.append((t3 - t2) * 1000)

    print(stats_str(t_py,    'Python NAÏVE (sklearn DBSCAN nube completa)'))
    print(stats_str(t_pyopt, 'Python OPTIMIZADO (voxel + DBSCAN centroides)'))
    print(stats_str(t_cpp,   'voxel_cluster_cpp (C++)'))
    if t_py and t_cpp:
        print(f'\n  Speedup C++ vs Python naïve:      {np.mean(t_py)/np.mean(t_cpp):.2f}×')
    if t_pyopt and t_cpp:
        print(f'  Speedup C++ vs Python optimizado: {np.mean(t_pyopt)/np.mean(t_cpp):.2f}×')
    if t_py and t_pyopt:
        print(f'  Speedup optimizado vs naïve:      {np.mean(t_py)/np.mean(t_pyopt):.2f}×')


def benchmark_stage4(pts_list, r3_list, pipe, warmup):
    """Stage 4 OBB: legacy Python vs vectorizado numpy vs C++."""
    print('\n' + '=' * 100)
    print('  Stage 4 OBB — Python legacy vs Python vectorizado vs C++')
    print('=' * 100)

    t_cpp, t_pyvec, t_legacy = [], [], []
    for i, (pts, r3) in enumerate(zip(pts_list, r3_list)):
        # Legacy Python (path con bucle por cluster)
        t0 = time.perf_counter()
        _ = pipe._stage4_extract_obbs_legacy(pts, r3)
        t1 = time.perf_counter()

        # Vectorizado numpy (forzando HAS_OBB_CPP=False)
        orig = lps.HAS_OBB_CPP
        lps.HAS_OBB_CPP = False
        _ = pipe.stage4_extract_obbs(pts, r3)
        lps.HAS_OBB_CPP = orig
        t2 = time.perf_counter()

        # C++ obb_extraction
        if HAS_OBB:
            _ = pipe.stage4_extract_obbs(pts, r3)
            t3 = time.perf_counter()
        else:
            t3 = t2

        if i < warmup:
            continue
        t_legacy.append((t1 - t0) * 1000)
        t_pyvec.append((t2 - t1) * 1000)
        t_cpp.append((t3 - t2) * 1000)

    print(stats_str(t_legacy, 'Python legacy (bucle por cluster)'))
    print(stats_str(t_pyvec,  'Python vectorizado (numpy)'))
    print(stats_str(t_cpp,    'C++ (obb_extraction_cpp)'))
    if t_legacy and t_pyvec:
        print(f'\n  Speedup Vectorizado vs Legacy: {np.mean(t_legacy)/np.mean(t_pyvec):.2f}×')
    if t_pyvec and t_cpp and HAS_OBB:
        print(f'  Speedup C++ vs Vectorizado:    {np.mean(t_pyvec)/np.mean(t_cpp):.2f}×')
    if t_legacy and t_cpp and HAS_OBB:
        print(f'  Speedup C++ vs Legacy:         {np.mean(t_legacy)/np.mean(t_cpp):.2f}×')


def benchmark_pipeline_full(pts_list, cfg, warmup):
    """Pipeline completo S1-S4 — todas-Python vs todas-C++."""
    print('\n' + '=' * 100)
    print('  PIPELINE COMPLETO — Todo-Python vs Todo-C++ (configuración actual)')
    print('=' * 100)

    # Modo TODO C++ (defaults)
    pipe = LidarPipelineSuite(cfg)
    t_full_cpp = []
    for i, pts in enumerate(pts_list):
        t0 = time.perf_counter()
        r1 = pipe.stage1_complete(pts)
        N = len(pts)
        obs_mask = np.zeros(N, dtype=bool)
        obs_mask[r1['nonground_indices']] = True
        ground_mask = ~obs_mask
        if cfg.enable_curb_detection:
            curb_mask = pipe.detect_curbs(pts, ground_mask)
            obs_mask |= curb_mask
            ground_mask = ~obs_mask
        else:
            curb_mask = np.zeros(N, dtype=bool)
        r2 = {**r1, 'obs_mask': obs_mask, 'ground_mask': ground_mask, 'curb_mask': curb_mask}
        r3 = pipe.stage3_cluster_filtering(pts, r2)
        _ = pipe.stage4_extract_obbs(pts, stage3_result=r3)
        t1 = time.perf_counter()
        if i < warmup:
            continue
        t_full_cpp.append((t1 - t0) * 1000)

    # Modo todo-Python (HAS_CPP=False, HAS_OBB_CPP=False)
    orig_cpp, orig_obb = lps.HAS_CPP, lps.HAS_OBB_CPP
    lps.HAS_CPP = False
    lps.HAS_OBB_CPP = False
    pipe_py = LidarPipelineSuite(cfg)
    t_full_py = []
    for i, pts in enumerate(pts_list):
        t0 = time.perf_counter()
        try:
            r1 = pipe_py.stage1_complete(pts)
            N = len(pts)
            obs_mask = np.zeros(N, dtype=bool)
            obs_mask[r1['nonground_indices']] = True
            ground_mask = ~obs_mask
            if cfg.enable_curb_detection:
                curb_mask = pipe_py.detect_curbs(pts, ground_mask)
                obs_mask |= curb_mask
                ground_mask = ~obs_mask
            else:
                curb_mask = np.zeros(N, dtype=bool)
            r2 = {**r1, 'obs_mask': obs_mask, 'ground_mask': ground_mask, 'curb_mask': curb_mask}
            r3 = pipe_py.stage3_cluster_filtering(pts, r2)
            _ = pipe_py.stage4_extract_obbs(pts, stage3_result=r3)
        except Exception as e:
            print(f'  ⚠️ Error en pipeline Python: {e}')
            break
        t1 = time.perf_counter()
        if i < warmup:
            continue
        t_full_py.append((t1 - t0) * 1000)
    # Modo todo-Python NAÏVE (Stage 3 = sklearn DBSCAN sobre nube completa, Stage 4 = legacy)
    from sklearn.cluster import DBSCAN as SkDBSCAN
    lps.HAS_CPP = False
    lps.HAS_OBB_CPP = False
    pipe_naive = LidarPipelineSuite(cfg)
    t_full_naive = []
    for i, pts in enumerate(pts_list):
        t0 = time.perf_counter()
        try:
            r1 = pipe_naive.stage1_complete(pts)
            N = len(pts)
            obs_mask = np.zeros(N, dtype=bool)
            obs_mask[r1['nonground_indices']] = True
            ground_mask = ~obs_mask
            if cfg.enable_curb_detection:
                curb_mask = pipe_naive.detect_curbs(pts, ground_mask)
                obs_mask |= curb_mask
                ground_mask = ~obs_mask
            else:
                curb_mask = np.zeros(N, dtype=bool)
            # Stage 3 NAÏVE: DBSCAN sklearn sobre la nube de obstáculos completa
            obs_pts = pts[obs_mask].astype(np.float32)
            cluster_labels_full = np.full(N, -1, dtype=np.int64)
            if len(obs_pts) > 0:
                labels = SkDBSCAN(eps=cfg.cluster_eps,
                                  min_samples=cfg.cluster_min_samples).fit_predict(obs_pts)
                cluster_labels_full[obs_mask] = labels
            r3 = {**r1, 'obs_mask': obs_mask, 'ground_mask': ground_mask,
                  'curb_mask': curb_mask, 'cluster_labels': cluster_labels_full}
            # Stage 4 LEGACY (bucle por cluster)
            _ = pipe_naive._stage4_extract_obbs_legacy(pts, r3)
        except Exception as e:
            print(f'  ⚠️ Error en pipeline Python naïve: {e}')
            break
        t1 = time.perf_counter()
        if i < warmup:
            continue
        t_full_naive.append((t1 - t0) * 1000)
    lps.HAS_CPP, lps.HAS_OBB_CPP = orig_cpp, orig_obb

    print(stats_str(t_full_naive, 'Pipeline Python NAÏVE (DBSCAN completo + OBB legacy)'))
    print(stats_str(t_full_py,    'Pipeline Python OPTIMIZADO (voxel-DBSCAN + OBB vect.)'))
    print(stats_str(t_full_cpp,   'Pipeline C++ optimizado'))

    print('\n  --- Tiempo real (umbral 100 ms / 10 Hz, mediana) ---')
    for arr, label in [(t_full_naive, 'Python naïve'),
                       (t_full_py,    'Python optimizado'),
                       (t_full_cpp,   'C++')]:
        if not arr:
            continue
        m = float(np.median(np.array(arr)))
        rt = '✅ CUMPLE' if m <= 100 else '❌ NO CUMPLE'
        print(f'  {label:<20} mediana={m:>7.2f} ms | {1000/m:>5.1f} Hz | tiempo real: {rt}')
    if t_full_py and t_full_cpp:
        print(f'\n  Speedup C++ vs Python optimizado: '
              f'{np.median(t_full_py)/np.median(t_full_cpp):.2f}×')
    if t_full_naive and t_full_cpp:
        print(f'  Speedup C++ vs Python naïve:      '
              f'{np.median(t_full_naive)/np.median(t_full_cpp):.2f}×')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['kitti', 'goose'], required=True)
    ap.add_argument('--seq', type=str, default='08')
    ap.add_argument('--n_frames', type=int, default=100)
    ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('--data_dir', default=None)
    args = ap.parse_args()

    print('=' * 100)
    print(f'BENCHMARK PYTHON vs C++ — {args.dataset.upper()}')
    print('=' * 100)
    print(f'  curb_cpp={HAS_CURB}, voxel={HAS_VOX}, obb_cpp={HAS_OBB}')

    if args.dataset == 'kitti':
        cfg = get_kitti_config(curb=True)
    else:
        cfg = get_goose_config(curb=True)
    cfg.verbose = False

    scan_paths = iter_scans(args.dataset, args)
    print(f'  Scans: {len(scan_paths)}')

    # Pre-cargar puntos + Stage 1 + Stage 3 para reutilizar entre benchmarks
    pts_list = []
    gmasks = []
    obs_masks = []
    r3_list = []
    pipe = LidarPipelineSuite(cfg)
    print('\nPre-cargando frames + Stage 1+3...')
    for p in scan_paths:
        pts = np.fromfile(p, dtype=np.float32).reshape(-1, 4)[:, :3]
        pts_list.append(pts)
        r1 = pipe.stage1_complete(pts)
        N = len(pts)
        gm = np.ones(N, dtype=bool)
        gm[r1['nonground_indices']] = False
        gmasks.append(gm)
        om = np.zeros(N, dtype=bool)
        om[r1['nonground_indices']] = True
        obs_masks.append(om)
        r3 = pipe.stage3_complete(pts)
        r3_list.append(r3)
    print(f'  Pre-cargados: {len(pts_list)} frames')

    benchmark_stage2(pts_list, gmasks, cfg, args.warmup)
    benchmark_stage3(pts_list, obs_masks, cfg, args.warmup)
    benchmark_stage4(pts_list, r3_list, pipe, args.warmup)
    benchmark_pipeline_full(pts_list, cfg, args.warmup)


if __name__ == '__main__':
    main()
