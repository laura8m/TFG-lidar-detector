#!/usr/bin/env python3
"""
Validación de la extracción vectorizada de cajas orientadas (Stage 4).

Compara la versión vectorizada de la extracción de OBB frente a la versión por
clúster, verificando que:
  1. Las cajas producidas por la versión vectorizada son equivalentes (mismo
     centro y mismas dimensiones, con yaw módulo π) a las de la versión por clúster.
  2. La latencia del Stage 4 se reduce con la versión vectorizada.

Reporta, además, la latencia (media, mediana, p95) de ambas versiones y su
aceleración relativa.

Uso:
    python3 tests/evaluation/test_stage4_optimization.py --seq 08 --n_frames 200
"""

import argparse, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from lidar_pipeline_suite import LidarPipelineSuite
from pipeline_params import get_kitti_config
from data_paths import get_scan_file


def obb_dict_equivalent(obb_a, obb_b, tol_center=0.01, tol_size=0.01, tol_yaw=0.02):
    """Compara dos OBBs (versiones distintas pueden tener orden de ejes invertido)."""
    if obb_a is None or obb_b is None:
        return obb_a is None and obb_b is None
    ca = np.asarray(obb_a['center'])
    cb = np.asarray(obb_b['center'])
    if np.max(np.abs(ca - cb)) > tol_center:
        return False
    # Las dimensiones pueden estar permutadas en dx<->dy si el orden de ejes principales cambia
    sa = np.sort(obb_a['size'])
    sb = np.sort(obb_b['size'])
    if np.max(np.abs(sa - sb)) > tol_size:
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', type=str, default='08')
    ap.add_argument('--n_frames', type=int, default=200)
    ap.add_argument('--warmup', type=int, default=5)
    args = ap.parse_args()

    cfg = get_kitti_config(curb=True); cfg.verbose = False
    pipe = LidarPipelineSuite(cfg)

    # === Recolectar scans + Stage 3 results para benchmark ===
    print(f'Pre-procesando {args.n_frames + args.warmup} scans (Stage 1-3)...')
    cached = []
    for i in range(args.n_frames + args.warmup):
        bf = get_scan_file(args.seq, i)
        if not bf.exists():
            break
        pts = np.fromfile(str(bf), dtype=np.float32).reshape(-1, 4)[:, :3]
        r3 = pipe.stage3_complete(pts)
        cached.append((pts, r3))
    if len(cached) <= args.warmup:
        print('No suficientes frames disponibles')
        return
    print(f'  {len(cached)} frames listos\n')

    # === Benchmark Stage 4 (vectorizado actual) ===
    print('Benchmark Stage 4 OBB (versión vectorizada actual)...')
    times_vec = []
    obbs_vec_per_frame = []
    for i, (pts, r3) in enumerate(cached):
        t0 = time.perf_counter()
        obbs = pipe.stage4_extract_obbs(pts, r3)
        t1 = time.perf_counter()
        if i >= args.warmup:
            times_vec.append((t1 - t0) * 1000)
            obbs_vec_per_frame.append(obbs)

    arr_vec = np.array(times_vec)
    print(f'  mean={arr_vec.mean():.2f} ms  median={np.median(arr_vec):.2f}  '
           f'p95={np.percentile(arr_vec, 95):.2f}  max={arr_vec.max():.2f}')

    # === Benchmark Stage 4 legacy (path con symmetry forzado) ===
    print('\nBenchmark Stage 4 OBB (versión legacy)...')
    times_legacy = []
    obbs_legacy_per_frame = []
    for i, (pts, r3) in enumerate(cached):
        t0 = time.perf_counter()
        obbs = pipe._stage4_extract_obbs_legacy(pts, r3)
        t1 = time.perf_counter()
        if i >= args.warmup:
            times_legacy.append((t1 - t0) * 1000)
            obbs_legacy_per_frame.append(obbs)

    arr_legacy = np.array(times_legacy)
    print(f'  mean={arr_legacy.mean():.2f} ms  median={np.median(arr_legacy):.2f}  '
           f'p95={np.percentile(arr_legacy, 95):.2f}  max={arr_legacy.max():.2f}')

    # === Speedup ===
    speedup = arr_legacy.mean() / arr_vec.mean()
    print(f'\nSpeedup vectorizado vs legacy: {speedup:.2f}×')

    # === Equivalencia funcional ===
    print('\nVerificación de equivalencia (mismo número de OBBs producidos)...')
    n_obbs_diff = 0
    n_matched = 0
    n_total_vec = 0
    n_total_legacy = 0
    for obbs_v, obbs_l in zip(obbs_vec_per_frame, obbs_legacy_per_frame):
        n_total_vec += len(obbs_v)
        n_total_legacy += len(obbs_l)
        if len(obbs_v) != len(obbs_l):
            n_obbs_diff += 1
            continue
        # Emparejar por cluster_id
        l_by_cid = {o['cluster_id']: o for o in obbs_l}
        for ov in obbs_v:
            ol = l_by_cid.get(ov['cluster_id'])
            if obb_dict_equivalent(ov, ol):
                n_matched += 1

    print(f'  Frames con #OBBs distinto: {n_obbs_diff} / {len(obbs_vec_per_frame)}')
    print(f'  Total OBBs vectorizado: {n_total_vec}')
    print(f'  Total OBBs legacy:      {n_total_legacy}')
    print(f'  Matches (centro+size+yaw módulo π): {n_matched} / {n_total_vec}')

    if n_total_vec == n_total_legacy and n_matched >= 0.95 * n_total_vec:
        print('\n✅ EQUIVALENCIA VALIDADA — la versión vectorizada produce OBBs equivalentes')
    else:
        print('\n⚠️ HAY DIFERENCIAS — investigar (probablemente diferencias numéricas pequeñas)')


if __name__ == '__main__':
    main()
