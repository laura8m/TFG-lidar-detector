#!/usr/bin/env python3
"""
Sweep 2D sobre KITTI-360: cluster_voxel_size × obb_min_points.

Pregunta: ¿el par actual (cluster_voxel_size=0.45, obb_min_points=10) maximiza
la calidad de los OBB contra ground truth real de KITTI-360, o existe otra
combinación con mejor recall @ IoU sin sacrificar precision?

Estrategia memory-friendly:
  - Bucle externo por cluster_voxel_size (4 valores).
    Para cada voxel_size se actualiza cfg.cluster_voxel_size (Patchwork++ no
    necesita re-inicialización).
  - Bucle interno por frame: ejecuta Stages 1-3 UNA vez por frame y luego
    reaplica Stage 4 con cada obb_min_points (operación barata).
  - Acumula stats por (voxel_size, obb_min_points) sin guardar puntos.

Métricas por combinación:
  - Recall @ IoU 3D 0.25 / 0.5   (penaliza la cara oculta del LiDAR)
  - Recall @ BEV  0.25 / 0.5     (vista cenital — KITTI benchmark style)
  - Recall by center (centro GT dentro de pred OBB)
  - Nº de OBBs predichos por frame
  - Tiempo Stage 4 (extracción de OBBs)

Uso:
    export PYTHONPATH=$PYTHONPATH:/ruta/a/kitti360Scripts
    export KITTI360_DATASET=/ruta/a/KITTI-360
    python3 -u tests/grid_search/test_obb_quality_2d_sweep_kitti360.py --stride 10
"""
import argparse
import sys
import time
import warnings
import functools
from pathlib import Path
from itertools import product

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

# Forzar flush en todos los print() para que el output sea visible en tiempo real
# incluso bajo nohup con redirección a fichero (que normalmente bufferiza).
print = functools.partial(print, flush=True)

from lidar_pipeline_suite import LidarPipelineSuite
from pipeline_params import get_kitti_config
from obb_metrics import match_obbs, iou_3d_obb_exact

# kitti360_loader convive con los tests de evaluation/
sys.path.insert(0, str(Path(__file__).parent.parent / 'evaluation'))
from kitti360_loader import KITTI360Sequence, INSTANCE_LABELS


DYNAMIC_CLASSES = {
    'car', 'truck', 'bus', 'caravan', 'trailer', 'train',
    'motorcycle', 'bicycle', 'person', 'rider',
}

# Espacio de búsqueda
GRID_VOXEL_SIZE = [0.35, 0.45, 0.55, 0.65]
GRID_OBB_MIN_POINTS = [3, 5, 10, 15, 20]


def match_center_in_obb(pred_obbs, gt_list, margin=0.5):
    """TP si el centro del GT está dentro de algún pred OBB (con margen)."""
    tp = 0
    for g in gt_list:
        c = g['center']
        for p in pred_obbs:
            diff = c - p['center']
            cy, sy = np.cos(-p['yaw']), np.sin(-p['yaw'])
            px = diff[0] * cy - diff[1] * sy
            py = diff[0] * sy + diff[1] * cy
            pz = diff[2]
            dx, dy, dz = p['size']
            if (abs(px) <= dx / 2 + margin and
                    abs(py) <= dy / 2 + margin and
                    abs(pz) <= dz / 2 + margin):
                tp += 1
                break
    return tp


def evaluate_obbs(pred_obbs, gt_obbs):
    """Calcula métricas TP/FN para una lista de pred vs gt (IoU 3D, BEV, center)."""
    res = {}
    for thr in [0.25, 0.5]:
        # IoU 3D (volumétrica)
        m3d = match_obbs(pred_obbs, gt_obbs, iou_threshold=thr,
                          exact=True, metric='3d')
        res[f'tp_iou{thr}'] = m3d['tp']
        res[f'fn_iou{thr}'] = m3d['fn']
        # BEV (vista cenital, KITTI-style)
        mbev = match_obbs(pred_obbs, gt_obbs, iou_threshold=thr,
                           metric='bev')
        res[f'tp_bev{thr}'] = mbev['tp']
        res[f'fn_bev{thr}'] = mbev['fn']
    res['tp_center'] = match_center_in_obb(pred_obbs, gt_obbs, margin=0.5)
    res['fn_center'] = len(gt_obbs) - res['tp_center']
    return res


def new_acc():
    """Acumulador vacío para una combinación (vox, omp)."""
    empty_cls = {'tp_iou0.25': 0, 'fn_iou0.25': 0,
                  'tp_iou0.5':  0, 'fn_iou0.5':  0,
                  'tp_bev0.25': 0, 'fn_bev0.25': 0,
                  'tp_bev0.5':  0, 'fn_bev0.5':  0,
                  'tp_center':  0, 'fn_center':  0}
    return {
        'dyn':  {k: 0 for k in empty_cls},
        'stat': {k: 0 for k in empty_cls},
        'n_obbs': 0,
        'n_frames': 0,
        't_stage4': 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sequence', type=str,
                    default='2013_05_28_drive_0000_sync')
    ap.add_argument('--stride', type=int, default=10)
    ap.add_argument('--max_frames', type=int, default=None)
    ap.add_argument('--max_range', type=float, default=50.0)
    args = ap.parse_args()

    seq = KITTI360Sequence(args.sequence)
    frames = seq.available_frames()[::args.stride]
    if args.max_frames:
        frames = frames[:args.max_frames]

    print('=' * 95)
    print(f'SWEEP 2D OBB QUALITY  —  KITTI-360 {args.sequence}')
    print('=' * 95)
    print(f'  Frames a procesar: {len(frames)} (stride={args.stride})')
    print(f'  max_range GT: {args.max_range} m')
    print(f'  Grid: voxel_size × obb_min_points = '
           f'{len(GRID_VOXEL_SIZE)} × {len(GRID_OBB_MIN_POINTS)} = '
           f'{len(GRID_VOXEL_SIZE) * len(GRID_OBB_MIN_POINTS)} combinaciones')
    print(f'  Modo: streaming sin cache (memory-friendly)')
    print()

    # Crear UNA pipeline; cluster_voxel_size se actualiza on-the-fly por iteración.
    # Patchwork++ no depende de cluster_voxel_size así que no hace falta reinit.
    base_cfg = get_kitti_config(curb=True, dbscan=True, verbose=False)
    # CRÍTICO: cluster_min_pts al mínimo para que obb_min_points sea la única
    # cota efectiva en el sweep.
    base_cfg.cluster_min_pts = 2
    pipe = LidarPipelineSuite(base_cfg)

    # results[(vox, omp)] = acumulador
    results = {(vox, omp): new_acc()
                for vox in GRID_VOXEL_SIZE for omp in GRID_OBB_MIN_POINTS}

    t_global = time.time()
    for vox in GRID_VOXEL_SIZE:
        pipe.config.cluster_voxel_size = vox
        pipe.config.cluster_eps = (3 ** 0.5) * vox

        t_vox = time.time()
        n_processed = 0
        for fid in frames:
            try:
                pts = seq.get_scan(fid)
            except FileNotFoundError:
                continue
            gt_all = seq.get_bboxes_velo(fid)
            gt = [g for g in gt_all
                   if np.linalg.norm(g['center'][:2]) <= args.max_range]
            if not gt:
                continue

            # Stage 1-3 una sola vez por frame
            r = pipe.stage3_complete(pts)
            cluster_labels = r.get('cluster_labels',
                                    np.full(len(pts), -1, dtype=np.int32))
            obs_mask = r.get('obs_mask', np.zeros(len(pts), dtype=bool))
            stage3_result = {'cluster_labels': cluster_labels,
                              'obs_mask': obs_mask}

            gt_dyn = [g for g in gt if g['name'] in DYNAMIC_CLASSES]
            gt_stat = [g for g in gt if g['name'] not in DYNAMIC_CLASSES]

            # Para cada obb_min_points, reaplicar Stage 4 sobre los mismos labels
            for omp in GRID_OBB_MIN_POINTS:
                pipe.config.obb_min_points = omp
                t0 = time.time()
                obbs = pipe.stage4_extract_obbs(pts, stage3_result)
                t_s4 = time.time() - t0

                acc = results[(vox, omp)]
                acc['n_obbs'] += len(obbs)
                acc['n_frames'] += 1
                acc['t_stage4'] += t_s4

                if gt_dyn:
                    res = evaluate_obbs(obbs, gt_dyn)
                    for k, v in res.items():
                        acc['dyn'][k] += v
                if gt_stat:
                    res = evaluate_obbs(obbs, gt_stat)
                    for k, v in res.items():
                        acc['stat'][k] += v

            n_processed += 1
            if n_processed % 100 == 0:
                elapsed = time.time() - t_vox
                avg = elapsed / n_processed
                eta = avg * (len(frames) - n_processed)
                print(f'    [{n_processed}/{len(frames)}] '
                       f'{elapsed:.0f}s elapsed, ETA {eta:.0f}s')

        t_vox_total = time.time() - t_vox
        print(f'  voxel_size={vox:.2f}: {n_processed} frames procesados '
               f'en {t_vox_total:.0f}s ({t_vox_total/max(n_processed,1):.2f}s/frame)')

    print()
    print(f'Sweep total completado en {(time.time()-t_global)/60:.1f} min')
    print()

    # ===========================================================
    # Reporte
    # ===========================================================
    def rec(tp, fn):
        return 100.0 * tp / max(tp + fn, 1)

    metrics_dyn = [
        ('Recall @ IoU 3D 0.25', ('dyn', 'tp_iou0.25', 'fn_iou0.25')),
        ('Recall @ IoU 3D 0.5',  ('dyn', 'tp_iou0.5',  'fn_iou0.5')),
        ('Recall @ BEV   0.25',  ('dyn', 'tp_bev0.25', 'fn_bev0.25')),
        ('Recall @ BEV   0.5',   ('dyn', 'tp_bev0.5',  'fn_bev0.5')),
        ('Recall by center',     ('dyn', 'tp_center',  'fn_center')),
    ]
    metrics_stat = [(n, ('stat',) + k[1:]) for n, k in metrics_dyn]

    print('=' * 95)
    print('RESULTADOS — DINÁMICOS (car, truck, person, rider, ...)')
    print('=' * 95)
    print(f"  {'voxel / omp':>12} ", end='')
    for omp in GRID_OBB_MIN_POINTS:
        print(f"{omp:>14}", end='')
    print()
    for metric_name, metric_key in metrics_dyn:
        print(f"\n  {metric_name}")
        for vox in GRID_VOXEL_SIZE:
            print(f"  {vox:>10.2f}   ", end='')
            for omp in GRID_OBB_MIN_POINTS:
                grp, kt, kf = metric_key
                acc = results[(vox, omp)]
                v = rec(acc[grp][kt], acc[grp][kf])
                print(f"{v:>10.2f} %  ", end='')
            print()

    print()
    print('=' * 95)
    print('RESULTADOS — ESTÁTICOS (building, pole, sign, ...)')
    print('=' * 95)
    print(f"  {'voxel / omp':>12} ", end='')
    for omp in GRID_OBB_MIN_POINTS:
        print(f"{omp:>14}", end='')
    print()
    for metric_name, metric_key in metrics_stat:
        print(f"\n  {metric_name}")
        for vox in GRID_VOXEL_SIZE:
            print(f"  {vox:>10.2f}   ", end='')
            for omp in GRID_OBB_MIN_POINTS:
                grp, kt, kf = metric_key
                acc = results[(vox, omp)]
                v = rec(acc[grp][kt], acc[grp][kf])
                print(f"{v:>10.2f} %  ", end='')
            print()

    print()
    print('=' * 95)
    print('CONTEO DE OBBs y LATENCIA STAGE 4')
    print('=' * 95)
    print(f"  {'voxel / omp':>12} ", end='')
    for omp in GRID_OBB_MIN_POINTS:
        print(f"{omp:>14}", end='')
    print()
    print(f"\n  OBBs por frame")
    for vox in GRID_VOXEL_SIZE:
        print(f"  {vox:>10.2f}   ", end='')
        for omp in GRID_OBB_MIN_POINTS:
            acc = results[(vox, omp)]
            v = acc['n_obbs'] / max(acc['n_frames'], 1)
            print(f"{v:>12.1f}  ", end='')
        print()
    print(f"\n  Latencia Stage 4 (ms/frame)")
    for vox in GRID_VOXEL_SIZE:
        print(f"  {vox:>10.2f}   ", end='')
        for omp in GRID_OBB_MIN_POINTS:
            acc = results[(vox, omp)]
            v = 1000 * acc['t_stage4'] / max(acc['n_frames'], 1)
            print(f"{v:>12.2f}  ", end='')
        print()

    # ===========================================================
    # Detección de óptimos
    # ===========================================================
    print()
    print('=' * 95)
    print('ANÁLISIS — Combinaciones óptimas (dinámicos)')
    print('=' * 95)
    def metric_dyn(acc, kt, kf):
        return rec(acc['dyn'][kt], acc['dyn'][kf])

    for label, (kt, kf) in [
        ('Recall @ IoU 3D 0.25', ('tp_iou0.25', 'fn_iou0.25')),
        ('Recall @ IoU 3D 0.5',  ('tp_iou0.5',  'fn_iou0.5')),
        ('Recall @ BEV   0.25',  ('tp_bev0.25', 'fn_bev0.25')),
        ('Recall @ BEV   0.5',   ('tp_bev0.5',  'fn_bev0.5')),
        ('Recall by center',     ('tp_center',  'fn_center')),
    ]:
        best = max(results.items(),
                    key=lambda kv: metric_dyn(kv[1], kt, kf))
        v = metric_dyn(best[1], kt, kf)
        print(f"  Mejor {label}:  (voxel={best[0][0]}, omp={best[0][1]}) → {v:.2f}%")

    print()
    print(f"  Configuración actual (voxel=0.45, omp=10):")
    actual = results[(0.45, 10)]
    for label, (kt, kf) in [
        ('IoU 3D 0.25', ('tp_iou0.25', 'fn_iou0.25')),
        ('IoU 3D 0.5',  ('tp_iou0.5',  'fn_iou0.5')),
        ('BEV    0.25', ('tp_bev0.25', 'fn_bev0.25')),
        ('BEV    0.5',  ('tp_bev0.5',  'fn_bev0.5')),
        ('center',      ('tp_center',  'fn_center')),
    ]:
        print(f"    Recall @ {label} dyn: {metric_dyn(actual, kt, kf):.2f}%")


if __name__ == "__main__":
    main()
