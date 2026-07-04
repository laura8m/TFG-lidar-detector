#!/usr/bin/env python3
"""
Estudio del impacto del completado por simetría axial sobre el recall de las OBB.

Propósito:
  Medir cuánto recall de cajas orientadas recupera el espejado axial de vehículos
  frente a no aplicar ningún completado, evaluado contra el ground truth 3D real
  de KITTI-360.

Diseño:
  - Para cada frame, las etapas previas a la extracción de OBB se ejecutan una
    sola vez y su resultado se comparte, de modo que la comparación es justa.
  - La extracción de OBB se ejecuta con tres configuraciones: sin completado y con
    completado en dos ajustes (estricto y permisivo).
  - Métricas por configuración:
      * Recall @ IoU 3D 0.25 / 0.5
      * Recall @ BEV  0.25 / 0.5
      * Recall por criterio de centro dentro de la OBB

Produce:
  Comparativa de recall (dinámicos y estáticos) y del coste computacional y
  porcentaje de clusters completados.

Uso:
    export KITTI360_DATASET=<ruta>/KITTI-360
    export PYTHONPATH=$PYTHONPATH:<ruta>/kitti360Scripts
    python3 -u tests/grid_search/test_symmetry_completion_impact.py --stride 10
"""
import argparse
import sys
import time
import warnings
import functools
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

print = functools.partial(print, flush=True)

from lidar_pipeline_suite import LidarPipelineSuite, HAS_CPP
from pipeline_params import get_kitti_config
from obb_metrics import match_obbs

sys.path.insert(0, str(Path(__file__).parent.parent / 'evaluation'))
from kitti360_loader import KITTI360Sequence


DYNAMIC_CLASSES = {
    'car', 'truck', 'bus', 'caravan', 'trailer', 'train',
    'motorcycle', 'bicycle', 'person', 'rider',
}


def match_center_in_obb(pred_obbs, gt_list, margin=0.5):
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
    res = {}
    for thr in [0.25, 0.5]:
        m3d = match_obbs(pred_obbs, gt_obbs, iou_threshold=thr,
                          exact=True, metric='3d')
        res[f'tp_iou{thr}'] = m3d['tp']
        res[f'fn_iou{thr}'] = m3d['fn']
        mbev = match_obbs(pred_obbs, gt_obbs, iou_threshold=thr,
                           metric='bev')
        res[f'tp_bev{thr}'] = mbev['tp']
        res[f'fn_bev{thr}'] = mbev['fn']
    res['tp_center'] = match_center_in_obb(pred_obbs, gt_obbs, margin=0.5)
    res['fn_center'] = len(gt_obbs) - res['tp_center']
    return res


def new_acc():
    keys = ['tp_iou0.25', 'fn_iou0.25', 'tp_iou0.5', 'fn_iou0.5',
            'tp_bev0.25', 'fn_bev0.25', 'tp_bev0.5', 'fn_bev0.5',
            'tp_center', 'fn_center']
    return {
        'dyn':  {k: 0 for k in keys},
        'stat': {k: 0 for k in keys},
        'n_obbs': 0,
        'n_completed': 0,         # clusters reflejados (sólo run ON)
        'n_eligible_clusters': 0, # clusters que cumplen obb_min_points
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

    # Tres configuraciones a comparar
    CONFIGS = [
        ('OFF',       {'enable': False}),
        ('ON_tight',  {'enable': True,  'max_width': 1.2, 'min_aspect': 1.8}),
        ('ON_loose',  {'enable': True,  'max_width': 1.5, 'min_aspect': 1.5}),
    ]

    print('=' * 95)
    print(f'ABLATION SYMMETRY COMPLETION — KITTI-360 {args.sequence}')
    print('=' * 95)
    print(f'  Frames: {len(frames)} (stride={args.stride})')
    print(f'  Config: voxel=0.45, omp=10 (defaults)')
    print(f'  Configuraciones evaluadas:')
    for name, params in CONFIGS:
        print(f'    {name:<10}: {params}')
    print(f'  HAS_CPP = {HAS_CPP}')
    print()

    # Una única instancia del pipeline. Stage 1-3 corre una vez por frame.
    cfg = get_kitti_config(curb=True, dbscan=True, verbose=False)
    pipe = LidarPipelineSuite(cfg)

    accs = {name: new_acc() for name, _ in CONFIGS}

    t_start = time.time()
    for i, fid in enumerate(frames):
        try:
            pts = seq.get_scan(fid)
        except FileNotFoundError:
            continue
        gt_all = seq.get_bboxes_velo(fid)
        gt = [g for g in gt_all
              if np.linalg.norm(g['center'][:2]) <= args.max_range]
        if not gt:
            continue

        # Stage 1-3 una sola vez (resultado compartido)
        r = pipe.stage3_complete(pts)
        cluster_labels = r.get('cluster_labels',
                                np.full(len(pts), -1, dtype=np.int32))
        obs_mask = r.get('obs_mask', np.zeros(len(pts), dtype=bool))
        s3 = {'cluster_labels': cluster_labels, 'obs_mask': obs_mask}

        gt_dyn = [g for g in gt if g['name'] in DYNAMIC_CLASSES]
        gt_stat = [g for g in gt if g['name'] not in DYNAMIC_CLASSES]

        for name, params in CONFIGS:
            pipe.config.enable_symmetry_completion = params['enable']
            if 'max_width' in params:
                pipe.config.sym_max_width = params['max_width']
            if 'min_aspect' in params:
                pipe.config.sym_min_aspect_ratio = params['min_aspect']

            t0 = time.time()
            obbs = pipe.stage4_extract_obbs(pts, s3)
            acc = accs[name]
            acc['t_stage4'] += time.time() - t0
            acc['n_obbs'] += len(obbs)
            acc['n_completed'] += getattr(pipe, '_last_n_completed', 0)
            acc['n_eligible_clusters'] += getattr(pipe, '_last_n_eligible_clusters', 0)
            acc['n_frames'] += 1
            if gt_dyn:
                for k, v in evaluate_obbs(obbs, gt_dyn).items():
                    acc['dyn'][k] += v
            if gt_stat:
                for k, v in evaluate_obbs(obbs, gt_stat).items():
                    acc['stat'][k] += v

        if (i + 1) % 100 == 0:
            elapsed = time.time() - t_start
            eta = elapsed / (i + 1) * (len(frames) - i - 1)
            print(f'  [{i+1}/{len(frames)}] {elapsed:.0f}s elapsed, ETA {eta:.0f}s')

    print(f'\nTotal: {(time.time()-t_start)/60:.1f} min, '
          f'{accs["OFF"]["n_frames"]} frames con GT en rango')
    print()

    # ===========================================================
    # Reporte comparativo
    # ===========================================================
    def rec(tp, fn):
        return 100.0 * tp / max(tp + fn, 1)

    def print_metric(label, grp, kt, kf):
        v_off = rec(accs['OFF'][grp][kt], accs['OFF'][grp][kf])
        v_t = rec(accs['ON_tight'][grp][kt], accs['ON_tight'][grp][kf])
        v_l = rec(accs['ON_loose'][grp][kt], accs['ON_loose'][grp][kf])
        dt = v_t - v_off
        dl = v_l - v_off
        m_t = ' ✅' if dt >= 2 else (' ⚠' if dt >= 0.5 else '')
        m_l = ' ✅' if dl >= 2 else (' ⚠' if dl >= 0.5 else '')
        print(f"    {label:<22}  {v_off:>6.2f}%   "
              f"{v_t:>6.2f}% (Δ{dt:+5.2f}{m_t})   "
              f"{v_l:>6.2f}% (Δ{dl:+5.2f}{m_l})")

    print('=' * 95)
    print('COMPARATIVA — DINÁMICOS (car, truck, person, rider, ...)')
    print('=' * 95)
    print(f"    {'Métrica':<22}  {'OFF':>7}   {'ON_tight':>20}   {'ON_loose':>20}")
    print(f"    {'-'*22}  {'-'*7}   {'-'*20}   {'-'*20}")
    print_metric('Recall @ IoU 3D 0.25', 'dyn', 'tp_iou0.25', 'fn_iou0.25')
    print_metric('Recall @ IoU 3D 0.5',  'dyn', 'tp_iou0.5',  'fn_iou0.5')
    print_metric('Recall @ BEV   0.25',  'dyn', 'tp_bev0.25', 'fn_bev0.25')
    print_metric('Recall @ BEV   0.5',   'dyn', 'tp_bev0.5',  'fn_bev0.5')
    print_metric('Recall by center',     'dyn', 'tp_center',  'fn_center')

    print()
    print('=' * 95)
    print('COMPARATIVA — ESTÁTICOS (building, pole, sign, ...)')
    print('=' * 95)
    print(f"    {'Métrica':<22}  {'OFF':>7}   {'ON_tight':>20}   {'ON_loose':>20}")
    print(f"    {'-'*22}  {'-'*7}   {'-'*20}   {'-'*20}")
    print_metric('Recall @ IoU 3D 0.25', 'stat', 'tp_iou0.25', 'fn_iou0.25')
    print_metric('Recall @ IoU 3D 0.5',  'stat', 'tp_iou0.5',  'fn_iou0.5')
    print_metric('Recall @ BEV   0.25',  'stat', 'tp_bev0.25', 'fn_bev0.25')
    print_metric('Recall @ BEV   0.5',   'stat', 'tp_bev0.5',  'fn_bev0.5')
    print_metric('Recall by center',     'stat', 'tp_center',  'fn_center')

    print()
    print('=' * 95)
    print('IMPACTO COMPUTACIONAL Y % DE CLUSTERS COMPLETADOS')
    print('=' * 95)
    n_f = max(accs['OFF']['n_frames'], 1)
    print(f"  {'Config':<10} {'Lat S4 (ms)':>12} {'Δ vs OFF':>10} "
           f"{'OBBs/f':>8} {'Compl/f':>8} {'% compl':>10}")
    lat_off = 1000 * accs['OFF']['t_stage4'] / n_f
    for name, _ in CONFIGS:
        acc = accs[name]
        lat = 1000 * acc['t_stage4'] / n_f
        nobb = acc['n_obbs'] / n_f
        ncpl = acc['n_completed'] / n_f
        pct = 100.0 * acc['n_completed'] / max(acc['n_eligible_clusters'], 1)
        delta = lat - lat_off
        print(f"  {name:<10} {lat:>12.2f} {delta:>+9.2f}  "
               f"{nobb:>8.1f} {ncpl:>8.1f} {pct:>9.1f}%")

    # ===========================================================
    # Veredicto
    # ===========================================================
    print()
    print('=' * 95)
    print('VEREDICTO')
    print('=' * 95)
    iou_off = rec(accs['OFF']['dyn']['tp_iou0.25'], accs['OFF']['dyn']['fn_iou0.25'])
    bev_off = rec(accs['OFF']['dyn']['tp_bev0.25'], accs['OFF']['dyn']['fn_bev0.25'])
    for name in ['ON_tight', 'ON_loose']:
        iou = rec(accs[name]['dyn']['tp_iou0.25'], accs[name]['dyn']['fn_iou0.25'])
        bev = rec(accs[name]['dyn']['tp_bev0.25'], accs[name]['dyn']['fn_bev0.25'])
        di, db = iou - iou_off, bev - bev_off
        if di >= 5 or db >= 5:
            tag = '✅ MEJORA SIGNIFICATIVA'
        elif di >= 2 or db >= 2:
            tag = '⚠  Modesta'
        else:
            tag = '❌ Insuficiente'
        print(f"  {name:<10}: ΔIoU3D 0.25 = {di:+.2f} pp | "
               f"ΔBEV 0.25 = {db:+.2f} pp  → {tag}")


if __name__ == "__main__":
    main()
