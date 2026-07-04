#!/usr/bin/env python3
"""
Grid search de los hiperparámetros estructurales del detector de bordillos.

Propósito:
  Optimizar los cuatro hiperparámetros algorítmicos del detector de bordillos
  (separación entre anillos, número mínimo de puntos consecutivos, ángulo máximo
  de la normal y vecinos para el cálculo de la normal). A diferencia de los
  umbrales de altura, estos no son constantes físicas y se ajustan por datos.

Protocolo SemanticKITTI:
  TRAIN (00-07, 09-10) para seleccionar la mejor combinación; VAL (08) solo para
  reportar su rendimiento.

Grid:
  curb_ring_gap         ∈ {1, 2, 3, 4}
  curb_min_consecutive  ∈ {2, 3}
  curb_normal_angle_max ∈ {45, 55, 65}°
  curb_normal_k         ∈ {10, 20}

Los umbrales de altura se mantienen fijos (ajustables vía --hmin / --hmax).

Produce:
  Tabla de métricas de bordillo por combinación y rankings de las mejores.

Uso:
    python3 tests/grid_search/test_curb_hyperparams_grid.py --stride 5
    python3 tests/grid_search/test_curb_hyperparams_grid.py --stride 1 --hmin 0.05 --hmax 0.20
"""
import argparse
import functools
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
print = functools.partial(print, flush=True)

from lidar_pipeline_suite import LidarPipelineSuite
from pipeline_params import get_kitti_config
from data_paths import (get_scan_file, get_label_file, get_velodyne_dir,
                         get_labels_dir, OBSTACLE_LABELS, IGNORE_LABELS,
                         CURB_LABEL)

TRAIN_SEQS = ['00', '01', '02', '03', '04', '05', '06', '07', '09', '10']
VAL_SEQS   = ['08']

GRID = {
    'ring_gap':      [1, 2, 3, 4],
    'min_consec':    [2, 3],
    'normal_angle':  [45.0, 55.0, 65.0],
    'normal_k':      [10, 20],
}


def discover_scan_ids(seq, stride):
    lab_dir = get_labels_dir(seq, use_curb=True)
    vel_dir = get_velodyne_dir(seq)
    if not lab_dir.exists() or not vel_dir.exists():
        return []
    return [int(f.stem) for f in sorted(lab_dir.glob('*.label'))[::stride]
             if (vel_dir / f'{int(f.stem):06d}.bin').exists()]


def precompute_stage1(seqs, stride, label_split):
    cfg = get_kitti_config()
    cfg.enable_curb_detection = False
    cfg.verbose = False
    pipe = LidarPipelineSuite(cfg)

    cached = []
    t0 = time.time()
    for seq in seqs:
        for sid in discover_scan_ids(seq, stride):
            pts = np.fromfile(str(get_scan_file(seq, sid)),
                                dtype=np.float32).reshape(-1, 4)[:, :3]
            lbl = np.fromfile(str(get_label_file(seq, sid, use_curb=True)),
                                dtype=np.uint32) & 0xFFFF
            s1 = pipe.stage1_complete(pts)
            N = len(pts)
            base_obs = np.zeros(N, dtype=bool)
            base_obs[s1['nonground_indices']] = True
            cached.append({
                'pts': pts,
                'gt_obs':  np.isin(lbl, OBSTACLE_LABELS),
                'gt_curb': lbl == CURB_LABEL,
                'valid':   ~np.isin(lbl, IGNORE_LABELS),
                'base_obs': base_obs,
                'ground_mask': ~base_obs,
            })
    print(f'  {label_split}: {len(cached)} frames cacheados en {time.time()-t0:.1f}s')
    return cached, pipe


def eval_combo(pipe, cached, hmin, hmax,
                ring_gap, min_consec, normal_angle, normal_k):
    pipe.config.enable_curb_detection = True
    pipe.config.curb_height_min = hmin
    pipe.config.curb_height_max = hmax
    pipe.config.curb_ring_gap = ring_gap
    pipe.config.curb_min_consecutive = min_consec
    pipe.config.curb_normal_angle_max = normal_angle
    pipe.config.curb_normal_k = normal_k

    tp = fp = fn = 0
    tp_curb = fp_curb = fn_curb = 0
    for d in cached:
        curb_mask = pipe.detect_curbs(d['pts'], d['ground_mask'])
        obs_mask = d['base_obs'] | curb_mask
        v = d['valid']
        gt_v = d['gt_obs'] & v
        pred_v = obs_mask & v
        tp += int((gt_v & pred_v).sum())
        fp += int((~gt_v & pred_v).sum())
        fn += int((gt_v & ~pred_v).sum())
        gc_v = d['gt_curb'] & v
        cm_v = curb_mask & v
        tp_curb += int((cm_v & gc_v).sum())
        fp_curb += int((cm_v & ~gc_v).sum())
        fn_curb += int((~cm_v & gc_v).sum())

    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f1 = 2 * p * r / max(p + r, 1e-9)
    pc = tp_curb / max(tp_curb + fp_curb, 1)
    rc = tp_curb / max(tp_curb + fn_curb, 1)
    fc = 2 * pc * rc / max(pc + rc, 1e-9)
    iou_c = tp_curb / max(tp_curb + fp_curb + fn_curb, 1)
    return {'f1_obs': f1*100, 'p_obs': p*100, 'r_obs': r*100,
             'curb_p': pc*100, 'curb_r': rc*100,
             'curb_f1': fc*100, 'curb_iou': iou_c*100}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stride', type=int, default=5)
    ap.add_argument('--hmin', type=float, default=0.05)
    ap.add_argument('--hmax', type=float, default=0.30)
    args = ap.parse_args()

    n_combos = (len(GRID['ring_gap']) * len(GRID['min_consec'])
                * len(GRID['normal_angle']) * len(GRID['normal_k']))

    print('=' * 110)
    print('TEST B — Grid de hiperparámetros del detector de bordillos')
    print('=' * 110)
    print(f'  Train: {TRAIN_SEQS}')
    print(f'  Val:   {VAL_SEQS}')
    print(f'  Stride: {args.stride}')
    print(f'  Grid: {n_combos} combos')
    print(f'    ring_gap        ∈ {GRID["ring_gap"]}')
    print(f'    min_consecutive ∈ {GRID["min_consec"]}')
    print(f'    normal_angle    ∈ {GRID["normal_angle"]}°')
    print(f'    normal_k        ∈ {GRID["normal_k"]}')
    print(f'  Constantes físicas fijadas: hmin={args.hmin}, hmax={args.hmax}')
    print()

    print('Precomputando Stage 1 (PW++ + WR) en TRAIN...')
    train_cached, pipe = precompute_stage1(TRAIN_SEQS, args.stride, 'TRAIN')
    print('Precomputando Stage 1 en VAL...')
    val_cached, _ = precompute_stage1(VAL_SEQS, args.stride, 'VAL')
    print()

    # ============================================================
    # Grid en TRAIN
    # ============================================================
    print('=' * 110)
    print(f'GRID EN TRAIN ({n_combos} combos)')
    print('=' * 110)

    results = {}
    t0 = time.time()
    combos = list(product(GRID['ring_gap'], GRID['min_consec'],
                            GRID['normal_angle'], GRID['normal_k']))

    for i, (rg, mc, na, nk) in enumerate(combos):
        m_train = eval_combo(pipe, train_cached, args.hmin, args.hmax,
                                rg, mc, na, nk)
        m_val   = eval_combo(pipe, val_cached, args.hmin, args.hmax,
                                rg, mc, na, nk)
        results[(rg, mc, na, nk)] = (m_train, m_val)
        if (i + 1) % 8 == 0:
            elapsed = time.time() - t0
            eta = elapsed / (i + 1) * (n_combos - i - 1)
            print(f'  [{i+1}/{n_combos}] {elapsed:.0f}s elapsed, ETA {eta:.0f}s')

    elapsed = time.time() - t0
    print(f'\n  Total: {elapsed/60:.1f} min ({elapsed/n_combos:.1f}s/combo)')

    # ============================================================
    # Selección (TRAIN), reporte (VAL)
    # ============================================================
    def report_ranking(title, key):
        sorted_r = sorted(results.items(), key=lambda kv: kv[1][0][key], reverse=True)
        print()
        print('=' * 130)
        print(title)
        print('=' * 130)
        print(f"  {'#':>3} {'gap':>4} {'cons':>5} {'ang':>5} {'k':>3} | "
               f"{'TRAIN CurbF1':>13} {'TRAIN CurbIoU':>14} {'TRAIN CurbR':>13} "
               f"{'TRAIN CurbP':>13} | "
               f"{'VAL CurbF1':>11} {'VAL CurbIoU':>12} {'VAL CurbR':>11} "
               f"{'VAL CurbP':>11}")
        print('  ' + '-' * 130)
        for i, ((rg, mc, na, nk), (mt, mv)) in enumerate(sorted_r[:10]):
            marker = ' ←' if i == 0 else ''
            print(f"  {i+1:>3} {rg:>4} {mc:>5} {na:>5.0f} {nk:>3} | "
                   f"{mt['curb_f1']:>12.2f}% {mt['curb_iou']:>13.2f}% "
                   f"{mt['curb_r']:>12.2f}% {mt['curb_p']:>12.2f}% | "
                   f"{mv['curb_f1']:>10.2f}% {mv['curb_iou']:>11.2f}% "
                   f"{mv['curb_r']:>10.2f}% {mv['curb_p']:>10.2f}%{marker}")

    report_ranking('TOP-10 POR CurbF1 EN TRAIN (métrica primaria de selección)',
                    'curb_f1')
    report_ranking('TOP-10 POR CurbRecall EN TRAIN (validación cualitativa)',
                    'curb_r')

    print()
    print('Defaults actuales (gap=3, cons=2, ang=55, k=10):')
    if (3, 2, 55.0, 10) in results:
        mt, mv = results[(3, 2, 55.0, 10)]
        print(f"  TRAIN: CurbF1={mt['curb_f1']:.2f}%  CurbIoU={mt['curb_iou']:.2f}%  "
               f"CurbR={mt['curb_r']:.2f}%  CurbP={mt['curb_p']:.2f}%  F1obs={mt['f1_obs']:.2f}%")
        print(f"  VAL:   CurbF1={mv['curb_f1']:.2f}%  CurbIoU={mv['curb_iou']:.2f}%  "
               f"CurbR={mv['curb_r']:.2f}%  CurbP={mv['curb_p']:.2f}%  F1obs={mv['f1_obs']:.2f}%")


if __name__ == '__main__':
    main()
