#!/usr/bin/env python3
"""
Verificación empírica de los umbrales físicos de altura del detector de bordillos.

Propósito:
  Los umbrales de altura mínima y máxima del bordillo son constantes físicas del
  entorno, justificadas por la normativa urbanística europea (bordillos típicos
  en el rango de pocos centímetros; alturas mayores corresponden a muros). Este
  script ejecuta un grid 2D sobre dichos umbrales para comprobar empíricamente
  que los valores documentados ofrecen un balance razonable entre recall de
  bordillos (no perder vados bajos) y precisión (no aceptar muros como bordillos).

Protocolo SemanticKITTI:
  TRAIN (seqs 00-07, 09-10) para seleccionar los mejores umbrales por F1 y recall
  de bordillos; VAL (seq 08) solo para reportar sus métricas.

Grid:
  curb_height_min ∈ {0.03, 0.05, 0.08} m
  curb_height_max ∈ {0.15, 0.20, 0.25, 0.30} m

Los hiperparámetros estructurales se fijan a sus valores por defecto.

Produce:
  Tabla de métricas de bordillo (precisión, recall, F1, IoU) por combinación y
  rankings de las mejores combinaciones.

Uso:
    python3 tests/grid_search/test_curb_height_thresholds.py --stride 5
    python3 tests/grid_search/test_curb_height_thresholds.py --stride 1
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

GRID_HMIN = [0.03, 0.05, 0.08]
GRID_HMAX = [0.15, 0.20, 0.25, 0.30]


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
        ids = discover_scan_ids(seq, stride)
        for sid in ids:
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


def eval_combo(pipe, cached, hmin, hmax):
    pipe.config.enable_curb_detection = True
    pipe.config.curb_height_min = hmin
    pipe.config.curb_height_max = hmax
    # Hiperparámetros estructurales fijados a defaults
    pipe.config.curb_ring_gap = 3
    pipe.config.curb_min_consecutive = 2
    pipe.config.curb_normal_angle_max = 55.0
    pipe.config.curb_normal_k = 10

    # Métricas globales (obs/ground) y específicas de curb
    tp = fp = fn = 0
    tp_curb = fp_curb = fn_curb = 0
    for d in cached:
        curb_mask = pipe.detect_curbs(d['pts'], d['ground_mask'])
        obs_mask = d['base_obs'] | curb_mask
        v = d['valid']
        # Global obs/ground
        gt_v = d['gt_obs'] & v
        pred_v = obs_mask & v
        tp += int((gt_v & pred_v).sum())
        fp += int((~gt_v & pred_v).sum())
        fn += int((gt_v & ~pred_v).sum())
        # Específicas de curb (curb_mask vs gt_curb)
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
             'curb_f1': fc*100, 'curb_iou': iou_c*100,
             'tp_curb': tp_curb, 'n_gt_curb': tp_curb + fn_curb}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stride', type=int, default=5)
    args = ap.parse_args()

    print('=' * 100)
    print('TEST A — Verificación de umbrales físicos (curb_height_min × curb_height_max)')
    print('=' * 100)
    print(f'  Train: {TRAIN_SEQS}')
    print(f'  Val:   {VAL_SEQS}')
    print(f'  Stride: {args.stride}')
    print(f'  Grid: {len(GRID_HMIN)} × {len(GRID_HMAX)} = {len(GRID_HMIN)*len(GRID_HMAX)} combos')
    print(f'  Defaults fijados: ring_gap=3, min_consecutive=2, normal_angle_max=55, normal_k=10')
    print()

    print('Precomputando Stage 1 (PW++ + WR) en TRAIN...')
    train_cached, pipe = precompute_stage1(TRAIN_SEQS, args.stride, 'TRAIN')
    print('Precomputando Stage 1 en VAL...')
    val_cached, _ = precompute_stage1(VAL_SEQS, args.stride, 'VAL')
    print()

    # ============================================================
    # Grid en TRAIN+VAL
    # ============================================================
    print('=' * 110)
    print('RESULTADOS POR COMBO (TRAIN para selección, VAL solo se reporta)')
    print('=' * 110)
    print(f"  {'hmin':>6} {'hmax':>6} | "
           f"{'CurbP':>7} {'CurbR':>7} {'CurbF1':>7} {'CurbIoU':>8} {'F1obs':>7}  (TRAIN)")
    print('  ' + '-' * 78)

    results = {}
    t0 = time.time()
    for hmin, hmax in product(GRID_HMIN, GRID_HMAX):
        m_train = eval_combo(pipe, train_cached, hmin, hmax)
        m_val   = eval_combo(pipe, val_cached, hmin, hmax)
        results[(hmin, hmax)] = (m_train, m_val)
        print(f"  {hmin:>6.2f} {hmax:>6.2f} | "
               f"{m_train['curb_p']:>6.2f}% {m_train['curb_r']:>6.2f}% "
               f"{m_train['curb_f1']:>6.2f}% {m_train['curb_iou']:>7.2f}% "
               f"{m_train['f1_obs']:>6.2f}%")
    elapsed = time.time() - t0
    print(f'\n  ({elapsed:.0f}s, {elapsed/(len(GRID_HMIN)*len(GRID_HMAX)):.1f}s/combo)')

    # ============================================================
    # Rankings (selección por TRAIN, reporte en VAL)
    # ============================================================
    def report_ranking(title, key, secondary_key):
        sorted_r = sorted(results.items(), key=lambda kv: kv[1][0][key], reverse=True)
        print()
        print('=' * 110)
        print(title)
        print('=' * 110)
        print(f"  {'#':>3} {'hmin':>6} {'hmax':>6} | "
               f"{'TRAIN CurbF1':>13} {'TRAIN CurbIoU':>14} {'TRAIN CurbR':>13} "
               f"{'TRAIN CurbP':>13} | "
               f"{'VAL CurbF1':>11} {'VAL CurbIoU':>12} {'VAL CurbR':>11} "
               f"{'VAL CurbP':>11}")
        print('  ' + '-' * 130)
        for i, ((hmin, hmax), (mt, mv)) in enumerate(sorted_r[:5]):
            marker = ' ←' if i == 0 else ''
            print(f"  {i+1:>3} {hmin:>6.2f} {hmax:>6.2f} | "
                   f"{mt['curb_f1']:>12.2f}% {mt['curb_iou']:>13.2f}% "
                   f"{mt['curb_r']:>12.2f}% {mt['curb_p']:>12.2f}% | "
                   f"{mv['curb_f1']:>10.2f}% {mv['curb_iou']:>11.2f}% "
                   f"{mv['curb_r']:>10.2f}% {mv['curb_p']:>10.2f}%{marker}")

    report_ranking('TOP-5 POR CurbF1 EN TRAIN (métrica primaria de selección)',
                    'curb_f1', 'curb_iou')
    report_ranking('TOP-5 POR CurbRecall EN TRAIN (validación cualitativa)',
                    'curb_r', 'curb_f1')

    print()
    print('Defaults actuales (hmin=0.05, hmax=0.30):')
    if (0.05, 0.30) in results:
        mt, mv = results[(0.05, 0.30)]
        print(f"  TRAIN: CurbF1={mt['curb_f1']:.2f}%  CurbIoU={mt['curb_iou']:.2f}%  "
               f"CurbR={mt['curb_r']:.2f}%  CurbP={mt['curb_p']:.2f}%  F1obs={mt['f1_obs']:.2f}%")
        print(f"  VAL:   CurbF1={mv['curb_f1']:.2f}%  CurbIoU={mv['curb_iou']:.2f}%  "
               f"CurbR={mv['curb_r']:.2f}%  CurbP={mv['curb_p']:.2f}%  F1obs={mv['f1_obs']:.2f}%")


if __name__ == '__main__':
    main()
