#!/usr/bin/env python3
"""
Ablation específica de la contribución de cada stage al recall de bordillos.

Tres configs lado a lado sobre los mismos frames de SemanticKITTI val (seq 08
con labels 3D-Curb mapeados, CURB_LABEL=3):

  A) PW++ vanilla              → cuántos bordillos ya clasifica PW++ como obstáculo
  B) PW++ + Wall Rejection     → cuántos bordillos rescata WR
  C) PW++ + WR + Curb Detector → cuántos bordillos detecta el pipeline completo

De ahí se derivan las contribuciones incrementales:
  Δ_WR    = B − A   (bordillos rescatados específicamente por WR)
  Δ_Curb  = C − B   (bordillos rescatados específicamente por Stage 2)
  Total   = C       (bordillos efectivamente disponibles para el planificador)

Métricas reportadas (todas sobre puntos válidos):

  CURB-específicas:
    - CurbRecall (pipeline) = TP_curb_obs / N_GT_curb     [todas configs]
    - CurbRecall (detector) = TP_curb_mask / N_GT_curb    [solo config C]
    - CurbPrecision (detector) = TP_curb_mask / N_pred_curb_mask  [solo config C]

  CONTEXTO (precision/recall globales obs/ground):
    - F1 obs/ground, Obs P, Obs R, Obs IoU   [todas configs]
    - Obstacle Leak % (FN obs / N_GT_obs)    [todas configs]

  Por banda de distancia: CurbRecall (pipeline) + F1 obs/ground por config.

Uso:
    python3 tests/evaluation/test_kitti_curb_ablation_by_stage.py --seq 08 --stride 1
"""

import argparse
import functools
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
print = functools.partial(print, flush=True)

from lidar_pipeline_suite import LidarPipelineSuite
from pipeline_params import get_kitti_config
from data_paths import (get_scan_file, get_label_file, get_velodyne_dir,
                         get_labels_dir, OBSTACLE_LABELS, GROUND_LABELS,
                         IGNORE_LABELS, CURB_LABEL)

DISTANCE_BANDS = [
    (0, 10, '0-10 m'),
    (10, 20, '10-20 m'),
    (20, 30, '20-30 m'),
    (30, 40, '30-40 m'),
    (40, 60, '40-60 m'),
    (60, 80, '60-80 m'),
]

# Mapeo de label-id → nombre legible para análisis de FPs por clase ground GT
GROUND_LABEL_NAMES = {
    40: 'road',
    44: 'parking',
    48: 'sidewalk',
    49: 'other-ground',
    60: 'lane-marking',
    72: 'terrain',
}


def discover_scan_ids(seq, stride):
    lab_dir = get_labels_dir(seq, use_curb=True)
    vel_dir = get_velodyne_dir(seq)
    if not lab_dir.exists() or not vel_dir.exists():
        return []
    return [int(f.stem) for f in sorted(lab_dir.glob('*.label'))[::stride]
             if (vel_dir / f'{int(f.stem):06d}.bin').exists()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', type=str, default='08')
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--curb_max_range', type=float, default=None,
                    help='Override de curb_max_range (m). Si no se especifica, '
                         'usa el default del config (15m KITTI).')
    args = ap.parse_args()

    print('=' * 110)
    print(f'ABLATION CURB POR STAGE + ANÁLISIS POR DISTANCIA — KITTI seq {args.seq}, stride {args.stride}')
    print('=' * 110)

    scan_ids = discover_scan_ids(args.seq, args.stride)
    print(f'  Frames a procesar: {len(scan_ids)}')

    # ============================================================
    # Tres configuraciones
    # ============================================================
    cfg_A = get_kitti_config()
    cfg_A.enable_hybrid_wall_rejection = False
    cfg_A.enable_curb_detection = False
    cfg_A.verbose = False

    cfg_B = get_kitti_config()
    cfg_B.enable_hybrid_wall_rejection = True
    cfg_B.enable_curb_detection = False
    cfg_B.verbose = False

    cfg_C = get_kitti_config(curb=True)
    cfg_C.enable_hybrid_wall_rejection = True
    cfg_C.enable_curb_detection = True
    cfg_C.verbose = False
    if args.curb_max_range is not None:
        cfg_C.curb_max_range = args.curb_max_range
        print(f'  [override] curb_max_range = {args.curb_max_range} m')
    else:
        print(f'  curb_max_range = {cfg_C.curb_max_range} m (default config)')

    CONFIGS = [
        ('A) PW++ vanilla',          cfg_A),
        ('B) PW++ + WR',             cfg_B),
        ('C) PW++ + WR + Curb',      cfg_C),
    ]

    pipelines = {name: LidarPipelineSuite(cfg) for name, cfg in CONFIGS}

    # ============================================================
    # Acumuladores
    # ============================================================
    # Global por config:
    #   curb: tp_obs, tp_curb_mask, n_pred_curb_mask, n_gt_curb
    #   obs:  tp, fp, fn, tn (matriz confusión binaria obstáculo/ground)
    accums = {name: {
        'tp_curb_obs': 0, 'tp_curb_mask': 0,
        'n_pred_curb_mask': 0, 'n_gt_curb': 0,
        'tp_obs': 0, 'fp_obs': 0, 'fn_obs': 0, 'tn_obs': 0,
    } for name, _ in CONFIGS}

    # FPs por clase ground GT (qué clases se sobre-clasifican como obstáculo)
    fp_by_class = {name: {lbl: 0 for lbl in GROUND_LABEL_NAMES}
                    for name, _ in CONFIGS}

    # Por banda de distancia: per config, per band
    accums_dist = {name: {b[2]: {
        'tp_curb_obs': 0, 'tp_curb_mask': 0,
        'n_pred_curb_mask': 0, 'n_gt_curb': 0,
        'tp_obs': 0, 'fp_obs': 0, 'fn_obs': 0,
    } for b in DISTANCE_BANDS} for name, _ in CONFIGS}

    t_start = time.time()
    for i, sid in enumerate(scan_ids):
        pts = np.fromfile(str(get_scan_file(args.seq, sid)),
                            dtype=np.float32).reshape(-1, 4)[:, :3]
        lbl = np.fromfile(str(get_label_file(args.seq, sid, use_curb=True)),
                            dtype=np.uint32) & 0xFFFF
        valid = ~np.isin(lbl, IGNORE_LABELS)
        gt_curb = (lbl == CURB_LABEL) & valid
        gt_obs = np.isin(lbl, OBSTACLE_LABELS) & valid
        if not valid.any():
            continue

        d_xy = np.sqrt(pts[:, 0] ** 2 + pts[:, 1] ** 2)

        for name, pipe in pipelines.items():
            r = pipe.stage2_complete(pts)
            obs_mask = r['obs_mask']
            curb_mask = r.get('curb_mask', np.zeros(len(pts), dtype=bool))

            obs_v = obs_mask & valid
            curb_v = curb_mask & valid

            # Global curb
            accums[name]['tp_curb_obs'] += int(np.sum(gt_curb & obs_v))
            accums[name]['tp_curb_mask'] += int(np.sum(gt_curb & curb_v))
            accums[name]['n_pred_curb_mask'] += int(curb_v.sum())
            accums[name]['n_gt_curb'] += int(gt_curb.sum())

            # Global obs/ground (matriz confusión binaria)
            accums[name]['tp_obs'] += int(np.sum(gt_obs & obs_v))
            accums[name]['fp_obs'] += int(np.sum(~gt_obs & valid & obs_v))
            accums[name]['fn_obs'] += int(np.sum(gt_obs & ~obs_v))
            accums[name]['tn_obs'] += int(np.sum(~gt_obs & valid & ~obs_v))

            # FP por clase ground GT (qué se sobre-clasifica como obstáculo)
            fp_mask = obs_v & ~gt_obs & valid
            for ground_lbl in GROUND_LABEL_NAMES:
                fp_by_class[name][ground_lbl] += int(np.sum(fp_mask & (lbl == ground_lbl)))

            # Por distancia: curb (pipeline + detector estricto) y obs (matriz binaria)
            for dmin, dmax, label in DISTANCE_BANDS:
                in_band = (d_xy >= dmin) & (d_xy < dmax)
                gt_curb_b = gt_curb & in_band
                gt_obs_b = gt_obs & in_band
                valid_b = valid & in_band
                # Curb pipeline (obs_mask)
                accums_dist[name][label]['tp_curb_obs'] += int(np.sum(gt_curb_b & obs_v))
                accums_dist[name][label]['n_gt_curb'] += int(gt_curb_b.sum())
                # Curb detector estricto (curb_mask)
                accums_dist[name][label]['tp_curb_mask'] += int(np.sum(gt_curb_b & curb_v))
                accums_dist[name][label]['n_pred_curb_mask'] += int((curb_v & in_band).sum())
                # Obs ground (binaria)
                accums_dist[name][label]['tp_obs'] += int(np.sum(gt_obs_b & obs_v))
                accums_dist[name][label]['fp_obs'] += int(np.sum(~gt_obs & valid_b & obs_v))
                accums_dist[name][label]['fn_obs'] += int(np.sum(gt_obs_b & ~obs_v))

        if (i + 1) % 200 == 0:
            elapsed = time.time() - t_start
            eta = elapsed / (i + 1) * (len(scan_ids) - i - 1)
            print(f'  [{i+1}/{len(scan_ids)}] {elapsed:.0f}s elapsed, ETA {eta:.0f}s')

    print(f'\nTotal: {(time.time()-t_start)/60:.1f} min')
    print()

    def safe_pct(num, den):
        return 100.0 * num / max(den, 1)

    # ============================================================
    # Reporte CURB GLOBAL
    # ============================================================
    print('=' * 110)
    print('CONTRIBUCIÓN POR STAGE — DETECCIÓN DE BORDILLOS (GLOBAL)')
    print('=' * 110)
    print(f"  {'Config':<26} {'TP_curb_obs':>12} {'TP_curb_mask':>13} {'N_GT_curb':>12} "
           f"{'CurbR_pipe':>12} {'CurbR_det':>11} {'CurbP_det':>11}")
    print('  ' + '-' * 100)
    for name, _ in CONFIGS:
        a = accums[name]
        cr_pipe = safe_pct(a['tp_curb_obs'], a['n_gt_curb'])
        cr_det = safe_pct(a['tp_curb_mask'], a['n_gt_curb'])
        cp_det = safe_pct(a['tp_curb_mask'], a['n_pred_curb_mask'])
        print(f"  {name:<26} {a['tp_curb_obs']:>12} {a['tp_curb_mask']:>13} {a['n_gt_curb']:>12} "
               f"{cr_pipe:>11.2f}% {cr_det:>10.2f}% {cp_det:>10.2f}%")

    # Contribuciones incrementales curb
    a_A, a_B, a_C = accums['A) PW++ vanilla'], accums['B) PW++ + WR'], accums['C) PW++ + WR + Curb']
    cr_A = safe_pct(a_A['tp_curb_obs'], a_A['n_gt_curb'])
    cr_B = safe_pct(a_B['tp_curb_obs'], a_B['n_gt_curb'])
    cr_C = safe_pct(a_C['tp_curb_obs'], a_C['n_gt_curb'])
    print()
    print(f"  PW++ aislado ya captura como obstáculo:    {a_A['tp_curb_obs']:>10} / {a_A['n_gt_curb']} = {cr_A:.2f}%")
    print(f"  Δ rescatado por Wall Rejection:            {a_B['tp_curb_obs']-a_A['tp_curb_obs']:>10} (+{cr_B-cr_A:.2f} pp)")
    print(f"  Δ rescatado adicional por Stage 2 (curb): {a_C['tp_curb_obs']-a_B['tp_curb_obs']:>10} (+{cr_C-cr_B:.2f} pp)")
    print(f"  Pipeline completo:                          {a_C['tp_curb_obs']:>10} / {a_C['n_gt_curb']} = {cr_C:.2f}%")

    # ============================================================
    # Reporte CONTEXTO global (F1 obs/ground + Obstacle Leak)
    # ============================================================
    print()
    print('=' * 110)
    print('CONTEXTO — Calidad binaria obstáculo/ground y Obstacle Leak (sobre todos los puntos válidos)')
    print('=' * 110)
    print(f"  {'Config':<26} {'F1 obs':>9} {'Obs P':>8} {'Obs R':>8} {'Obs IoU':>9} "
           f"{'Leak %':>9} {'FP_obs':>14} {'FN_obs':>14}")
    print('  ' + '-' * 110)
    for name, _ in CONFIGS:
        a = accums[name]
        p = safe_pct(a['tp_obs'], a['tp_obs'] + a['fp_obs'])
        r = safe_pct(a['tp_obs'], a['tp_obs'] + a['fn_obs'])
        f1 = 2 * p * r / max(p + r, 1e-9)
        iou = safe_pct(a['tp_obs'], a['tp_obs'] + a['fp_obs'] + a['fn_obs'])
        leak = safe_pct(a['fn_obs'], a['tp_obs'] + a['fn_obs'])
        print(f"  {name:<26} {f1:>8.2f}% {p:>7.2f}% {r:>7.2f}% {iou:>8.2f}% "
               f"{leak:>8.2f}% {a['fp_obs']:>14,} {a['fn_obs']:>14,}")

    # ============================================================
    # Reporte FPs POR CLASE GROUND GT
    # ============================================================
    print()
    print('=' * 110)
    print('ORIGEN DE LOS FPs DE OBSTÁCULO — distribución por clase ground GT')
    print('=' * 110)
    print(f"  ¿Qué clases ground se predicen erróneamente como obstáculo? Δ entre configs = aporte de cada stage")
    print()
    header = f"  {'Config':<26}"
    for cls_id in GROUND_LABEL_NAMES:
        header += f" {GROUND_LABEL_NAMES[cls_id]:>16}"
    header += f" {'Total FP':>14}"
    print(header)
    print('  ' + '-' * 130)
    for name, _ in CONFIGS:
        row = f"  {name:<26}"
        total = sum(fp_by_class[name].values())
        for cls_id in GROUND_LABEL_NAMES:
            n = fp_by_class[name][cls_id]
            pct = 100 * n / total if total > 0 else 0
            row += f" {n:>8,} ({pct:>4.1f}%)"
        row += f" {total:>14,}"
        print(row)

    print()
    print('  Δ FPs añadidos por Wall Rejection (B − A) por clase:')
    print(f"  {'clase':<20} {'Δ FPs absoluto':>16} {'% del Δ total':>16}")
    total_delta_wr = sum(fp_by_class['B) PW++ + WR'][c] - fp_by_class['A) PW++ vanilla'][c]
                          for c in GROUND_LABEL_NAMES)
    for cls_id in GROUND_LABEL_NAMES:
        d = fp_by_class['B) PW++ + WR'][cls_id] - fp_by_class['A) PW++ vanilla'][cls_id]
        pct = 100 * d / total_delta_wr if total_delta_wr != 0 else 0
        print(f"  {GROUND_LABEL_NAMES[cls_id]:<20} {d:>+16,} {pct:>15.1f}%")
    print(f"  {'TOTAL':<20} {total_delta_wr:>+16,}")

    print()
    print('  Δ FPs añadidos por Stage 2 curb (C − B) por clase:')
    print(f"  {'clase':<20} {'Δ FPs absoluto':>16} {'% del Δ total':>16}")
    total_delta_s2 = sum(fp_by_class['C) PW++ + WR + Curb'][c] - fp_by_class['B) PW++ + WR'][c]
                          for c in GROUND_LABEL_NAMES)
    for cls_id in GROUND_LABEL_NAMES:
        d = fp_by_class['C) PW++ + WR + Curb'][cls_id] - fp_by_class['B) PW++ + WR'][cls_id]
        pct = 100 * d / total_delta_s2 if total_delta_s2 != 0 else 0
        print(f"  {GROUND_LABEL_NAMES[cls_id]:<20} {d:>+16,} {pct:>15.1f}%")
    print(f"  {'TOTAL':<20} {total_delta_s2:>+16,}")

    # ============================================================
    # Reporte POR DISTANCIA — varias métricas en formato matricial
    # ============================================================
    def print_metric_table(title, metric_fn, suffix='%', config_names=None):
        """Imprime una tabla [bandas × configs] de una métrica calculada."""
        if config_names is None:
            config_names = [n for n, _ in CONFIGS]
        print()
        print('=' * 110)
        print(title)
        print('=' * 110)
        header = f"  {'Banda':<10}"
        for cn in config_names:
            header += f" {cn:>20}"
        if len(config_names) == 3:
            header += f" | {'Δ WR':>10} {'Δ Stage 2':>12}"
        print(header)
        print('  ' + '-' * 110)
        for dmin, dmax, label in DISTANCE_BANDS:
            row = f"  {label:<10}"
            vals = {}
            for cn in config_names:
                a = accums_dist[cn][label]
                v = metric_fn(a)
                vals[cn] = v
                if v is None:
                    row += f" {'-':>20}"
                else:
                    row += f" {v:>18.2f}{suffix}"
            if len(config_names) == 3:
                vA = vals[config_names[0]]
                vB = vals[config_names[1]]
                vC = vals[config_names[2]]
                if vA is None or vB is None or vC is None:
                    row += f" | {'-':>10} {'-':>12}"
                else:
                    row += f" | {vB-vA:>+9.2f}pp {vC-vB:>+11.2f}pp"
            print(row)

    # CURB métricas por distancia
    print_metric_table(
        'CURB RESCUE POR DISTANCIA — CurbRecall pipeline (TP_obs / N_GT_curb)',
        lambda a: safe_pct(a['tp_curb_obs'], a['n_gt_curb']) if a['n_gt_curb'] > 0 else None,
    )

    # CurbRecall detector estricto (solo config C tiene curb_mask significativo,
    # pero para honestidad reportamos las 3 — A y B darán 0)
    print_metric_table(
        'CURB DETECTOR ESTRICTO POR DISTANCIA — CurbR (TP_curb_mask / N_GT_curb)',
        lambda a: safe_pct(a['tp_curb_mask'], a['n_gt_curb']) if a['n_gt_curb'] > 0 else None,
    )

    print_metric_table(
        'CURB DETECTOR ESTRICTO POR DISTANCIA — CurbPrecision (TP_curb_mask / N_pred_curb_mask)',
        lambda a: safe_pct(a['tp_curb_mask'], a['n_pred_curb_mask']) if a['n_pred_curb_mask'] > 0 else None,
    )

    # FP_curb absoluto: cuántos puntos predichos como curb NO son curb GT
    # (FP_curb = N_pred_curb_mask − TP_curb_mask)
    print()
    print('=' * 110)
    print('CURB DETECTOR — FP_curb absolutos por distancia y config (N_pred_curb_mask − TP_curb_mask)')
    print('=' * 110)
    print(f"  {'Banda':<10} | {'A) PW++ vanilla':>16} {'B) PW++ + WR':>16} {'C) PW++ + WR + Curb':>22}")
    print('  ' + '-' * 80)
    for dmin, dmax, label in DISTANCE_BANDS:
        row = f"  {label:<10} |"
        for name, _ in CONFIGS:
            a = accums_dist[name][label]
            fp_curb = a['n_pred_curb_mask'] - a['tp_curb_mask']
            row += f" {fp_curb:>16,}" if name != 'C) PW++ + WR + Curb' else f" {fp_curb:>22,}"
        print(row)

    # CurbF1 por distancia (combinación P + R)
    def curb_f1(a):
        if a['n_gt_curb'] == 0 or a['n_pred_curb_mask'] == 0:
            return None
        p = a['tp_curb_mask'] / a['n_pred_curb_mask']
        r = a['tp_curb_mask'] / a['n_gt_curb']
        return 100 * 2 * p * r / max(p + r, 1e-9)

    print_metric_table(
        'CURB DETECTOR ESTRICTO POR DISTANCIA — CurbF1 (armónica de P y R)',
        curb_f1,
    )

    # Métricas binarias obs/ground por distancia
    def f1_obs(a):
        p = safe_pct(a['tp_obs'], a['tp_obs'] + a['fp_obs'])
        r = safe_pct(a['tp_obs'], a['tp_obs'] + a['fn_obs'])
        return 2 * p * r / max(p + r, 1e-9)

    print_metric_table(
        'CONTEXTO POR DISTANCIA — F1 obs/ground',
        f1_obs,
    )

    print_metric_table(
        'CONTEXTO POR DISTANCIA — Obs Precision (TP_obs / (TP+FP))',
        lambda a: safe_pct(a['tp_obs'], a['tp_obs'] + a['fp_obs']),
    )

    print_metric_table(
        'CONTEXTO POR DISTANCIA — Obs Recall (TP_obs / (TP+FN))',
        lambda a: safe_pct(a['tp_obs'], a['tp_obs'] + a['fn_obs']),
    )

    print_metric_table(
        'CONTEXTO POR DISTANCIA — Obs IoU (TP / (TP+FP+FN))',
        lambda a: safe_pct(a['tp_obs'], a['tp_obs'] + a['fp_obs'] + a['fn_obs']),
    )

    print_metric_table(
        'CONTEXTO POR DISTANCIA — Obstacle Leak % (FN_obs / (TP+FN))',
        lambda a: safe_pct(a['fn_obs'], a['tp_obs'] + a['fn_obs']),
    )


if __name__ == '__main__':
    main()
