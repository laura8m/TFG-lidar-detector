#!/usr/bin/env python3
"""
Ablation de la contribución de cada etapa al recall de bordillos — GOOSE val
(Ouster VLS-128, 128 anillas, curb=22).

Compara tres configuraciones lado a lado sobre los mismos frames:

  A) Patchwork++ base          → cuántos bordillos ya clasifica como obstáculo
  B) + Wall Rejection          → cuántos bordillos rescata Wall Rejection
  C) + Curb Detector           → cuántos bordillos detecta el pipeline completo

Contribuciones incrementales:
  Δ_WR    = B − A   (bordillos rescatados específicamente por Wall Rejection)
  Δ_Curb  = C − B   (bordillos rescatados específicamente por el detector de curb)
  Total   = C

Métricas: CurbRecall (pipeline), CurbRecall (detector estricto), CurbPrecision,
F1/IoU obstáculo/ground global y por banda de distancia, y distribución de los
falsos positivos por clase ground del ground truth.

Uso:
    python3 tests/evaluation/test_goose_curb_ablation_by_stage.py --stride 5
    python3 tests/evaluation/test_goose_curb_ablation_by_stage.py --stride 1 --kitti_params
"""

import argparse
import functools
import glob
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
print = functools.partial(print, flush=True)

from lidar_pipeline_suite import LidarPipelineSuite
from pipeline_params import get_goose_config
from data_paths import (GOOSE_OBSTACLE_LABELS, GOOSE_GROUND_LABELS,
                         GOOSE_IGNORE_LABELS, GOOSE_CURB_LABEL, GOOSE_DATA_ROOT)


DISTANCE_BANDS = [
    (0, 10, '0-10 m'),
    (10, 20, '10-20 m'),
    (20, 30, '20-30 m'),
    (30, 40, '30-40 m'),
    (40, 60, '40-60 m'),
    (60, 80, '60-80 m'),
]

# Mapeo de label-id ground GOOSE → nombre legible para análisis de FPs
GROUND_LABEL_NAMES = {
    3:  'cobble',
    7:  'bikeway',
    9:  'pedestrian',
    11: 'road_marking',
    21: 'sidewalk',
    23: 'asphalt',
    24: 'gravel',
    26: 'rail_track',
    31: 'soil',
    50: 'low_grass',
}


def iter_goose_frames(data_dir):
    label_files = sorted(glob.glob(str(data_dir / 'labels' / 'val' / '**' / '*.label'),
                                    recursive=True))
    lidar_root = data_dir / 'lidar' / 'val'
    out = []
    for lf in label_files:
        stem = Path(lf).stem.replace('_goose', '')
        bf = lidar_root / Path(lf).parent.name / f'{stem}_vls128.bin'
        if not bf.exists():
            continue
        out.append((str(bf), lf))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', type=str,
                    default=str(GOOSE_DATA_ROOT) if GOOSE_DATA_ROOT else None)
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--curb_max_range', type=float, default=None,
                    help='Override de curb_max_range (m). Si no se especifica, '
                         'usa el default GOOSE (50m) o el de --kitti_params (30m).')
    ap.add_argument('--kitti_params', action='store_true',
                    help='Forzar curb_max_range=30 y normal_angle_max=65 '
                         '(idénticos a KITTI). Mide la portabilidad cross-sensor.')
    args = ap.parse_args()

    if args.data_dir is None:
        print('ERROR: GOOSE_DATA_ROOT no configurado. Usa --data_dir.')
        return

    data_dir = Path(args.data_dir)
    frames = iter_goose_frames(data_dir)[::args.stride]

    # Construir mode_str a partir de los valores reales (no hardcoded)
    if args.kitti_params:
        mode_str = 'KITTI-params (30m, 65°)'
    else:
        _tmp = get_goose_config(curb=True)
        mode_str = f'GOOSE-defaults ({_tmp.curb_max_range:.0f}m, {_tmp.curb_normal_angle_max:.0f}°)'

    print('=' * 110)
    print(f'ABLATION CURB POR STAGE + ANÁLISIS POR DISTANCIA — GOOSE val — MODO: {mode_str}')
    print('=' * 110)
    print(f'  Frames a procesar: {len(frames)} (stride={args.stride})')

    # ============================================================
    # Tres configuraciones
    # ============================================================
    cfg_A = get_goose_config()
    cfg_A.enable_hybrid_wall_rejection = False
    cfg_A.enable_curb_detection = False
    cfg_A.verbose = False

    cfg_B = get_goose_config()
    cfg_B.enable_hybrid_wall_rejection = True
    cfg_B.enable_curb_detection = False
    cfg_B.verbose = False

    cfg_C = get_goose_config(curb=True)
    cfg_C.enable_hybrid_wall_rejection = True
    cfg_C.enable_curb_detection = True
    cfg_C.verbose = False
    if args.kitti_params:
        cfg_C.curb_max_range = 30.0
        cfg_C.curb_normal_angle_max = 65.0
    if args.curb_max_range is not None:
        cfg_C.curb_max_range = args.curb_max_range
    print(f'  curb_max_range Config C        = {cfg_C.curb_max_range} m')
    print(f'  curb_normal_angle_max Config C = {cfg_C.curb_normal_angle_max}°')

    CONFIGS = [
        ('A) PW++ vanilla',          cfg_A),
        ('B) PW++ + WR',             cfg_B),
        ('C) PW++ + WR + Curb',      cfg_C),
    ]

    pipelines = {name: LidarPipelineSuite(cfg) for name, cfg in CONFIGS}

    # ============================================================
    # Acumuladores
    # ============================================================
    accums = {name: {
        'tp_curb_obs': 0, 'tp_curb_mask': 0,
        'n_pred_curb_mask': 0, 'n_gt_curb': 0,
        'tp_obs': 0, 'fp_obs': 0, 'fn_obs': 0, 'tn_obs': 0,
    } for name, _ in CONFIGS}

    fp_by_class = {name: {lbl: 0 for lbl in GROUND_LABEL_NAMES}
                    for name, _ in CONFIGS}

    accums_dist = {name: {b[2]: {
        'tp_curb_obs': 0, 'tp_curb_mask': 0,
        'n_pred_curb_mask': 0, 'n_gt_curb': 0,
        'tp_obs': 0, 'fp_obs': 0, 'fn_obs': 0,
    } for b in DISTANCE_BANDS} for name, _ in CONFIGS}

    t_start = time.time()
    for i, (bf, lf) in enumerate(frames):
        pts = np.fromfile(bf, dtype=np.float32).reshape(-1, 4)[:, :3]
        lbl = np.fromfile(lf, dtype=np.uint32) & 0xFFFF
        n = min(len(pts), len(lbl))
        pts, lbl = pts[:n], lbl[:n]

        valid = ~np.isin(lbl, GOOSE_IGNORE_LABELS)
        gt_curb = (lbl == GOOSE_CURB_LABEL) & valid
        gt_obs = np.isin(lbl, GOOSE_OBSTACLE_LABELS) & valid
        if not valid.any():
            continue

        d_xy = np.sqrt(pts[:, 0] ** 2 + pts[:, 1] ** 2)

        for name, pipe in pipelines.items():
            r = pipe.stage2_complete(pts)
            obs_mask = r['obs_mask']
            curb_mask = r.get('curb_mask', np.zeros(len(pts), dtype=bool))

            obs_v = obs_mask & valid
            curb_v = curb_mask & valid

            accums[name]['tp_curb_obs'] += int(np.sum(gt_curb & obs_v))
            accums[name]['tp_curb_mask'] += int(np.sum(gt_curb & curb_v))
            accums[name]['n_pred_curb_mask'] += int(curb_v.sum())
            accums[name]['n_gt_curb'] += int(gt_curb.sum())

            accums[name]['tp_obs'] += int(np.sum(gt_obs & obs_v))
            accums[name]['fp_obs'] += int(np.sum(~gt_obs & valid & obs_v))
            accums[name]['fn_obs'] += int(np.sum(gt_obs & ~obs_v))
            accums[name]['tn_obs'] += int(np.sum(~gt_obs & valid & ~obs_v))

            fp_mask = obs_v & ~gt_obs & valid
            for ground_lbl in GROUND_LABEL_NAMES:
                fp_by_class[name][ground_lbl] += int(np.sum(fp_mask & (lbl == ground_lbl)))

            for dmin, dmax, label in DISTANCE_BANDS:
                in_band = (d_xy >= dmin) & (d_xy < dmax)
                gt_curb_b = gt_curb & in_band
                gt_obs_b = gt_obs & in_band
                valid_b = valid & in_band
                accums_dist[name][label]['tp_curb_obs'] += int(np.sum(gt_curb_b & obs_v))
                accums_dist[name][label]['n_gt_curb'] += int(gt_curb_b.sum())
                accums_dist[name][label]['tp_curb_mask'] += int(np.sum(gt_curb_b & curb_v))
                accums_dist[name][label]['n_pred_curb_mask'] += int((curb_v & in_band).sum())
                accums_dist[name][label]['tp_obs'] += int(np.sum(gt_obs_b & obs_v))
                accums_dist[name][label]['fp_obs'] += int(np.sum(~gt_obs & valid_b & obs_v))
                accums_dist[name][label]['fn_obs'] += int(np.sum(gt_obs_b & ~obs_v))

        if (i + 1) % 100 == 0:
            elapsed = time.time() - t_start
            eta = elapsed / (i + 1) * (len(frames) - i - 1)
            print(f'  [{i+1}/{len(frames)}] {elapsed:.0f}s elapsed, ETA {eta:.0f}s')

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
    # Reporte CONTEXTO global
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
    # FPs POR CLASE GROUND GT
    # ============================================================
    print()
    print('=' * 140)
    print('ORIGEN DE LOS FPs DE OBSTÁCULO — distribución por clase ground GT (GOOSE)')
    print('=' * 140)
    header = f"  {'Config':<26}"
    for cls_id in GROUND_LABEL_NAMES:
        header += f" {GROUND_LABEL_NAMES[cls_id]:>14}"
    header += f" {'Total FP':>14}"
    print(header)
    print('  ' + '-' * 175)
    for name, _ in CONFIGS:
        row = f"  {name:<26}"
        total = sum(fp_by_class[name].values())
        for cls_id in GROUND_LABEL_NAMES:
            n = fp_by_class[name][cls_id]
            pct = 100 * n / total if total > 0 else 0
            row += f" {n:>7,}({pct:>4.1f}%)"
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
    # POR DISTANCIA
    # ============================================================
    def print_metric_table(title, metric_fn, suffix='%', config_names=None):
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

    print_metric_table(
        'CURB RESCUE POR DISTANCIA — CurbRecall pipeline (TP_obs / N_GT_curb)',
        lambda a: safe_pct(a['tp_curb_obs'], a['n_gt_curb']) if a['n_gt_curb'] > 0 else None,
    )

    print_metric_table(
        'CURB DETECTOR ESTRICTO POR DISTANCIA — CurbR (TP_curb_mask / N_GT_curb)',
        lambda a: safe_pct(a['tp_curb_mask'], a['n_gt_curb']) if a['n_gt_curb'] > 0 else None,
    )

    print_metric_table(
        'CURB DETECTOR ESTRICTO POR DISTANCIA — CurbPrecision (TP_curb_mask / N_pred_curb_mask)',
        lambda a: safe_pct(a['tp_curb_mask'], a['n_pred_curb_mask']) if a['n_pred_curb_mask'] > 0 else None,
    )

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
