#!/usr/bin/env python3
"""
Detección de bordillos sintéticos de altura controlada — GOOSE val
(Ouster VLS-128, 128 anillas, curb=22).

Inyecta un escalón artificial en la coordenada Z de los puntos etiquetados como
curb (label 22) y mide CurbRecall, CurbPrecision y CurbF1 (más F1/P/R/IoU
obstáculo/ground globales) en función de la altura del escalón.

Permite caracterizar el comportamiento del detector en el sensor de GOOSE: su
FOV no uniforme y su densidad angular determinan a qué altura el bordillo se
vuelve detectable y la curva F1 frente a altura.

Uso:
    python3 tests/evaluation/test_goose_curb_synthetic.py --stride 5
    python3 tests/evaluation/test_goose_curb_synthetic.py --kitti_params
"""

import sys
import glob
import numpy as np
from pathlib import Path
import argparse
import time

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from lidar_pipeline_suite import LidarPipelineSuite
from pipeline_params import get_goose_config
from data_paths import (GOOSE_OBSTACLE_LABELS, GOOSE_IGNORE_LABELS,
                        GOOSE_CURB_LABEL, GOOSE_DATA_ROOT)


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
    ap = argparse.ArgumentParser(
        description='Test bordillos sintéticos de altura controlada — GOOSE')
    ap.add_argument('--data_dir', type=str,
                    default=str(GOOSE_DATA_ROOT) if GOOSE_DATA_ROOT else None)
    ap.add_argument('--stride', type=int, default=5)
    ap.add_argument('--min_curb', type=int, default=10,
                    help='Puntos curb mínimos por frame para evaluar')
    ap.add_argument('--kitti_params', action='store_true',
                    help='Forzar curb_max_range=30 y normal_angle_max=65 '
                         '(idénticos a KITTI). Mide la portabilidad cross-sensor.')
    args = ap.parse_args()

    if args.data_dir is None:
        print('ERROR: GOOSE_DATA_ROOT no configurado. Usa --data_dir.')
        return

    data_dir = Path(args.data_dir)
    all_frames = iter_goose_frames(data_dir)
    frames_all = all_frames[::args.stride]

    frames = []
    for bf, lf in frames_all:
        lbl = np.fromfile(lf, dtype=np.uint32) & 0xFFFF
        if (lbl == GOOSE_CURB_LABEL).sum() > args.min_curb:
            frames.append((bf, lf))

    if not frames:
        print(f'No hay frames con curb > {args.min_curb} en GOOSE val')
        return

    # Construir mode_str a partir de los valores reales (no hardcoded)
    if args.kitti_params:
        mode_str = f'KITTI-params (30m, 65°)'
    else:
        # Leer del config en lugar de string hardcoded
        _tmp = get_goose_config(curb=True)
        mode_str = f'GOOSE-defaults ({_tmp.curb_max_range:.0f}m, {_tmp.curb_normal_angle_max:.0f}°)'

    print('=' * 95)
    print(f'TEST BORDILLOS SINTÉTICOS — GOOSE val — MODO: {mode_str}')
    print('=' * 95)
    print(f'\nFrames con curb: {len(frames)} (stride={args.stride}, min_curb={args.min_curb})')
    print(f'Sensor: Ouster VLS-128 (128 anillas, FOV +15°/-25°)')
    print(f'Método: inyectar +Xcm en Z de puntos con label curb=22')

    heights = [0.0, 0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30]

    cfg = get_goose_config(curb=True)
    cfg.verbose = False
    if args.kitti_params:
        cfg.curb_max_range = 30.0
        cfg.curb_normal_angle_max = 65.0

    print(f'\n  Config — curb_max_range:        {cfg.curb_max_range} m')
    print(f'  Config — curb_normal_angle_max: {cfg.curb_normal_angle_max}°')
    print(f'  Config — curb_height_min/max:   {cfg.curb_height_min}/{cfg.curb_height_max} m')

    print(f"\n  {'Altura':>8s} | {'F1':>7s} {'P':>7s} {'R':>7s} {'IoU':>7s} | "
          f"{'CurbR':>7s} {'CurbP':>7s} {'CurbF1':>7s} | "
          f"{'CurbTP':>9s} {'CurbFP':>9s} {'CurbFN':>9s}")
    print(f"  {'-' * 105}")

    t0 = time.time()

    for height in heights:
        pipe = LidarPipelineSuite(cfg)
        tp, fp, fn = 0, 0, 0
        curb_tp, curb_fp, curb_fn, curb_total = 0, 0, 0, 0

        for bf, lf in frames:
            pts_orig = np.fromfile(bf, dtype=np.float32).reshape(-1, 4)[:, :3]
            lbl = np.fromfile(lf, dtype=np.uint32) & 0xFFFF
            n = min(len(pts_orig), len(lbl))
            pts_orig, lbl = pts_orig[:n], lbl[:n]

            curb_zone = lbl == GOOSE_CURB_LABEL
            pts = pts_orig.copy()
            pts[curb_zone, 2] += height

            gt_obs = np.isin(lbl, GOOSE_OBSTACLE_LABELS)
            if height > 0:
                gt_obs = gt_obs | curb_zone
            valid = ~np.isin(lbl, GOOSE_IGNORE_LABELS)

            r = pipe.stage2_complete(pts)
            obs = r['obs_mask']
            curb_det = r.get('curb_mask', np.zeros(len(pts), dtype=bool))

            g, p = gt_obs & valid, obs & valid
            tp += int(np.sum(g & p))
            fp += int(np.sum(~g & p))
            fn += int(np.sum(g & ~p))

            nc = int(curb_zone.sum())
            curb_total += nc
            curb_tp += int(np.sum(curb_zone & obs))
            curb_fp += int(np.sum(curb_det & ~curb_zone))
            curb_fn += int(np.sum(curb_zone & ~obs))

        prec = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        iou = tp / (tp + fp + fn) * 100 if (tp + fp + fn) > 0 else 0
        cr = curb_tp / curb_total * 100 if curb_total > 0 else 0
        cp = curb_tp / (curb_tp + curb_fp) * 100 if (curb_tp + curb_fp) > 0 else 0
        cf1 = 2 * cp * cr / (cp + cr) if (cp + cr) > 0 else 0

        label = f"+{height*100:.0f}cm" if height > 0 else "original"
        print(f"  {label:>8s} | {f1:6.1f}% {prec:6.1f}% {rec:6.1f}% {iou:6.1f}% | "
              f"{cr:6.1f}% {cp:6.1f}% {cf1:6.1f}% | "
              f"{curb_tp:9d} {curb_fp:9d} {curb_fn:9d}")

    elapsed = time.time() - t0
    print(f'\n  Tiempo: {elapsed:.0f}s')

    print(f"\n{'=' * 95}")
    print('CONCLUSIÓN:')
    print('  CurbRecall debería escalar con la altura del bordillo sintético.')
    print('  En VLS-128 el FOV no uniforme y la densidad angular distinta del HDL-64E')
    print('  alteran el punto de saturación (h_min de Nyquist angular).')
    print('  Comparar con el experimento equivalente en KITTI para validar la portabilidad cross-sensor.')
    print(f'{"=" * 95}')


if __name__ == '__main__':
    main()
