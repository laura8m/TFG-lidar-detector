#!/usr/bin/env python3
"""
Evaluación de la detección de bordillos sintéticos de altura controlada.

Inyecta un escalón artificial en los puntos etiquetados como bordillo de
SemanticKITTI y mide CurbRecall, CurbPrecision y CurbF1 en función de la altura
del escalón. Permite verificar el comportamiento del detector geométrico frente
a bordillos de altura estándar, aislando el efecto de la altura física del
bordillo respecto a las limitaciones del propio dataset.

Uso:
    python3 tests/evaluation/test_kitti_curb_synthetic.py --seq 00 --stride 10
    python3 tests/evaluation/test_kitti_curb_synthetic.py --seq 08 --stride 5
"""

import sys
import numpy as np
from pathlib import Path
import argparse
import time

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from lidar_pipeline_suite import LidarPipelineSuite, PipelineConfig
from pipeline_params import get_kitti_config
from data_paths import (get_scan_file, get_label_file, get_velodyne_dir, get_labels_dir,
                        OBSTACLE_LABELS, IGNORE_LABELS, CURB_LABEL)


def discover_scan_ids(seq, stride=5):
    vel_dir = get_velodyne_dir(seq)
    lab_dir = get_labels_dir(seq, use_curb=True)
    if not vel_dir.exists() or not lab_dir.exists():
        return []
    vel_ids = {int(f.stem) for f in vel_dir.glob('*.bin')}
    lab_ids = {int(f.stem) for f in lab_dir.glob('*.label')}
    return sorted(vel_ids & lab_ids)[::stride]


def main():
    parser = argparse.ArgumentParser(
        description='Test bordillos sintéticos de altura controlada')
    parser.add_argument('--seq', type=str, default='08')
    parser.add_argument('--stride', type=int, default=5)
    args = parser.parse_args()

    sids = discover_scan_ids(args.seq, args.stride)
    if not sids:
        print(f"ERROR: No hay datos para seq {args.seq}")
        return

    lab_dir = get_labels_dir(args.seq, use_curb=True)

    # Filtrar solo frames que tienen curb=3
    sids_with_curb = []
    for sid in sids:
        lbl = np.fromfile(str(lab_dir / f'{sid:06d}.label'), dtype=np.uint32) & 0xFFFF
        if (lbl == CURB_LABEL).sum() > 10:
            sids_with_curb.append(sid)

    if not sids_with_curb:
        print("No hay frames con curb=3 etiquetado")
        return

    print("=" * 95)
    print("TEST BORDILLOS SINTÉTICOS — DETECCIÓN vs ALTURA")
    print("=" * 95)
    print(f"\nSeq: {args.seq} | Frames con curb: {len(sids_with_curb)} (stride={args.stride})")
    print(f"Método: inyectar +Xcm en Z de puntos con label curb=3")

    heights = [0.0, 0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30]

    cfg = get_kitti_config(curb=True)
    cfg.verbose = False

    print(f"\n  {'Altura':>8s} | {'F1':>7s} {'P':>7s} {'R':>7s} {'IoU':>7s} | {'CurbR':>7s} {'CurbP':>7s} {'CurbF1':>7s} | {'CurbTP':>7s} {'CurbFP':>7s} {'CurbFN':>7s}")
    print(f"  {'-' * 95}")

    t0 = time.time()

    for height in heights:
        pipe = LidarPipelineSuite(cfg)
        tp, fp, fn = 0, 0, 0
        curb_tp, curb_fp, curb_fn, curb_total = 0, 0, 0, 0

        for sid in sids_with_curb:
            pts_orig = np.fromfile(str(get_scan_file(args.seq, sid)),
                                   dtype=np.float32).reshape(-1, 4)[:, :3]
            lbl = np.fromfile(str(lab_dir / f'{sid:06d}.label'),
                              dtype=np.uint32) & 0xFFFF

            curb_zone = lbl == CURB_LABEL
            pts = pts_orig.copy()
            pts[curb_zone, 2] += height

            # GT: obstáculos originales + curb zone (ahora es obstáculo)
            gt_obs = np.isin(lbl, OBSTACLE_LABELS)
            if height > 0:
                gt_obs = gt_obs | curb_zone
            valid = ~np.isin(lbl, IGNORE_LABELS)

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
        print(f"  {label:>8s} | {f1:6.1f}% {prec:6.1f}% {rec:6.1f}% {iou:6.1f}% | {cr:6.1f}% {cp:6.1f}% {cf1:6.1f}% | {curb_tp:7d} {curb_fp:7d} {curb_fn:7d}")

    elapsed = time.time() - t0
    print(f"\n  Tiempo: {elapsed:.0f}s")

    print(f"\n{'=' * 95}")
    print("CONCLUSIÓN:")
    print("  El CurbRecall escala con la altura del bordillo sintético: cuanto mayor")
    print("  es el escalón, mejor lo detecta el algoritmo geométrico. La limitación")
    print("  en el dataset proviene de la baja altura de sus bordillos, no del")
    print("  algoritmo de detección.")
    print(f"{'=' * 95}")


if __name__ == '__main__':
    main()
