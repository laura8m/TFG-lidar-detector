#!/usr/bin/env python3
"""
Barrido en rejilla 2x2 de (curb_normal_angle_max × curb_max_range) sobre GOOSE val.

Cruza el ángulo máximo de normal y el rango máximo del detector de bordillos en
sus dos valores característicos (los de GOOSE y los de KITTI) para localizar la
combinación que mejor equilibra detección de bordillos y calidad obstáculo/ground:
  - 75° + 50m
  - 65° + 30m
  - 65° + 50m
  - 75° + 30m

Reporta para cada combinación: CurbRecall, CurbPrecision, CurbF1 y F1 obs/ground.

Uso (rápido — limitando el número de frames con curb=22):
    python3 tests/evaluation/test_goose_curb_grid_2x2.py --max_frames 50

Uso (completo — todos los frames con curb):
    python3 tests/evaluation/test_goose_curb_grid_2x2.py
"""

import argparse, sys, glob, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from lidar_pipeline_suite import LidarPipelineSuite
from pipeline_params import get_goose_config
from data_paths import (GOOSE_OBSTACLE_LABELS, GOOSE_IGNORE_LABELS,
                        GOOSE_CURB_LABEL, GOOSE_DATA_ROOT)


def iter_goose_frames(data_dir, min_curb=10):
    label_files = sorted(glob.glob(str(data_dir / 'labels' / 'val' / '**' / '*.label'),
                                    recursive=True))
    lidar_root = data_dir / 'lidar' / 'val'
    out = []
    for lf in label_files:
        stem = Path(lf).stem.replace('_goose', '')
        bf = lidar_root / Path(lf).parent.name / f'{stem}_vls128.bin'
        if not bf.exists():
            continue
        lbl = np.fromfile(lf, dtype=np.uint32) & 0xFFFF
        if (lbl == GOOSE_CURB_LABEL).sum() < min_curb:
            continue
        out.append((str(bf), lf))
    return out


def evaluate_config(frames, angle_deg, max_range_m):
    """Evalúa una combinación (angle, max_range) sobre los frames dados."""
    cfg = get_goose_config(curb=True)
    cfg.verbose = False
    cfg.curb_normal_angle_max = angle_deg
    cfg.curb_max_range = max_range_m
    pipe = LidarPipelineSuite(cfg)

    tp, fp, fn = 0, 0, 0
    curb_tp, curb_fp, curb_fn, curb_total = 0, 0, 0, 0

    for bf, lf in frames:
        pts = np.fromfile(bf, dtype=np.float32).reshape(-1, 4)[:, :3]
        lbl = np.fromfile(lf, dtype=np.uint32) & 0xFFFF
        n = min(len(pts), len(lbl))
        pts, lbl = pts[:n], lbl[:n]

        curb_mask = (lbl == GOOSE_CURB_LABEL)
        gt_obs = np.isin(lbl, GOOSE_OBSTACLE_LABELS)
        valid = ~np.isin(lbl, GOOSE_IGNORE_LABELS)

        r = pipe.stage2_complete(pts)
        obs = r['obs_mask']
        curb_det = r.get('curb_mask', np.zeros(len(pts), dtype=bool))

        g, p = gt_obs & valid, obs & valid
        tp += int(np.sum(g & p))
        fp += int(np.sum(~g & p))
        fn += int(np.sum(g & ~p))

        curb_total += int(curb_mask.sum())
        curb_tp += int(np.sum(curb_mask & obs))
        curb_fp += int(np.sum(curb_det & ~curb_mask))
        curb_fn += int(np.sum(curb_mask & ~obs))

    obs_p = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0
    obs_r = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0
    obs_f1 = 2 * obs_p * obs_r / (obs_p + obs_r) if (obs_p + obs_r) > 0 else 0

    cr = curb_tp / curb_total * 100 if curb_total > 0 else 0
    cp = curb_tp / (curb_tp + curb_fp) * 100 if (curb_tp + curb_fp) > 0 else 0
    cf1 = 2 * cp * cr / (cp + cr) if (cp + cr) > 0 else 0

    return {
        'f1_obs': obs_f1, 'obs_p': obs_p, 'obs_r': obs_r,
        'curb_r': cr, 'curb_p': cp, 'curb_f1': cf1,
        'curb_tp': curb_tp, 'curb_fp': curb_fp, 'curb_total': curb_total,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', type=str,
                    default=str(GOOSE_DATA_ROOT) if GOOSE_DATA_ROOT else None)
    ap.add_argument('--max_frames', type=int, default=None,
                    help='Si se especifica, limita el número de frames (rapido).')
    ap.add_argument('--min_curb', type=int, default=10)
    args = ap.parse_args()

    if args.data_dir is None:
        print('ERROR: GOOSE_DATA_ROOT no configurado.')
        return

    frames = iter_goose_frames(Path(args.data_dir), min_curb=args.min_curb)
    if args.max_frames:
        frames = frames[:args.max_frames]
    if not frames:
        print('ERROR: no se encontraron frames.')
        return

    print('=' * 90)
    print('GRID 2x2 — curb_normal_angle_max × curb_max_range sobre GOOSE val')
    print('=' * 90)
    print(f'  Frames: {len(frames)} (con curb ≥ {args.min_curb})')
    print()

    # Las 4 combinaciones
    combos = [
        (75.0, 50.0, '75°+50m (defaults GOOSE actual)'),
        (65.0, 30.0, '65°+30m (kitti_params)'),
        (65.0, 50.0, '65°+50m (NO PROBADO antes ← interesante)'),
        (75.0, 30.0, '75°+30m (NO PROBADO antes)'),
    ]

    results = {}
    print(f"  {'Config':<40} {'F1 obs':>8} {'Obs P':>7} {'Obs R':>7} | "
          f"{'CurbR':>7} {'CurbP':>7} {'CurbF1':>7}")
    print('  ' + '-' * 95)

    for angle, max_r, label in combos:
        t0 = time.time()
        r = evaluate_config(frames, angle, max_r)
        elapsed = time.time() - t0
        results[(angle, max_r)] = r
        print(f"  {label:<40} {r['f1_obs']:>7.2f}% {r['obs_p']:>6.2f}% {r['obs_r']:>6.2f}% | "
              f"{r['curb_r']:>6.2f}% {r['curb_p']:>6.2f}% {r['curb_f1']:>6.2f}% "
              f"  [{elapsed:.0f}s]")

    print()
    print('=' * 90)
    print('  ANÁLISIS')
    print('=' * 90)

    # Identificar mejor según cada criterio
    best_by_recall = max(results.items(), key=lambda kv: kv[1]['curb_r'])
    best_by_f1_curb = max(results.items(), key=lambda kv: kv[1]['curb_f1'])
    best_by_f1_obs = max(results.items(), key=lambda kv: kv[1]['f1_obs'])

    def label(k):
        return f"{int(k[0])}°+{int(k[1])}m"

    print(f"  Mejor CurbRecall:    {label(best_by_recall[0])} → {best_by_recall[1]['curb_r']:.2f}%")
    print(f"  Mejor CurbF1:        {label(best_by_f1_curb[0])} → {best_by_f1_curb[1]['curb_f1']:.2f}%")
    print(f"  Mejor F1 obs/ground: {label(best_by_f1_obs[0])} → {best_by_f1_obs[1]['f1_obs']:.2f}%")
    print()
    print('  Recomendación de configuración GOOSE:')
    print(f'    - Si prioridad = CurbF1 balanceado: {label(best_by_f1_curb[0])}')
    print(f'    - Si prioridad = no perder bordillos: {label(best_by_recall[0])}')


if __name__ == '__main__':
    main()
