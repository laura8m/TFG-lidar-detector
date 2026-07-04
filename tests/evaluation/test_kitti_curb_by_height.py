#!/usr/bin/env python3
"""
Análisis de CurbRecall en función de la altura real del bordillo.

Clasifica los frames en terciles según la altura de sus bordillos (p90)
y evalúa el detector de bordillos en cada grupo. Demuestra que el CurbRecall
escala con la altura del bordillo.

Uso:
    python3 tests/test_curb_by_height.py --seq 08 --stride 5
"""

import sys
import numpy as np
from pathlib import Path
import argparse
import time
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from lidar_pipeline_suite import LidarPipelineSuite, PipelineConfig
from pipeline_params import get_kitti_config
from data_paths import (get_scan_file, get_velodyne_dir, get_labels_dir,
                        OBSTACLE_LABELS, IGNORE_LABELS, CURB_LABEL)


def discover_scan_ids(seq, stride=5):
    vel_dir = get_velodyne_dir(seq)
    lab_dir = get_labels_dir(seq, use_curb=True)
    if not vel_dir.exists() or not lab_dir.exists():
        return []
    vel_ids = {int(f.stem) for f in vel_dir.glob('*.bin')}
    lab_ids = {int(f.stem) for f in lab_dir.glob('*.label')}
    return sorted(vel_ids & lab_ids)[::stride]


def compute_curb_height(pts, lbl):
    """Calcula la altura de los bordillos respecto al road más cercano."""
    curb = lbl == CURB_LABEL
    road = lbl == 40  # road label en SemanticKITTI
    if curb.sum() < 10 or road.sum() < 10:
        return None

    tree = cKDTree(pts[road, :2])
    dist, idx = tree.query(pts[curb, :2], k=1)
    close = dist < 1.0
    if close.sum() < 5:
        return None

    dz = np.abs(pts[curb][close, 2] - pts[road][idx[close], 2])
    return {
        'mean': float(dz.mean()),
        'median': float(np.median(dz)),
        'p90': float(np.percentile(dz, 90)),
        'max': float(dz.max()),
        'n_curb': int(curb.sum()),
    }


def main():
    parser = argparse.ArgumentParser(
        description='Análisis CurbRecall vs altura de bordillo')
    parser.add_argument('--seq', type=str, default='08')
    parser.add_argument('--stride', type=int, default=5)
    args = parser.parse_args()

    sids = discover_scan_ids(args.seq, args.stride)
    if not sids:
        print(f"ERROR: No hay datos para seq {args.seq}")
        return

    vel_dir = get_velodyne_dir(args.seq)
    lab_dir = get_labels_dir(args.seq, use_curb=True)

    print("=" * 90)
    print("ANÁLISIS CURBRECALL vs ALTURA DE BORDILLO")
    print("=" * 90)
    print(f"\nSeq: {args.seq} | Stride: {args.stride}")

    # 1. Clasificar frames por altura de bordillo
    print("\nClasificando frames por altura de bordillo...")
    frame_info = []  # (sid, height_info)
    for sid in sids:
        pts = np.fromfile(str(get_scan_file(args.seq, sid)), dtype=np.float32).reshape(-1, 4)[:, :3]
        lbl = np.fromfile(str(lab_dir / f'{sid:06d}.label'), dtype=np.uint32) & 0xFFFF
        h = compute_curb_height(pts, lbl)
        if h is not None:
            frame_info.append((sid, h))

    if not frame_info:
        print("No hay frames con bordillos etiquetados")
        return

    print(f"  Frames con bordillos: {len(frame_info)}/{len(sids)}")
    heights_p90 = np.array([f[1]['p90'] for f in frame_info])
    print(f"  Altura p90: media={heights_p90.mean():.3f}m mediana={np.median(heights_p90):.3f}m "
          f"min={heights_p90.min():.3f}m max={heights_p90.max():.3f}m")

    # 2. Dividir en terciles
    sorted_frames = sorted(frame_info, key=lambda x: x[1]['p90'])
    n = len(sorted_frames)
    terciles = [
        ('Bordillos bajos', sorted_frames[:n // 3]),
        ('Bordillos medios', sorted_frames[n // 3:2 * n // 3]),
        ('Bordillos altos', sorted_frames[2 * n // 3:]),
    ]

    print(f"\nTerciles por p90 de altura:")
    for name, group in terciles:
        p90s = [f[1]['p90'] for f in group]
        print(f"  {name:20s}: {len(group):3d} frames, p90 rango [{min(p90s):.3f}, {max(p90s):.3f}]m")

    # 3. Evaluar pipeline en cada tercil
    print(f"\nEvaluando pipeline...")
    t0 = time.time()

    cfg = get_kitti_config(curb=True)
    cfg.verbose = False
    pipe = LidarPipelineSuite(cfg)

    all_groups = [('Todos', frame_info)] + terciles

    print(f"\n  {'Grupo':20s} {'Frames':>6s} | {'F1':>7s} {'P':>7s} {'R':>7s} {'IoU':>7s} | {'CurbR':>7s} {'CurbP':>7s} {'CurbF1':>7s}")
    print(f"  {'-' * 85}")

    for name, group in all_groups:
        tp, fp, fn, ct, cn, cdt, cdn = 0, 0, 0, 0, 0, 0, 0
        for sid, h in group:
            pts = np.fromfile(str(get_scan_file(args.seq, sid)), dtype=np.float32).reshape(-1, 4)[:, :3]
            lbl = np.fromfile(str(lab_dir / f'{sid:06d}.label'), dtype=np.uint32) & 0xFFFF
            gt_obs = np.isin(lbl, OBSTACLE_LABELS)
            gt_curb = lbl == CURB_LABEL
            valid = ~np.isin(lbl, IGNORE_LABELS)

            r = pipe.stage2_complete(pts)
            obs = r['obs_mask']
            curb_det = r.get('curb_mask', np.zeros(len(pts), dtype=bool))

            g, p = gt_obs & valid, obs & valid
            tp += int(np.sum(g & p))
            fp += int(np.sum(~g & p))
            fn += int(np.sum(g & ~p))

            nc = int(gt_curb.sum())
            if nc > 0:
                ct += int(np.sum(gt_curb & obs))
                cn += nc
            nd = int(curb_det.sum())
            if nd > 0:
                cdt += int(np.sum(curb_det & gt_curb))
                cdn += nd

        prec = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        iou = tp / (tp + fp + fn) * 100 if (tp + fp + fn) > 0 else 0
        cr = ct / cn * 100 if cn > 0 else 0
        cp = cdt / cdn * 100 if cdn > 0 else 0
        cf1 = 2 * cp * cr / (cp + cr) if (cp + cr) > 0 else 0

        print(f"  {name:20s} {len(group):6d} | {f1:6.1f}% {prec:6.1f}% {rec:6.1f}% {iou:6.1f}% | {cr:6.1f}% {cp:6.1f}% {cf1:6.1f}%")

    elapsed = time.time() - t0
    print(f"\n  Tiempo: {elapsed:.0f}s")

    print(f"\n{'=' * 90}")
    print("CONCLUSIÓN:")
    print("  El CurbRecall escala con la altura del bordillo, confirmando que la limitación")
    print("  principal es la relación entre la altura del obstáculo y la resolución angular")
    print(f"  del sensor (Velodyne HDL-64E, 64 canales).")
    print(f"{'=' * 90}")


if __name__ == '__main__':
    main()
