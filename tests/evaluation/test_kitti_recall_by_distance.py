#!/usr/bin/env python3
"""
Recall de detección de instancias por franja de distancia — KITTI (seq 08).

Agrupa las instancias del ground truth según su distancia al sensor
(0-20 / 20-40 / 40-60 / 60-80 m) y mide el recall con dos criterios:
  - Cobertura: fracción de puntos de la instancia marcados como obstáculo.
  - Centro-en-OBB: si el centroide del ground truth cae dentro de alguna caja
    orientada (OBB) predicha.

Permite observar la degradación de la detección con la distancia y razonar
sobre el rango máximo de clustering.

Uso:
    python3 tests/evaluation/test_kitti_recall_by_distance.py
    python3 tests/evaluation/test_kitti_recall_by_distance.py --seq 08 --stride 5
"""

import argparse, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from lidar_pipeline_suite import LidarPipelineSuite
from pipeline_params import get_kitti_config
from data_paths import get_scan_file, get_labels_dir

INSTANCE_CLASSES = {
    10: 'car', 11: 'bicycle', 13: 'bus', 15: 'motorcycle', 18: 'truck',
    20: 'other-veh', 30: 'person', 31: 'bicyclist', 32: 'motorcyclist',
    252: 'mov-car', 253: 'mov-bicyclist', 254: 'mov-person',
    255: 'mov-motorcyclist', 257: 'mov-bus', 258: 'mov-truck', 259: 'mov-other-veh',
}
BINS = [(0, 20), (20, 40), (40, 60), (60, 80)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', type=str, default='08')
    ap.add_argument('--stride', type=int, default=5)
    args = ap.parse_args()

    cfg = get_kitti_config(curb=True); cfg.verbose = False
    pipe = LidarPipelineSuite(cfg)
    label_files = sorted(get_labels_dir(args.seq, use_curb=True).glob('*.label'))[::args.stride]

    print('=' * 80)
    print(f'RECALL POR DISTANCIA — KITTI val seq {args.seq}')
    print(f'Frames: {len(label_files)}')
    print('=' * 80)

    # stats[bin_idx] = {'e1_tp','e1_fn','e3_tp','e3_fn'}
    stats = [{'e1_tp': 0, 'e1_fn': 0, 'e3_tp': 0, 'e3_fn': 0} for _ in BINS]

    def bin_of(d):
        for i, (lo, hi) in enumerate(BINS):
            if lo <= d < hi:
                return i
        return -1

    t0 = time.time()
    for i, lf in enumerate(label_files):
        bf = get_scan_file(args.seq, int(lf.stem))
        if not bf.exists():
            continue
        pts = np.fromfile(str(bf), dtype=np.float32).reshape(-1, 4)[:, :3]
        raw = np.fromfile(str(lf), dtype=np.uint32)
        sem, inst = raw & 0xFFFF, raw >> 16
        n = min(len(pts), len(sem))
        pts, sem, inst = pts[:n], sem[:n], inst[:n]

        result, pred_obbs = pipe.stage4_complete(pts)
        obs_mask = result['obs_mask']

        for cls in INSTANCE_CLASSES:
            cm = sem == cls
            if not cm.any():
                continue
            for iid in np.unique(inst[cm]):
                m = cm & (inst == iid)
                if int(m.sum()) < 5:
                    continue
                centroid = pts[m].mean(axis=0)
                d = float(np.sqrt(centroid[0] ** 2 + centroid[1] ** 2))
                b = bin_of(d)
                if b < 0:
                    continue

                # E1
                cov = int((m & obs_mask).sum()) / int(m.sum())
                if cov >= 0.5:
                    stats[b]['e1_tp'] += 1
                else:
                    stats[b]['e1_fn'] += 1

                # E3
                det = False
                for obb in pred_obbs:
                    p = centroid - obb['center']
                    cy, sy = np.cos(-obb['yaw']), np.sin(-obb['yaw'])
                    px, py = p[0] * cy - p[1] * sy, p[0] * sy + p[1] * cy
                    dx, dy, dz = obb['size']
                    if abs(px) <= dx/2+0.5 and abs(py) <= dy/2+0.5 and abs(p[2]) <= dz/2+0.5:
                        det = True
                        break
                if det:
                    stats[b]['e3_tp'] += 1
                else:
                    stats[b]['e3_fn'] += 1

        if (i + 1) % 50 == 0:
            print(f'  {i+1}/{len(label_files)}...')

    print(f'\nTiempo: {time.time()-t0:.0f}s\n')
    print(f'{"Bin (m)":<12} {"GT":>8} {"E1 TP":>8} {"E1 Rec":>10} {"E3 TP":>8} {"E3 Rec":>10}')
    print('-' * 60)
    for (lo, hi), s in zip(BINS, stats):
        gt1 = s['e1_tp'] + s['e1_fn']
        r1 = s['e1_tp'] / gt1 * 100 if gt1 else 0
        r3 = s['e3_tp'] / gt1 * 100 if gt1 else 0
        print(f'{lo:>3}-{hi:<8} {gt1:>8} {s["e1_tp"]:>8} {r1:>9.1f}% {s["e3_tp"]:>8} {r3:>9.1f}%')


if __name__ == '__main__':
    main()
