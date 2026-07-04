#!/usr/bin/env python3
"""
Recall por IoU 3D — SemanticKITTI (seq 08).

Construye las cajas orientadas (OBB) del ground truth a partir de los IDs de
instancia panópticos (PCA en XY más min/max en Z, igual que el Stage 4 del
pipeline), calcula la IoU 3D exacta con shapely y reporta el recall por clase
a varios umbrales de IoU.

Es la métrica más rigurosa posible en datasets solo panópticos (sin cajas
anotadas), ya que deriva las cajas de referencia de las instancias semánticas.

Uso:
    python3 tests/evaluation/test_kitti_recall_iou3d.py
    python3 tests/evaluation/test_kitti_recall_iou3d.py --seq 08 --stride 5 --min_pts 10
"""

import argparse
import numpy as np
import sys
from pathlib import Path
import time

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from lidar_pipeline_suite import LidarPipelineSuite
from pipeline_params import get_kitti_config
from obb_metrics import match_obbs
from data_paths import get_scan_file, get_labels_dir, get_velodyne_dir


INSTANCE_CLASSES = {
    10: 'car', 11: 'bicycle', 13: 'bus', 15: 'motorcycle',
    16: 'on-rails', 18: 'truck', 20: 'other-veh',
    30: 'person', 31: 'bicyclist', 32: 'motorcyclist',
    252: 'mov-car', 253: 'mov-bicyclist', 254: 'mov-person',
    255: 'mov-motorcyclist', 256: 'mov-on-rails',
    257: 'mov-bus', 258: 'mov-truck', 259: 'mov-other-veh',
}


def build_gt_obbs(pts, sem, inst, min_pts=10):
    """Construye GT OBBs por instancia usando el mismo método que Stage 4."""
    gt_obbs, gt_classes = [], []
    for cls in INSTANCE_CLASSES:
        cls_mask = sem == cls
        if not cls_mask.any():
            continue
        for iid in np.unique(inst[cls_mask]):
            m = cls_mask & (inst == iid)
            if int(m.sum()) < min_pts:
                continue
            obb = LidarPipelineSuite._compute_obb_from_cluster(pts[m])
            if obb is None:
                continue
            gt_obbs.append(obb)
            gt_classes.append(int(cls))
    return gt_obbs, gt_classes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seq', type=str, default='08')
    parser.add_argument('--stride', type=int, default=5)
    parser.add_argument('--min_pts', type=int, default=10)
    args = parser.parse_args()

    config = get_kitti_config(curb=True)
    config.verbose = False
    pipe = LidarPipelineSuite(config)

    lab_dir = get_labels_dir(args.seq, use_curb=True)
    label_files = sorted(lab_dir.glob('*.label'))[::args.stride]

    print('=' * 80)
    print(f'mAP @ IoU 3D — KITTI val (seq {args.seq})')
    print('=' * 80)
    print(f'  Frames: {len(label_files)}')
    print()

    iou_thresholds = [0.25, 0.5]
    # stats[thr][cls] = {'tp','fp','fn'}
    stats = {thr: {c: {'tp': 0, 'fp': 0, 'fn': 0} for c in INSTANCE_CLASSES}
             for thr in iou_thresholds}

    n_frames = 0
    t0 = time.time()

    for lf in label_files:
        sid = int(lf.stem)
        bf = get_scan_file(args.seq, sid)
        if not bf.exists():
            continue

        pts = np.fromfile(str(bf), dtype=np.float32).reshape(-1, 4)[:, :3]
        raw = np.fromfile(str(lf), dtype=np.uint32)
        sem = raw & 0xFFFF
        inst = raw >> 16
        n = min(len(pts), len(sem))
        pts, sem, inst = pts[:n], sem[:n], inst[:n]

        _, pred_obbs = pipe.stage4_complete(pts)
        gt_obbs, gt_classes = build_gt_obbs(pts, sem, inst, args.min_pts)

        # Evaluar por clase: filtrar GT de la clase, matching greedy contra TODOS los preds
        for cls in INSTANCE_CLASSES:
            gt_cls = [g for g, c in zip(gt_obbs, gt_classes) if c == cls]
            if not gt_cls and not pred_obbs:
                continue
            for thr in iou_thresholds:
                res = match_obbs(pred_obbs, gt_cls, iou_threshold=thr, exact=True)
                stats[thr][cls]['tp'] += res['tp']
                stats[thr][cls]['fn'] += res['fn']
                # FP: no contamos por clase (preds son class-agnostic)

        n_frames += 1
        if n_frames % 50 == 0:
            print(f'  {n_frames}/{len(label_files)} frames...')

    print(f'\nFrames: {n_frames} | Tiempo: {time.time()-t0:.0f}s')

    for thr in iou_thresholds:
        print()
        print('=' * 80)
        print(f'mAP @ IoU {thr}')
        print('=' * 80)
        print(f'  {"Clase":<18} {"GT":>8} {"TP":>8} {"Recall":>10}')
        print('  ' + '-' * 50)
        tp_t, gt_t = 0, 0
        for cls, name in INSTANCE_CLASSES.items():
            s = stats[thr][cls]
            gt = s['tp'] + s['fn']
            if gt == 0:
                continue
            rec = s['tp'] / gt * 100
            print(f'  {name:<18} {gt:>8} {s["tp"]:>8} {rec:>9.1f}%')
            tp_t += s['tp']; gt_t += gt
        rec = tp_t / gt_t * 100 if gt_t else 0
        print('  ' + '-' * 50)
        print(f'  {"TOTAL":<18} {gt_t:>8} {tp_t:>8} {rec:>9.1f}%')


if __name__ == '__main__':
    main()
