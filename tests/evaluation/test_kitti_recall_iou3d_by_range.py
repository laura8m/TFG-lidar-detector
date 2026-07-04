#!/usr/bin/env python3
"""
Recall por IoU 3D estratificado por distancia — KITTI (seq 08).

Construye las cajas orientadas (OBB) del ground truth a partir de los IDs de
instancia panópticos y calcula el recall a varios umbrales de IoU 3D, agrupando
cada instancia por su distancia al sensor en franjas [0-15, 15-30, 30-50, 50+] m.

Permite analizar cómo varía la calidad de detección por clase y por rango. El
emparejamiento predicción-GT es greedy contra todas las predicciones; los falsos
positivos son agnósticos a la clase y no se reportan.

Uso:
    python3 tests/evaluation/test_kitti_recall_iou3d_by_range.py
    python3 tests/evaluation/test_kitti_recall_iou3d_by_range.py --seq 08 --stride 5 --min_pts 10
"""
import argparse, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from lidar_pipeline_suite import LidarPipelineSuite
from pipeline_params import get_kitti_config
from obb_metrics import match_obbs
from data_paths import get_scan_file, get_labels_dir


INSTANCE_CLASSES = {
    10: 'car', 11: 'bicycle', 13: 'bus', 15: 'motorcycle',
    16: 'on-rails', 18: 'truck', 20: 'other-veh',
    30: 'person', 31: 'bicyclist', 32: 'motorcyclist',
    252: 'mov-car', 253: 'mov-bicyclist', 254: 'mov-person',
    255: 'mov-motorcyclist', 256: 'mov-on-rails',
    257: 'mov-bus', 258: 'mov-truck', 259: 'mov-other-veh',
}

RANGE_BINS = [(0, 15), (15, 30), (30, 50), (50, 999)]
RANGE_LABELS = ['0-15m', '15-30m', '30-50m', '50+m']


def bin_of(d):
    for i, (lo, hi) in enumerate(RANGE_BINS):
        if lo <= d < hi:
            return i
    return len(RANGE_BINS) - 1


def build_gt_obbs(pts, sem, inst, min_pts=10):
    gt_obbs, gt_classes, gt_ranges = [], [], []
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
            cx, cy = float(obb['center'][0]), float(obb['center'][1])
            gt_obbs.append(obb)
            gt_classes.append(int(cls))
            gt_ranges.append(float(np.sqrt(cx*cx + cy*cy)))
    return gt_obbs, gt_classes, gt_ranges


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
    print(f'mAP @ IoU 3D POR DISTANCIA — KITTI val (seq {args.seq})')
    print('=' * 80)
    print(f'  Frames: {len(label_files)}')
    print(f'  Bins: {RANGE_LABELS}\n')

    iou_thresholds = [0.25, 0.5]
    # stats[thr][cls][bin] = {'tp','fn'}
    stats = {thr: {c: [{'tp': 0, 'fn': 0} for _ in RANGE_BINS]
                   for c in INSTANCE_CLASSES} for thr in iou_thresholds}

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
        gt_obbs, gt_classes, gt_ranges = build_gt_obbs(pts, sem, inst, args.min_pts)

        for cls in INSTANCE_CLASSES:
            idxs_cls = [i for i, c in enumerate(gt_classes) if c == cls]
            if not idxs_cls:
                continue
            gt_cls = [gt_obbs[i] for i in idxs_cls]
            range_cls = [gt_ranges[i] for i in idxs_cls]

            for thr in iou_thresholds:
                res = match_obbs(pred_obbs, gt_cls, iou_threshold=thr, exact=True)
                # matches: lista (pred_idx, gt_local_idx, iou)
                matched_gt_local = {m[1] for m in res['matches']}
                for j, r in enumerate(range_cls):
                    b = bin_of(r)
                    if j in matched_gt_local:
                        stats[thr][cls][b]['tp'] += 1
                    else:
                        stats[thr][cls][b]['fn'] += 1

        n_frames += 1
        if n_frames % 50 == 0:
            print(f'  {n_frames}/{len(label_files)} frames...')

    print(f'\nFrames: {n_frames} | Tiempo: {time.time()-t0:.0f}s\n')

    for thr in iou_thresholds:
        print('=' * 110)
        print(f'mAP @ IoU {thr} — Recall por rango')
        print('=' * 110)
        # cabecera
        head = f"  {'Clase':<14} {'GT_tot':>7} {'R_tot':>7}"
        for lbl in RANGE_LABELS:
            head += f"  | {lbl:>5}: {'GT':>5} {'R':>6}"
        print(head)
        print('  ' + '-' * (len(head)-2))
        tp_t = [0]*len(RANGE_BINS); fn_t = [0]*len(RANGE_BINS)
        for cls, name in INSTANCE_CLASSES.items():
            gt_b = [stats[thr][cls][b]['tp'] + stats[thr][cls][b]['fn']
                    for b in range(len(RANGE_BINS))]
            if sum(gt_b) == 0:
                continue
            tp_b = [stats[thr][cls][b]['tp'] for b in range(len(RANGE_BINS))]
            gt_total = sum(gt_b); tp_total = sum(tp_b)
            r_total = tp_total/gt_total*100 if gt_total else 0
            line = f"  {name:<14} {gt_total:>7} {r_total:>6.1f}%"
            for b in range(len(RANGE_BINS)):
                r = tp_b[b]/gt_b[b]*100 if gt_b[b] else 0
                line += f"  | {'':>5}  {gt_b[b]:>5} {r:>5.1f}%"
            print(line)
            for b in range(len(RANGE_BINS)):
                tp_t[b] += tp_b[b]; fn_t[b] += stats[thr][cls][b]['fn']
        print('  ' + '-' * (len(head)-2))
        gt_grand = sum(t+f for t,f in zip(tp_t, fn_t))
        tp_grand = sum(tp_t)
        line = f"  {'TOTAL':<14} {gt_grand:>7} {(tp_grand/gt_grand*100 if gt_grand else 0):>6.1f}%"
        for b in range(len(RANGE_BINS)):
            gt_b = tp_t[b] + fn_t[b]
            r = tp_t[b]/gt_b*100 if gt_b else 0
            line += f"  | {'':>5}  {gt_b:>5} {r:>5.1f}%"
        print(line)
        print()


if __name__ == '__main__':
    main()
