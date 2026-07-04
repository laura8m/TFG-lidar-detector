#!/usr/bin/env python3
"""
Evaluación combinada de instance recall y recall @ IoU 3D — GOOSE val.

Ejecuta el pipeline una sola vez por frame y calcula en una única pasada:

  1. Instance Recall E1/E2/E3 sobre instancias panópticas:
       E1 = cobertura ≥ 50% de la instancia en obs_mask
       E2 = ≥ 50% de la instancia cae en un único cluster
       E3 = centro de la instancia contenido en algún OBB predicho
  2. Recall @ IoU 3D, emparejando OBBs predichos con OBBs derivados del
     ground truth panóptico a varios umbrales de IoU.

Uso:
    python3 tests/evaluation/test_goose_instance_recall_iou.py --stride 1
    python3 tests/evaluation/test_goose_instance_recall_iou.py --max_frames 200
"""

import argparse, sys, time, glob
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from lidar_pipeline_suite import LidarPipelineSuite
from pipeline_params import get_goose_config
from obb_metrics import match_obbs
from data_paths import (GOOSE_OBSTACLE_LABELS, GOOSE_IGNORE_LABELS,
                        GOOSE_DATA_ROOT, GOOSE_INSTANCE_CLASSES)

# Clases con has_instance=1 en GOOSE (26 clases canonicas segun
# goose_label_mapping.csv). Fuente unica de verdad en data_paths.py.
INSTANCE_CLASSES = set(GOOSE_INSTANCE_CLASSES.keys())


def build_gt_obbs(pts, sem, inst, min_pts=10):
    """GT OBBs desde panoptic points (PCA + min/max Z)."""
    gt_obbs, gt_classes = [], []
    for cls in INSTANCE_CLASSES:
        cm = sem == cls
        if not cm.any():
            continue
        for iid in np.unique(inst[cm]):
            if iid == 0:
                continue
            m = cm & (inst == iid)
            if int(m.sum()) < min_pts:
                continue
            obb = LidarPipelineSuite._compute_obb_from_cluster(pts[m])
            if obb is None:
                continue
            gt_obbs.append(obb)
            gt_classes.append(int(cls))
    return gt_obbs, gt_classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', type=str,
                    default=str(GOOSE_DATA_ROOT) if GOOSE_DATA_ROOT else 'path/to/goose_3d_val')
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--max_frames', type=int, default=None)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    label_files = sorted(glob.glob(str(data_dir / 'labels' / 'val' / '*' / '*.label')))
    if args.stride > 1:
        label_files = label_files[::args.stride]
    if args.max_frames:
        label_files = label_files[:args.max_frames]

    cfg = get_goose_config(curb=True)
    cfg.verbose = False
    pipe = LidarPipelineSuite(cfg)

    print('=' * 80)
    print(f'TEST COMBINADO — GOOSE val')
    print('=' * 80)
    print(f'  Frames: {len(label_files)} (stride={args.stride})')
    print()

    # ---- Acumuladores Instance Recall E1/E2/E3 ----
    e1_tp = e1_fn = e2_tp = e2_fn = e3_tp = e3_fn = 0

    # ---- Acumuladores Recall @ IoU ----
    iou_stats = {0.25: {'tp': 0, 'fn': 0}, 0.5: {'tp': 0, 'fn': 0}}

    t0 = time.time()
    n_done = 0

    for lf in label_files:
        lf = Path(lf)
        stem = lf.stem.replace('_goose', '')
        scenario = lf.parent.name
        bf = data_dir / 'lidar' / 'val' / scenario / f'{stem}_vls128.bin'
        if not bf.exists():
            continue

        pts = np.fromfile(str(bf), dtype=np.float32).reshape(-1, 4)[:, :3]
        raw = np.fromfile(str(lf), dtype=np.uint32)
        sem = raw & 0xFFFF
        inst = raw >> 16
        n = min(len(pts), len(sem))
        pts, sem, inst = pts[:n], sem[:n], inst[:n]

        # ---- Pipeline una sola vez ----
        result, pred_obbs = pipe.stage4_complete(pts)
        obs_mask = result['obs_mask']
        cluster_labels = result.get('cluster_labels', np.full(n, -1))

        # ---- E1/E2/E3 por instancia ----
        for cls in INSTANCE_CLASSES:
            cm = sem == cls
            if not cm.any():
                continue
            for iid in np.unique(inst[cm]):
                if iid == 0:
                    continue
                m = cm & (inst == iid)
                nt = int(m.sum())
                if nt < 5:
                    continue

                # E1: Coverage >= 50%
                cov = int((m & obs_mask).sum()) / nt
                if cov >= 0.5:
                    e1_tp += 1
                else:
                    e1_fn += 1

                # E2: Cluster match (>= 50% en un solo cluster)
                gt_clusters = cluster_labels[m]
                gt_clusters = gt_clusters[gt_clusters >= 0]
                found_e2 = False
                if len(gt_clusters) > 0:
                    for cl in np.unique(gt_clusters):
                        if (gt_clusters == cl).sum() / nt >= 0.5:
                            found_e2 = True
                            break
                if found_e2:
                    e2_tp += 1
                else:
                    e2_fn += 1

                # E3: Center-in-OBB
                centroid = pts[m].mean(axis=0)
                found_e3 = False
                for obb in pred_obbs:
                    diff = centroid - obb['center']
                    cy, sy = np.cos(-obb['yaw']), np.sin(-obb['yaw'])
                    px = diff[0] * cy - diff[1] * sy
                    py = diff[0] * sy + diff[1] * cy
                    pz = diff[2]
                    dx, dy, dz = obb['size']
                    if (abs(px) <= dx/2 + 0.5 and abs(py) <= dy/2 + 0.5
                            and abs(pz) <= dz/2 + 0.5):
                        found_e3 = True
                        break
                if found_e3:
                    e3_tp += 1
                else:
                    e3_fn += 1

        # ---- Recall @ IoU ----
        gt_obbs, gt_classes = build_gt_obbs(pts, sem, inst)
        if gt_obbs and pred_obbs:
            for thr in [0.25, 0.5]:
                res = match_obbs(pred_obbs, gt_obbs,
                                  iou_threshold=thr, exact=True)
                iou_stats[thr]['tp'] += res['tp']
                iou_stats[thr]['fn'] += res['fn']
        elif gt_obbs:
            for thr in [0.25, 0.5]:
                iou_stats[thr]['fn'] += len(gt_obbs)

        n_done += 1
        if n_done % 100 == 0:
            elapsed = time.time() - t0
            fps = n_done / elapsed
            eta = (len(label_files) - n_done) / fps / 60
            print(f'  {n_done}/{len(label_files)}... '
                  f'({fps:.1f} frames/s, ETA {eta:.0f} min)')

    elapsed = time.time() - t0
    print(f'\nFrames: {n_done} | Tiempo: {elapsed:.0f}s ({elapsed/60:.1f} min)')

    # ---- Resultados E1/E2/E3 ----
    print()
    print('=' * 80)
    print('INSTANCE RECALL — GOOSE val (E1/E2/E3)')
    print('=' * 80)
    total = e1_tp + e1_fn
    print(f'  Instancias evaluadas: {total}')
    print()
    r1 = e1_tp / total * 100 if total else 0
    r2 = e2_tp / total * 100 if total else 0
    r3 = e3_tp / total * 100 if total else 0
    print(f'  E1 Coverage Recall (>=50% en obs_mask):  {e1_tp:>6} / {total}  = {r1:.1f}%')
    print(f'  E2 Cluster Match Recall (>=50% en 1 cl): {e2_tp:>6} / {total}  = {r2:.1f}%')
    print(f'  E3 Center-in-OBB Recall (+0.5m margen):  {e3_tp:>6} / {total}  = {r3:.1f}%')

    # ---- Resultados Recall @ IoU ----
    print()
    print('=' * 80)
    print('RECALL @ IoU 3D — GOOSE val')
    print('=' * 80)
    for thr in [0.25, 0.5]:
        s = iou_stats[thr]
        gt = s['tp'] + s['fn']
        rec = s['tp'] / gt * 100 if gt else 0
        print(f'  IoU >= {thr}:  TP={s["tp"]:>6}  GT={gt:>6}  Recall={rec:.1f}%')


if __name__ == '__main__':
    main()
