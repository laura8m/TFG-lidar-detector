#!/usr/bin/env python3
"""
Precision, Recall y F1 a nivel de caja orientada (OBB) — KITTI y GOOSE.

Evalúa la detección a nivel de objeto bajo un único criterio coherente:
centro-en-OBB (con margen configurable) y emparejamiento greedy uno-a-uno entre
las instancias del ground truth y las cajas predichas, de modo que precision y
recall se calculan con el mismo criterio y el F1 resultante es comparable.

Protocolo:
  1. Ejecuta el pipeline completo (segmentación de suelo, rechazo de paredes,
     detección de bordillos, clustering y extracción de OBB) sobre cada frame.
  2. Extrae las cajas predichas y las instancias del ground truth (centroide y
     clase) a partir de los IDs panópticos, exigiendo un mínimo de puntos.
  3. Empareja cada instancia con la caja no asignada que la contiene y queda más
     cerca de su centroide; cada caja se empareja con una instancia como máximo.
  4. Acumula TP (pares emparejados), FN (instancias sin caja) y FP (cajas sin
     instancia) y reporta precision, recall y F1 globales y por clase.

Uso:
    python3 -u tests/evaluation/test_obb_pr_f1.py --dataset kitti --seq 08
    python3 -u tests/evaluation/test_obb_pr_f1.py --dataset goose
    python3 -u tests/evaluation/test_obb_pr_f1.py --dataset kitti --seq 08 --stride 20
"""
import argparse
import glob
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from lidar_pipeline_suite import LidarPipelineSuite
from pipeline_params import get_kitti_config, get_goose_config
from data_paths import (
    get_velodyne_dir, get_labels_dir,
    GOOSE_DATA_ROOT,
    KITTI_INSTANCE_CLASSES, GOOSE_INSTANCE_CLASSES,
)


def kitti_class_name(cls):
    return KITTI_INSTANCE_CLASSES.get(cls, f'cls{cls}')


def goose_class_name(cls):
    return GOOSE_INSTANCE_CLASSES.get(cls, f'cls{cls}')


# -------------------------------------------------------------------------- #
# Geometria: center-in-OBB con margen
# -------------------------------------------------------------------------- #
def point_in_obb(point, obb, margin=0.5):
    """True si point esta dentro del OBB (con margen)."""
    p = point - obb['center']
    yaw = obb['yaw']
    cos_y = np.cos(-yaw)
    sin_y = np.sin(-yaw)
    px = p[0] * cos_y - p[1] * sin_y
    py = p[0] * sin_y + p[1] * cos_y
    pz = p[2]
    dx, dy, dz = obb['size']
    return (abs(px) <= dx / 2 + margin and
            abs(py) <= dy / 2 + margin and
            abs(pz) <= dz / 2 + margin)


# -------------------------------------------------------------------------- #
# Matching greedy one-to-one
# -------------------------------------------------------------------------- #
def match_gt_to_obbs(gt_instances, pred_obbs, margin=0.5):
    """
    Greedy one-to-one matching:
      - Para cada GT, candidatos = OBBs que contienen su centroide.
      - Asigna al OBB candidato mas cercano al centroide GT (norma L2).
      - Una OBB asignada no puede reusarse.

    Devuelve:
      matched_pairs:    list of (gt_idx, obb_idx) emparejados.
      matched_obb_idx:  set of indices de OBBs asignadas.
    """
    matched_pairs = []
    matched_obb_idx = set()

    for i, gt in enumerate(gt_instances):
        best_obb = None
        best_dist = float('inf')
        for j, obb in enumerate(pred_obbs):
            if j in matched_obb_idx:
                continue
            if point_in_obb(gt['centroid'], obb, margin=margin):
                dist = np.linalg.norm(gt['centroid'] - obb['center'])
                if dist < best_dist:
                    best_dist = dist
                    best_obb = j
        if best_obb is not None:
            matched_pairs.append((i, best_obb))
            matched_obb_idx.add(best_obb)

    return matched_pairs, matched_obb_idx


# -------------------------------------------------------------------------- #
# Extraccion de GT instances (panoptic centroids)
# -------------------------------------------------------------------------- #
def extract_gt_instances(pts, sem, inst, instance_classes, min_pts=10):
    """
    Extrae instancias GT de los panoptic IDs.
      sem:  semantic IDs (low 16 bits del label).
      inst: instance IDs (high 16 bits del label).
      instance_classes: set de clases semanticas instanciables.

    Devuelve list of dicts {class, instance_id, centroid, n_pts}.
    """
    gt_instances = []
    for cls in instance_classes:
        cls_mask = (sem == cls)
        if not cls_mask.any():
            continue
        cls_instances = np.unique(inst[cls_mask])
        for inst_id in cls_instances:
            if inst_id == 0:
                continue
            inst_mask = cls_mask & (inst == inst_id)
            n_pts = int(inst_mask.sum())
            if n_pts < min_pts:
                continue
            centroid = pts[inst_mask].mean(axis=0)
            gt_instances.append({
                'class': int(cls),
                'instance_id': int(inst_id),
                'n_pts': n_pts,
                'centroid': centroid,
            })
    return gt_instances


# -------------------------------------------------------------------------- #
# Loaders por dataset
# -------------------------------------------------------------------------- #
def iter_kitti_frames(args):
    """Iterador (pts, sem, inst) sobre KITTI val seq."""
    vel_dir = get_velodyne_dir(args.seq)
    lab_dir = get_labels_dir(args.seq, use_curb=True)
    label_files = sorted(lab_dir.glob('*.label'))[::args.stride]
    n_total = len(label_files)
    print(f'  Frames KITTI seq {args.seq}: {n_total} (stride={args.stride})')

    for i, lf in enumerate(label_files):
        scan_id = int(lf.stem)
        sf = vel_dir / f'{scan_id:06d}.bin'
        pts = np.fromfile(str(sf), dtype=np.float32).reshape(-1, 4)[:, :3]
        raw = np.fromfile(str(lf), dtype=np.uint32)
        sem = raw & 0xFFFF
        inst = raw >> 16
        n = min(len(pts), len(sem))
        if (i + 1) % 200 == 0:
            print(f'  [{i+1}/{n_total}]')
        yield pts[:n], sem[:n], inst[:n]


def iter_goose_frames(args):
    """Iterador (pts, sem, inst) sobre GOOSE val (todos los escenarios)."""
    data_dir = Path(args.data_dir) if args.data_dir else Path(str(GOOSE_DATA_ROOT))
    label_files = sorted(glob.glob(
        str(data_dir / 'labels' / 'val' / '*' / '*.label')))
    label_files = label_files[::args.stride]
    n_total = len(label_files)
    print(f'  Frames GOOSE val: {n_total} (stride={args.stride})')
    print(f'  Data root: {data_dir}')

    for i, lf_str in enumerate(label_files):
        lf = Path(lf_str)
        # Recuperar el .bin correspondiente
        # Estructura: data_dir/labels/val/<scenario>/<stem>_goose.label
        #         <-> data_dir/lidar/val/<scenario>/<stem>_vls128.bin
        scenario = lf.parent.name
        stem = lf.stem.replace('_goose', '')  # quita "_goose" del basename
        bf = data_dir / 'lidar' / 'val' / scenario / f'{stem}_vls128.bin'
        if not bf.exists():
            continue
        pts = np.fromfile(str(bf), dtype=np.float32).reshape(-1, 4)[:, :3]
        raw = np.fromfile(str(lf), dtype=np.uint32)
        sem = raw & 0xFFFF
        inst = raw >> 16
        n = min(len(pts), len(sem))
        if (i + 1) % 200 == 0:
            print(f'  [{i+1}/{n_total}]')
        yield pts[:n], sem[:n], inst[:n]


# -------------------------------------------------------------------------- #
# Main
# -------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['kitti', 'goose'], default='kitti')
    ap.add_argument('--seq', type=str, default='08',
                    help='Solo para KITTI')
    ap.add_argument('--data_dir', type=str, default=None,
                    help='Override GOOSE_DATA_ROOT (solo dataset=goose)')
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--margin', type=float, default=0.5,
                    help='Margen en metros para center-in-OBB')
    args = ap.parse_args()

    # Config y pipeline
    if args.dataset == 'kitti':
        cfg = get_kitti_config(curb=True)
        instance_classes = set(KITTI_INSTANCE_CLASSES.keys())
        class_name_fn = kitti_class_name
        frame_iter = iter_kitti_frames(args)
    else:
        cfg = get_goose_config(curb=True)
        instance_classes = GOOSE_INSTANCE_CLASSES
        class_name_fn = goose_class_name
        frame_iter = iter_goose_frames(args)
    cfg.verbose = False

    pipe = LidarPipelineSuite(cfg)
    min_pts = cfg.cluster_min_pts

    print('=' * 80)
    print(f'OBB Precision / Recall / F1 — {args.dataset.upper()}')
    print('=' * 80)
    print(f'  Criterio: center-in-OBB con margen {args.margin:.1f}m, '
          f'matching greedy 1-a-1')
    print()

    # Acumuladores
    tp_total = 0
    fp_total = 0
    fn_total = 0
    # Por clase: {class_id: {'tp': N, 'fn': N}}
    per_class = {cls: {'tp': 0, 'fn': 0} for cls in instance_classes}

    t0 = time.time()
    n_frames = 0

    for pts, sem, inst in frame_iter:
        n_frames += 1
        # Pipeline completo
        r1 = pipe.stage1_complete(pts)
        obs_mask = np.zeros(len(pts), dtype=bool)
        obs_mask[r1['nonground_indices']] = True
        ground_mask = ~obs_mask
        if cfg.enable_curb_detection:
            curb_mask = pipe.detect_curbs(pts, ground_mask)
            obs_mask |= curb_mask
            ground_mask = ~obs_mask
        else:
            curb_mask = np.zeros(len(pts), dtype=bool)
        r2 = {**r1, 'obs_mask': obs_mask, 'ground_mask': ground_mask,
              'curb_mask': curb_mask}
        r3 = pipe.stage3_cluster_filtering(pts, r2)
        pred_obbs = pipe.stage4_extract_obbs(pts, stage3_result=r3)

        # GT instances
        gt_instances = extract_gt_instances(pts, sem, inst, instance_classes,
                                            min_pts=min_pts)

        # Matching one-to-one
        matched_pairs, matched_obb_idx = match_gt_to_obbs(
            gt_instances, pred_obbs, margin=args.margin)

        # Acumuladores
        tp_frame = len(matched_pairs)
        fn_frame = len(gt_instances) - tp_frame
        fp_frame = len(pred_obbs) - len(matched_obb_idx)

        tp_total += tp_frame
        fn_total += fn_frame
        fp_total += fp_frame

        # Per-class (TP / FN; el FP por clase no aplica porque OBB no
        # tiene clase asignada en este test)
        matched_gt_idx = {gt_i for gt_i, _ in matched_pairs}
        for i, gt in enumerate(gt_instances):
            cls = gt['class']
            if i in matched_gt_idx:
                per_class[cls]['tp'] += 1
            else:
                per_class[cls]['fn'] += 1

    elapsed = time.time() - t0

    # Reporte
    print()
    print('=' * 80)
    print(f'RESULTADOS GLOBALES — {args.dataset.upper()}')
    print('=' * 80)
    print(f'  Frames procesados:  {n_frames}')
    print(f'  Tiempo total:       {elapsed:.1f} s '
          f'({n_frames / max(elapsed, 1e-3):.1f} frames/s)')
    print()
    print(f'  TP (matched OBB-GT):       {tp_total}')
    print(f'  FN (GT sin OBB):           {fn_total}')
    print(f'  FP (OBB sin GT):           {fp_total}')
    print()
    P = tp_total / max(tp_total + fp_total, 1)
    R = tp_total / max(tp_total + fn_total, 1)
    F1 = 2 * P * R / max(P + R, 1e-12)
    print(f'  Precision = TP / (TP+FP) = {tp_total} / {tp_total + fp_total} = {100*P:.2f}%')
    print(f'  Recall    = TP / (TP+FN) = {tp_total} / {tp_total + fn_total} = {100*R:.2f}%')
    print(f'  F1        = 2PR / (P+R)                       = {100*F1:.2f}%')
    print()

    # Desglose por clase
    print('=' * 80)
    print('RECALL POR CLASE')
    print('=' * 80)
    print(f"  {'Clase':<14} {'GT':>8} {'TP':>8} {'FN':>8} {'Recall':>10}")
    print('  ' + '-' * 52)
    for cls in sorted(per_class.keys()):
        info = per_class[cls]
        gt_total = info['tp'] + info['fn']
        if gt_total == 0:
            continue
        recall_c = 100 * info['tp'] / gt_total
        name = class_name_fn(cls)
        print(f"  {name:<14} {gt_total:>8} {info['tp']:>8} "
              f"{info['fn']:>8} {recall_c:>9.2f}%")
    print()


if __name__ == '__main__':
    main()
