#!/usr/bin/env python3
"""
Evaluación del recall por instancia en SemanticKITTI panóptico (tres enfoques).

Usa los identificadores panópticos de SemanticKITTI (el id de instancia en los
16 bits altos del .label) para medir la detección a nivel de objeto, no de punto,
con tres criterios complementarios:

  Enfoque 1 — Coverage Recall (por puntos):
    Para cada objeto del ground truth, mide qué fracción de sus puntos cae en la
    máscara de obstáculos; se cuenta como detectado si supera el umbral de
    cobertura. No depende del clustering.

  Enfoque 2 — Cluster Match Recall (consciente del clustering):
    Para cada objeto, comprueba si un único cluster predicho cubre una fracción
    suficiente de sus puntos. Útil para evaluar la separación de instancias.

  Enfoque 3 — Center-in-OBB Recall (geométrico):
    Para cada objeto, comprueba si su centroide cae dentro de algún OBB predicho.
    No penaliza la infra-segmentación; mide la cobertura espacial.

Uso:
    python3 tests/evaluation/test_kitti_instance_recall_e1e2e3.py --seq 08 --stride 5
"""

import argparse
import numpy as np
import sys
from pathlib import Path
import time

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from lidar_pipeline_suite import LidarPipelineSuite
from pipeline_params import get_kitti_config
from data_paths import (get_scan_file, get_labels_dir, get_velodyne_dir,
                         OBSTACLE_LABELS, IGNORE_LABELS,
                         KITTI_INSTANCE_CLASSES)


# Clases dinamicas con panoptic instance IDs en SemanticKITTI.
# Fuente unica de verdad en data_paths.KITTI_INSTANCE_CLASSES.
INSTANCE_CLASSES = KITTI_INSTANCE_CLASSES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seq', type=str, default='08')
    parser.add_argument('--stride', type=int, default=5)
    parser.add_argument('--coverage_threshold', type=float, default=0.5)
    parser.add_argument('--match_threshold', type=float, default=0.5)
    args = parser.parse_args()

    # Pipeline (PW++ + WR + Curb, sin clustering como filtro de tamaño)
    config = get_kitti_config(curb=True)
    config.verbose = False
    pipe = LidarPipelineSuite(config)

    # Frames de KITTI val
    vel_dir = get_velodyne_dir(args.seq)
    lab_dir = get_labels_dir(args.seq, use_curb=True)
    label_files = sorted(lab_dir.glob('*.label'))[::args.stride]

    print('=' * 80)
    print(f'INSTANCE RECALL — KITTI val (seq {args.seq})')
    print('=' * 80)
    print(f'  Frames: {len(label_files)}')
    print()

    # Acumuladores para cada enfoque
    e1 = {c: {'tp': 0, 'fn': 0, 'pts_total': 0, 'pts_det': 0}
          for c in INSTANCE_CLASSES}
    e2 = {c: {'tp_recall': 0, 'fn': 0, 'split': 0, 'merged': 0}
          for c in INSTANCE_CLASSES}
    e3 = {c: {'tp': 0, 'fn': 0}
          for c in INSTANCE_CLASSES}

    n_frames = 0
    t_start = time.time()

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

        # Pipeline completo (Stage 1-3 + OBBs)
        result, pred_obbs = pipe.stage4_complete(pts)
        obs_mask = result['obs_mask']
        cluster_labels = result.get('cluster_labels', np.full(n, -1))

        # Construir GT instancias
        gt_instances = []
        for cls in INSTANCE_CLASSES:
            cls_mask = sem == cls
            if not cls_mask.any():
                continue
            for iid in np.unique(inst[cls_mask]):
                inst_mask = (sem == cls) & (inst == iid)
                n_pts_inst = int(inst_mask.sum())
                if n_pts_inst < config.cluster_min_pts:
                    continue
                centroid = pts[inst_mask].mean(axis=0)
                gt_instances.append({
                    'class': int(cls),
                    'mask': inst_mask,
                    'n_pts': n_pts_inst,
                    'centroid': centroid,
                })

        # ============= ENFOQUE 1: Coverage Recall =============
        for gt in gt_instances:
            cls = gt['class']
            n_total = gt['n_pts']
            n_det = int((gt['mask'] & obs_mask).sum())
            coverage = n_det / n_total if n_total > 0 else 0

            e1[cls]['pts_total'] += n_total
            e1[cls]['pts_det'] += n_det

            if coverage >= args.coverage_threshold:
                e1[cls]['tp'] += 1
            else:
                e1[cls]['fn'] += 1

        # ============= ENFOQUE 2: Cluster Match =============
        unique_clusters = np.unique(cluster_labels)
        unique_clusters = unique_clusters[unique_clusters >= 0]

        for gt in gt_instances:
            cls = gt['class']
            gt_mask = gt['mask']
            n_gt = gt['n_pts']

            best_overlap = 0
            best_cluster = -1
            n_clusters_overlap = 0

            for cid in unique_clusters:
                cluster_mask = cluster_labels == cid
                overlap = int((gt_mask & cluster_mask).sum())
                if overlap > 0:
                    n_clusters_overlap += 1
                    if overlap > best_overlap:
                        best_overlap = overlap
                        best_cluster = cid

            recall_ratio = best_overlap / n_gt if n_gt > 0 else 0

            if recall_ratio >= args.match_threshold:
                e2[cls]['tp_recall'] += 1
                if n_clusters_overlap > 1:
                    e2[cls]['split'] += 1
                else:
                    cluster_mask = cluster_labels == best_cluster
                    cluster_total = int(cluster_mask.sum())
                    if cluster_total > best_overlap * 1.5:
                        e2[cls]['merged'] += 1
            else:
                e2[cls]['fn'] += 1

        # ============= ENFOQUE 3: Center-in-OBB =============
        for gt in gt_instances:
            cls = gt['class']
            gt_centroid = gt['centroid']

            detected = False
            for obb in pred_obbs:
                # Trasladar el centroide al marco local del OBB
                p = gt_centroid - obb['center']
                yaw = obb['yaw']
                cos_y = np.cos(-yaw)
                sin_y = np.sin(-yaw)
                px = p[0] * cos_y - p[1] * sin_y
                py = p[0] * sin_y + p[1] * cos_y
                pz = p[2]
                dx, dy, dz = obb['size']
                margin = 0.5  # margen de 0.5m
                if (abs(px) <= dx/2 + margin and
                        abs(py) <= dy/2 + margin and
                        abs(pz) <= dz/2 + margin):
                    detected = True
                    break

            if detected:
                e3[cls]['tp'] += 1
            else:
                e3[cls]['fn'] += 1

        n_frames += 1
        if n_frames % 50 == 0:
            print(f'  {n_frames}/{len(label_files)} frames procesados...')

    elapsed = time.time() - t_start
    print(f'\nFrames: {n_frames} | Tiempo: {elapsed:.0f}s')

    # ============== RESULTADOS ==============

    def print_table(name, stats, criterion):
        print()
        print('=' * 80)
        print(f'{name}')
        print(f'Criterio: {criterion}')
        print('=' * 80)
        print(f'  {"Clase":<18} {"GT":>8} {"TP":>8} {"FN":>8} {"Recall":>10}')
        print('  ' + '-' * 60)
        tp_total, fn_total = 0, 0
        for cls, name_c in INSTANCE_CLASSES.items():
            s = stats[cls]
            tp_key = 'tp_recall' if 'tp_recall' in s else 'tp'
            gt = s[tp_key] + s['fn']
            if gt == 0:
                continue
            rec = s[tp_key] / gt * 100
            print(f'  {name_c:<18} {gt:>8} {s[tp_key]:>8} {s["fn"]:>8} {rec:>9.1f}%')
            tp_total += s[tp_key]
            fn_total += s['fn']

        total = tp_total + fn_total
        rec = tp_total / total * 100 if total > 0 else 0
        print('  ' + '-' * 60)
        print(f'  {"TOTAL":<18} {total:>8} {tp_total:>8} {fn_total:>8} {rec:>9.1f}%')

    print_table('ENFOQUE 1 — COVERAGE RECALL', e1,
                'puntos del GT en obs_mask >= 50%')
    print_table('ENFOQUE 2 — CLUSTER MATCH RECALL', e2,
                'un unico cluster cubre >=50% del GT')
    print_table('ENFOQUE 3 — CENTER-IN-OBB RECALL', e3,
                'centroide GT dentro de algún pred OBB')


if __name__ == '__main__':
    main()
