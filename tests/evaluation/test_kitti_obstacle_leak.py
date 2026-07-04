#!/usr/bin/env python3
"""
Ablación de la segmentación de suelo (Stage 1) en KITTI.

Compara Patchwork++ a secas frente a Patchwork++ con rechazo de paredes,
midiendo el impacto sobre la separación suelo/obstáculo.

Qué evalúa:
- Segmentación de suelo: precision, recall, F1, IoU.
- Obstacle leak: puntos de obstáculo real clasificados como suelo (situación peligrosa).
- Detección de obstáculos (no-suelo = obstáculo): precision, recall, F1, IoU.
- Origen de los falsos positivos desglosado por clase de suelo del ground truth.
- Tiempo de ejecución por frame.

Uso:
    python3 tests/evaluation/test_kitti_obstacle_leak.py
    python3 tests/evaluation/test_kitti_obstacle_leak.py --seq 08 --n_frames 100 --stride 5
"""

import sys
import numpy as np
from pathlib import Path
import argparse
import time

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from lidar_pipeline_suite import LidarPipelineSuite
from pipeline_params import get_kitti_config
from data_paths import (get_scan_file, get_label_file, get_sequence_info,
                        OBSTACLE_LABELS, GROUND_LABELS, IGNORE_LABELS)


def load_kitti_scan(scan_id, seq):
    scan_file = get_scan_file(seq, scan_id)
    points = np.fromfile(scan_file, dtype=np.float32).reshape(-1, 4)[:, :3]
    label_file = get_label_file(seq, scan_id)
    if label_file.exists():
        labels = np.fromfile(label_file, dtype=np.uint32)
        semantic_labels = labels & 0xFFFF
    else:
        semantic_labels = np.zeros(len(points), dtype=np.uint32)
    return points, semantic_labels


def get_gt_ground_mask(semantic_labels):
    """Máscara de puntos que son ground real."""
    mask = np.zeros(len(semantic_labels), dtype=bool)
    for label in GROUND_LABELS:
        mask |= (semantic_labels == label)
    return mask


# Nombres legibles de las clases ground para análisis de origen de FPs
GROUND_LABEL_NAMES = {
    40: 'road',
    44: 'parking',
    48: 'sidewalk',
    49: 'other-ground',
    60: 'lane-marking',
    72: 'terrain',
}


def get_gt_obstacle_mask(semantic_labels):
    """Máscara de puntos que son obstáculo real."""
    mask = np.zeros(len(semantic_labels), dtype=bool)
    for label in OBSTACLE_LABELS:
        mask |= (semantic_labels == label)
    return mask


def get_valid_mask(semantic_labels):
    """Máscara de puntos válidos (excluye unlabeled, outlier, other-structure, other-object)"""
    mask = np.ones(len(semantic_labels), dtype=bool)
    for label in IGNORE_LABELS:
        mask &= (semantic_labels != label)
    return mask


def compute_metrics(gt_mask, pred_mask, valid_mask=None):
    if valid_mask is not None:
        gt_mask = gt_mask & valid_mask
        pred_mask = pred_mask & valid_mask
    tp = int(np.sum(gt_mask & pred_mask))
    fp = int(np.sum((~gt_mask) & pred_mask))
    fn = int(np.sum(gt_mask & (~pred_mask)))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    return {'precision': precision, 'recall': recall, 'f1': f1, 'iou': iou,
            'tp': tp, 'fp': fp, 'fn': fn}


# ========================================
# CONFIGURACIONES
# ========================================

_cfg_vanilla = get_kitti_config()
_cfg_vanilla.enable_hybrid_wall_rejection = False

_cfg_wr = get_kitti_config()

CONFIGS = {
    'Patchwork++ vanilla': _cfg_vanilla,
    'PW++ + Wall Rejection': _cfg_wr,
}


# ========================================
# TEST
# ========================================

def test_sequence(seq, n_frames, scan_start, stride=1):
    info = get_sequence_info(seq)
    velodyne_dir = info['data_dir'] / 'velodyne'
    scan_files = sorted(velodyne_dir.glob('*.bin'))
    all_scan_ids = [int(f.stem) for f in scan_files]

    # Aplicar scan_start, stride y n_frames
    all_scan_ids = [s for s in all_scan_ids if s >= scan_start]
    all_scan_ids = all_scan_ids[::stride]
    if n_frames > 0:
        all_scan_ids = all_scan_ids[:n_frames]

    print("\n" + "=" * 100)
    print(f"SECUENCIA {seq} | {len(all_scan_ids)} frames (stride={stride})")
    print("=" * 100)

    # Acumuladores por configuración (TP/FP/FN/TN raw)
    gnd_accum = {name: {'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0} for name in CONFIGS}
    obs_leak_accum = {name: {'leaked': 0, 'total_obs': 0} for name in CONFIGS}
    obs_accum = {name: {'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0} for name in CONFIGS}
    timing_s1 = {name: [] for name in CONFIGS}
    # Desglose de FP-obs (puntos predichos como obstáculo siendo ground GT) por
    # clase ground: para entender qué clases ground se sobre-clasifican como obstáculo
    fp_by_class = {name: {lbl: 0 for lbl in GROUND_LABEL_NAMES} for name in CONFIGS}

    for i, scan_id in enumerate(all_scan_ids):
        pts, labels = load_kitti_scan(scan_id, seq)
        gt_ground = get_gt_ground_mask(labels)
        gt_obs = get_gt_obstacle_mask(labels)
        valid_mask = get_valid_mask(labels)

        if (i + 1) % 50 == 0 or i == 0:
            print(f"  Frame {i+1}/{len(all_scan_ids)} (scan {scan_id})")

        for name, config in CONFIGS.items():
            pipeline = LidarPipelineSuite(config)

            # --- Stage 1 ---
            t1 = time.time()
            r1 = pipeline.stage1_complete(pts)
            t1_end = time.time()
            timing_s1[name].append((t1_end - t1) * 1000)

            # Máscara de ground predicha por Stage 1
            pred_ground = np.zeros(len(pts), dtype=bool)
            pred_ground[r1['ground_indices']] = True

            # Métricas ground segmentation (solo puntos válidos)
            m_gnd = compute_metrics(gt_ground, pred_ground, valid_mask)
            gnd_accum[name]['tp'] += m_gnd['tp']
            gnd_accum[name]['fp'] += m_gnd['fp']
            gnd_accum[name]['fn'] += m_gnd['fn']
            # TN ground = puntos no-ground GT predichos como no-ground (= obstáculo TP)
            gnd_accum[name]['tn'] += int(np.sum(~gt_ground & ~pred_ground & valid_mask))

            # Obstacle leak: obstáculos GT que Stage 1 clasifica como ground (solo válidos)
            obs_in_ground = int(np.sum(gt_obs & pred_ground & valid_mask))
            obs_leak_accum[name]['leaked'] += obs_in_ground
            obs_leak_accum[name]['total_obs'] += int((gt_obs & valid_mask).sum())

            # Métricas de detección de obstáculos (non-ground = obstáculo)
            pred_obs = ~pred_ground
            m_obs = compute_metrics(gt_obs, pred_obs, valid_mask)
            obs_accum[name]['tp'] += m_obs['tp']
            obs_accum[name]['fp'] += m_obs['fp']
            obs_accum[name]['fn'] += m_obs['fn']
            # TN obstáculo = ground GT correctamente identificado como ground
            obs_accum[name]['tn'] += int(np.sum(~gt_obs & ~pred_obs & valid_mask))

            # Desglose de FPs por clase ground (qué tipo de ground se sobre-clasifica)
            fp_mask = pred_obs & ~gt_obs & valid_mask
            for lbl in GROUND_LABEL_NAMES:
                fp_by_class[name][lbl] += int(np.sum(fp_mask & (labels == lbl)))

            n_walls = len(r1.get('rejected_walls', []))
            if (i + 1) % 50 == 0 or i == 0:
                print(f"    {name:<30} | gnd P={100*m_gnd['precision']:.1f}% R={100*m_gnd['recall']:.1f}% | "
                      f"leak={obs_in_ground} | obs F1={100*m_obs['f1']:.1f}% | walls={n_walls} | "
                      f"{timing_s1[name][-1]:.0f}ms")

    # ========================================
    # RESUMEN
    # ========================================
    print(f"\n{'='*100}")
    print(f"RESUMEN SECUENCIA {seq} ({len(all_scan_ids)} frames, stride={stride})")
    print(f"{'='*100}")

    # --- Ground Segmentation ---
    print(f"\n  GROUND SEGMENTATION (Stage 1)")
    print(f"  {'Config':<30} {'Gnd P':>8} {'Gnd R':>8} {'Gnd F1':>8} {'Gnd IoU':>9} {'Obs Leak':>10} {'Leak %':>8}")
    print(f"  {'-'*90}")

    for name in CONFIGS:
        g = gnd_accum[name]
        p = g['tp'] / (g['tp'] + g['fp']) if (g['tp'] + g['fp']) > 0 else 0
        r = g['tp'] / (g['tp'] + g['fn']) if (g['tp'] + g['fn']) > 0 else 0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
        iou = g['tp'] / (g['tp'] + g['fp'] + g['fn']) if (g['tp'] + g['fp'] + g['fn']) > 0 else 0
        leak = obs_leak_accum[name]
        leak_pct = 100 * leak['leaked'] / leak['total_obs'] if leak['total_obs'] > 0 else 0
        print(f"  {name:<30} {100*p:>7.1f}% {100*r:>7.1f}% {100*f1:>7.1f}% {100*iou:>8.1f}% {leak['leaked']:>10} {leak_pct:>7.1f}%")

    # --- Obstacle Detection (non-ground = obstáculo) ---
    print(f"\n  DETECCIÓN DE OBSTÁCULOS (non-ground = obstáculo)")
    print(f"  {'Config':<30} {'Obs P':>8} {'Obs R':>8} {'Obs F1':>8} {'Obs IoU':>8} {'FP':>10} {'FN':>10}")
    print(f"  {'-'*90}")

    for name in CONFIGS:
        o = obs_accum[name]
        p = o['tp'] / (o['tp'] + o['fp']) if (o['tp'] + o['fp']) > 0 else 0
        r = o['tp'] / (o['tp'] + o['fn']) if (o['tp'] + o['fn']) > 0 else 0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
        iou = o['tp'] / (o['tp'] + o['fp'] + o['fn']) if (o['tp'] + o['fp'] + o['fn']) > 0 else 0
        print(f"  {name:<30} {100*p:>7.1f}% {100*r:>7.1f}% {100*f1:>7.1f}% {100*iou:>7.1f}% {o['fp']:>10} {o['fn']:>10}")

    # --- Confusion Matrix raw counts ---
    print(f"\n  MATRIZ DE CONFUSIÓN — recuento absoluto (sobre puntos válidos)")
    print(f"  {'Config':<30} {'TP_obs':>12} {'FP_obs':>12} {'FN_obs':>12} {'TN_obs':>12} {'Total':>14}")
    print(f"  {'-'*100}")
    for name in CONFIGS:
        o = obs_accum[name]
        total = o['tp'] + o['fp'] + o['fn'] + o['tn']
        print(f"  {name:<30} {o['tp']:>12} {o['fp']:>12} {o['fn']:>12} {o['tn']:>12} {total:>14}")

    # --- FP por clase ground (qué se sobre-clasifica como obstáculo) ---
    print(f"\n  ORIGEN DE LOS FALSE POSITIVES (FP_obs por clase ground GT)")
    print(f"  Qué porcentaje de cada clase ground se predice erróneamente como obstáculo")
    header = f"  {'Config':<30}"
    for lbl in GROUND_LABEL_NAMES:
        header += f" {GROUND_LABEL_NAMES[lbl]:>14}"
    header += f" {'Total FP':>12}"
    print(header)
    print(f"  {'-'*150}")
    for name in CONFIGS:
        row = f"  {name:<30}"
        total = sum(fp_by_class[name].values())
        for lbl in GROUND_LABEL_NAMES:
            n = fp_by_class[name][lbl]
            pct = 100 * n / total if total > 0 else 0
            row += f" {n:>7,} ({pct:>4.1f}%)"
        row += f" {total:>12,}"
        print(row)

    # --- Timing ---
    print(f"\n  TIMING (ms/frame sobre {len(all_scan_ids)} frames)")
    print(f"  {'Config':<30} {'Media':>10} {'Mediana':>10} {'p95':>10}")
    print(f"  {'-'*65}")
    for name in CONFIGS:
        ts = np.array(timing_s1[name])
        print(f"  {name:<30} {ts.mean():>9.2f} {np.median(ts):>9.2f} {np.percentile(ts, 95):>9.2f}")

    return {
        'ground': gnd_accum,
        'obs_leak': obs_leak_accum,
        'obs': obs_accum,
        'timing_s1': timing_s1,
    }


def main():
    parser = argparse.ArgumentParser(description='Ablacion Stage 1: Patchwork++ con y sin rechazo de paredes')
    parser.add_argument('--seq', type=str, default='both', choices=['00', '04', '08', 'both'])
    parser.add_argument('--n_frames', type=int, default=0, help='Numero de frames (0=todos)')
    parser.add_argument('--scan_start', type=int, default=0)
    parser.add_argument('--stride', type=int, default=1)
    args = parser.parse_args()

    seqs = ['04', '00'] if args.seq == 'both' else [args.seq]
    all_results = {}

    for seq in seqs:
        all_results[seq] = test_sequence(seq, args.n_frames, args.scan_start, args.stride)

    # Resumen global si hay ambas secuencias
    if len(seqs) > 1:
        print("\n" + "=" * 100)
        print("RESUMEN GLOBAL (ambas secuencias)")
        print("=" * 100)

        print(f"\n  {'Config':<30} {'Mean Gnd F1':>12} {'Mean Obs F1':>12} {'Mean Leak%':>12} {'Mean S1 ms':>12}")
        print(f"  {'-'*80}")

        for name in CONFIGS:
            gnd_f1s = []
            obs_f1s = []
            leak_pcts = []
            s1_means = []

            for seq in seqs:
                res = all_results[seq]
                g = res['ground'][name]
                p = g['tp'] / (g['tp'] + g['fp']) if (g['tp'] + g['fp']) > 0 else 0
                r = g['tp'] / (g['tp'] + g['fn']) if (g['tp'] + g['fn']) > 0 else 0
                gnd_f1s.append(2 * p * r / (p + r) if (p + r) > 0 else 0)

                o = res['obs'][name]
                p = o['tp'] / (o['tp'] + o['fp']) if (o['tp'] + o['fp']) > 0 else 0
                r = o['tp'] / (o['tp'] + o['fn']) if (o['tp'] + o['fn']) > 0 else 0
                obs_f1s.append(2 * p * r / (p + r) if (p + r) > 0 else 0)

                lk = res['obs_leak'][name]
                leak_pcts.append(100 * lk['leaked'] / lk['total_obs'] if lk['total_obs'] > 0 else 0)

                s1_means.append(np.mean(res['timing_s1'][name]))

            print(f"  {name:<30} {100*np.mean(gnd_f1s):>11.1f}% {100*np.mean(obs_f1s):>11.1f}% "
                  f"{np.mean(leak_pcts):>11.1f}% {np.mean(s1_means):>11.1f}ms")


if __name__ == '__main__':
    main()
