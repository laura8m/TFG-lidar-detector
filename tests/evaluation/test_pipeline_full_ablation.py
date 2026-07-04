#!/usr/bin/env python3
"""
Ablación incremental completa del pipeline con latencia por etapa — KITTI y GOOSE.

Activa las etapas del pipeline de forma acumulativa en cinco configuraciones
(A a E) y mide tanto la calidad de detección como la latencia desglosada por
etapa (Stage 1-4) y total.

Configuraciones:
  A) Solo segmentación de suelo base.
  B) + rechazo de paredes.
  C) + detección de bordillos.
  D) + clustering.
  E) + extracción de cajas orientadas (pipeline completo).

Métricas reportadas:
  - Precision, recall, F1 e IoU de obstáculo (point-wise).
  - Recall de bordillos (porcentaje de bordillos del ground truth detectados).
  - Tiempo de cada etapa por configuración.
  - Latencia total del pipeline y frames por segundo.

Uso:
    python3 tests/evaluation/test_pipeline_full_ablation.py --dataset kitti --seq 08 --n_frames 200
    python3 tests/evaluation/test_pipeline_full_ablation.py --dataset goose --n_frames 200
"""

import argparse, sys, time, glob
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from lidar_pipeline_suite import LidarPipelineSuite, HAS_CPP, HAS_OBB_CPP
from pipeline_params import get_kitti_config, get_goose_config
from data_paths import (get_scan_file, get_label_file, get_velodyne_dir, get_labels_dir,
                        OBSTACLE_LABELS, IGNORE_LABELS, CURB_LABEL,
                        GOOSE_OBSTACLE_LABELS, GOOSE_IGNORE_LABELS, GOOSE_CURB_LABEL,
                        GOOSE_DATA_ROOT)


def make_config(dataset, stage):
    """A/B/C/D/E configuraciones incrementales."""
    if dataset == 'kitti':
        if stage == 'A':
            cfg = get_kitti_config()
            cfg.enable_hybrid_wall_rejection = False
            cfg.enable_curb_detection = False
            cfg.enable_cluster_filtering = False
        elif stage == 'B':
            cfg = get_kitti_config()
            cfg.enable_curb_detection = False
            cfg.enable_cluster_filtering = False
        elif stage == 'C':
            cfg = get_kitti_config(curb=True)
            cfg.enable_cluster_filtering = False
        elif stage == 'D' or stage == 'E':
            cfg = get_kitti_config(curb=True)
        cfg.verbose = False
        return cfg
    else:  # goose
        if stage == 'A':
            cfg = get_goose_config()
            cfg.enable_hybrid_wall_rejection = False
            cfg.enable_curb_detection = False
            cfg.enable_cluster_filtering = False
        elif stage == 'B':
            cfg = get_goose_config()
            cfg.enable_curb_detection = False
            cfg.enable_cluster_filtering = False
        elif stage == 'C':
            cfg = get_goose_config(curb=True)
            cfg.enable_cluster_filtering = False
        elif stage == 'D' or stage == 'E':
            cfg = get_goose_config(curb=True)
        cfg.verbose = False
        return cfg


def iter_frames(dataset, args):
    """Devuelve lista de (pts, lbl_path) para iterar."""
    if dataset == 'kitti':
        vel_dir = get_velodyne_dir(args.seq)
        scan_files = sorted(vel_dir.glob('*.bin'))[:args.n_frames + args.warmup]
        return [(str(bf), get_label_file(args.seq, int(bf.stem), use_curb=True))
                for bf in scan_files]
    else:  # goose
        data_dir = Path(args.data_dir) if args.data_dir else GOOSE_DATA_ROOT
        pattern = str(data_dir / 'lidar' / 'val' / '**' / '*_vls128.bin')
        bin_files = sorted(glob.glob(pattern, recursive=True))[:args.n_frames + args.warmup]
        results = []
        for bf in bin_files:
            stem = Path(bf).stem.replace('_vls128', '')
            lf = data_dir / 'labels' / 'val' / Path(bf).parent.name / f'{stem}_goose.label'
            results.append((bf, str(lf) if lf.exists() else None))
        return results


def evaluate_stage(dataset, stage, frame_list, warmup):
    """Evalúa una configuración A-E sobre los frames dados."""
    cfg = make_config(dataset, stage)
    pipe = LidarPipelineSuite(cfg)

    if dataset == 'kitti':
        obs_labels, ignore_labels, curb_label = OBSTACLE_LABELS, IGNORE_LABELS, CURB_LABEL
    else:
        obs_labels, ignore_labels, curb_label = (GOOSE_OBSTACLE_LABELS,
                                                  GOOSE_IGNORE_LABELS, GOOSE_CURB_LABEL)

    tp, fp, fn = 0, 0, 0
    curb_tp, curb_total = 0, 0
    t_s1, t_s2, t_s3, t_s4 = [], [], [], []

    for i, (bf, lf) in enumerate(frame_list):
        pts = np.fromfile(str(bf), dtype=np.float32).reshape(-1, 4)[:, :3]
        lbl = None
        if lf:
            raw = np.fromfile(str(lf), dtype=np.uint32)
            lbl = raw & 0xFFFF
            n = min(len(pts), len(lbl))
            pts, lbl = pts[:n], lbl[:n]

        N = len(pts)
        t_a = time.perf_counter()

        # Stage 1
        r1 = pipe.stage1_complete(pts)
        t_b = time.perf_counter()
        obs_mask = np.zeros(N, dtype=bool)
        obs_mask[r1['nonground_indices']] = True
        ground_mask = ~obs_mask

        # Stage 2 (si activo)
        if cfg.enable_curb_detection:
            curb_mask = pipe.detect_curbs(pts, ground_mask)
            obs_mask |= curb_mask
            ground_mask = ~obs_mask
        else:
            curb_mask = np.zeros(N, dtype=bool)
        t_c = time.perf_counter()

        # Stage 3 (si activo)
        r2 = {**r1, 'obs_mask': obs_mask, 'ground_mask': ground_mask, 'curb_mask': curb_mask}
        if cfg.enable_cluster_filtering:
            r3 = pipe.stage3_cluster_filtering(pts, r2)
        else:
            r3 = r2
        t_d = time.perf_counter()

        # Stage 4 (solo si stage == 'E')
        if stage == 'E' and cfg.enable_cluster_filtering:
            _ = pipe.stage4_extract_obbs(pts, stage3_result=r3)
        t_e = time.perf_counter()

        if i < warmup:
            continue

        t_s1.append((t_b - t_a) * 1000)
        t_s2.append((t_c - t_b) * 1000)
        t_s3.append((t_d - t_c) * 1000)
        t_s4.append((t_e - t_d) * 1000)

        # Métricas sobre obs_mask
        if lbl is not None:
            gt_obs = np.isin(lbl, obs_labels)
            valid = ~np.isin(lbl, ignore_labels)
            g, p = gt_obs & valid, obs_mask & valid
            tp += int(np.sum(g & p))
            fp += int(np.sum(~g & p))
            fn += int(np.sum(g & ~p))
            curb_zone = (lbl == curb_label)
            nc = int(curb_zone.sum())
            curb_total += nc
            curb_tp += int(np.sum(curb_zone & obs_mask))

    prec = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    iou = tp / (tp + fp + fn) * 100 if (tp + fp + fn) > 0 else 0
    cr = curb_tp / curb_total * 100 if curb_total > 0 else 0

    ms_s1 = float(np.mean(t_s1)) if t_s1 else 0
    ms_s2 = float(np.mean(t_s2)) if t_s2 else 0
    ms_s3 = float(np.mean(t_s3)) if t_s3 else 0
    ms_s4 = float(np.mean(t_s4)) if t_s4 else 0
    ms_total = ms_s1 + ms_s2 + ms_s3 + ms_s4

    return {
        'f1': f1, 'p': prec, 'r': rec, 'iou': iou, 'cr': cr,
        's1': ms_s1, 's2': ms_s2, 's3': ms_s3, 's4': ms_s4,
        'total': ms_total, 'fps': 1000.0 / max(ms_total, 1e-3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['kitti', 'goose'], required=True)
    ap.add_argument('--seq', type=str, default='08')
    ap.add_argument('--n_frames', type=int, default=200)
    ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('--data_dir', default=None,
                    help='Override de GOOSE_DATA_ROOT (solo dataset=goose)')
    args = ap.parse_args()

    print('=' * 100)
    print(f'ABLATION INCREMENTAL FULL (A→E) — {args.dataset.upper()}')
    print('=' * 100)
    print(f'  Aceleradores activos: '
          f'curb_cpp={HAS_CPP}, obb_cpp={HAS_OBB_CPP}')
    print(f'  Frames: {args.n_frames} + {args.warmup} warmup')

    frame_list = iter_frames(args.dataset, args)
    if not frame_list:
        print('ERROR: no se encontraron frames')
        return
    print(f'  Total scans: {len(frame_list)}')

    print(f"\n  {'Config':<35} | {'F1':>6} {'P':>6} {'R':>6} {'IoU':>6} {'CurbR':>6} | "
          f"{'S1':>6} {'S2':>6} {'S3':>6} {'S4':>6} {'Total':>7} {'FPS':>5}")
    print('  ' + '-' * 115)

    configs = {
        'A': 'A) PW++ vanilla',
        'B': 'B) + Wall Rejection',
        'C': 'C) + Curb Detection',
        'D': 'D) + DBSCAN clustering',
        'E': 'E) + OBB extraction (FULL)',
    }

    results = {}
    for stage, label in configs.items():
        t0 = time.time()
        r = evaluate_stage(args.dataset, stage, frame_list, args.warmup)
        elapsed = time.time() - t0
        results[stage] = r
        marker = ' ✅' if r['fps'] >= 10.0 else ''
        print(f"  {label:<35} | {r['f1']:>5.1f}% {r['p']:>5.1f}% {r['r']:>5.1f}% "
              f"{r['iou']:>5.1f}% {r['cr']:>5.1f}% | "
              f"{r['s1']:>5.1f} {r['s2']:>5.1f} {r['s3']:>5.1f} {r['s4']:>5.1f} "
              f"{r['total']:>6.1f}ms {r['fps']:>4.1f}Hz{marker}")

    # Pipeline completo (config E) — destacar
    r = results['E']
    print()
    print(f'  → Pipeline completo S1-S4: {r["total"]:.1f} ms = {r["fps"]:.1f} Hz '
          f'({"✅ TIEMPO REAL" if r["fps"] >= 10 else "❌ NO 10 Hz"})')


if __name__ == '__main__':
    main()
