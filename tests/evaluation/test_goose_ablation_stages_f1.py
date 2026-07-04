#!/usr/bin/env python3
"""
Ablation study incremental del pipeline sobre GOOSE val.

Evalúa la contribución acumulada de cada etapa, añadiéndolas una a una:
  A) Patchwork++ base
  B) + Wall Rejection
  C) + Curb Detection
  D) + DBSCAN (pipeline completo)

Métricas por configuración:
  - Por punto (obstáculo/ground): F1, IoU, Precision, Recall (curb=22
    contado como obstáculo)
  - Tiempo por etapa y ms/frame
  - Curb recall específico (label 22)

Los parámetros de DBSCAN se toman del perfil de configuración de GOOSE.

Uso:
    python3 tests/evaluation/test_goose_ablation_stages_f1.py
    python3 tests/evaluation/test_goose_ablation_stages_f1.py --max_frames 100
"""

import argparse
import numpy as np
import glob
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from lidar_pipeline_suite import LidarPipelineSuite, PipelineConfig
from pipeline_params import get_goose_config

# Labels oficiales del proyecto
from data_paths import (
    GOOSE_OBSTACLE_LABELS,
    GOOSE_IGNORE_LABELS,
    GOOSE_CURB_LABEL as CURB_LABEL,
    GOOSE_DATA_ROOT,
)


def make_config(stage: str) -> PipelineConfig:
    """Genera la configuración para cada nivel del ablation incremental."""

    if stage == 'A':  # Patchwork++ base
        cfg = get_goose_config()
        cfg.enable_hybrid_wall_rejection = False
        cfg.enable_curb_detection = False
        cfg.enable_cluster_filtering = False
        return cfg

    if stage == 'B':  # + WR
        cfg = get_goose_config()
        cfg.enable_curb_detection = False
        cfg.enable_cluster_filtering = False
        return cfg

    if stage == 'C':  # + Curb
        cfg = get_goose_config(curb=True)
        cfg.enable_cluster_filtering = False
        return cfg

    if stage == 'D':  # + DBSCAN (usa los defaults de DBSCAN del config)
        cfg = get_goose_config(curb=True)
        return cfg


def evaluate_config(stage_name: str, config: PipelineConfig, label_files, lidar_root, max_frames=None):
    """Evalúa una configuración sobre frames de GOOSE val."""
    pipe = LidarPipelineSuite(config)

    tp, fp, fn = 0, 0, 0
    curb_tp, curb_total = 0, 0
    timing_total_ms = 0
    timing_s1, timing_s2, timing_s3 = 0, 0, 0
    n_frames = 0

    for lf in label_files:
        if max_frames and n_frames >= max_frames:
            break

        stem = Path(lf).stem.replace('_goose', '')
        bf = lidar_root / Path(lf).parent.name / f'{stem}_vls128.bin'
        if not bf.exists():
            continue

        pts = np.fromfile(str(bf), dtype=np.float32).reshape(-1, 4)[:, :3]
        raw = np.fromfile(str(lf), dtype=np.uint32)
        sem = raw & 0xFFFF

        if len(pts) != len(sem):
            n = min(len(pts), len(sem))
            pts = pts[:n]
            sem = sem[:n]

        # GT
        gt_obs = np.isin(sem, GOOSE_OBSTACLE_LABELS)
        valid = ~np.isin(sem, GOOSE_IGNORE_LABELS)
        curb_gt = sem == CURB_LABEL

        # Pipeline
        t0 = time.time()
        if config.enable_cluster_filtering:
            result = pipe.stage3_complete(pts)
        elif config.enable_curb_detection or config.enable_hybrid_wall_rejection:
            # Stage 2 incluye Stage 1 + curb (si activo)
            result = pipe.stage2_complete(pts) if hasattr(pipe, 'stage2_complete') else pipe.stage1_complete(pts)
        else:
            # Vanilla: solo Stage 1 sin WR
            result = pipe.stage1_complete(pts)

        t1 = time.time()
        timing_total_ms += (t1 - t0) * 1000

        # Construir obs_mask
        if 'obs_mask' in result:
            obs_mask = result['obs_mask']
        else:
            # Stage 1 → non-ground = obstáculo
            obs_mask = np.zeros(len(pts), dtype=bool)
            obs_mask[result['nonground_indices']] = True

        # Métricas con valid_mask
        gt_v = gt_obs & valid
        pred_v = obs_mask & valid

        tp += int((gt_v & pred_v).sum())
        fp += int((~gt_v & pred_v).sum())
        fn += int((gt_v & ~pred_v).sum())

        # Curb recall
        n_curb = int(curb_gt.sum())
        if n_curb > 0:
            curb_total += n_curb
            curb_tp += int((curb_gt & obs_mask).sum())

        # Tiempos por etapa (si están disponibles)
        timing_s1 += result.get('timing_ms', 0)
        timing_s2 += result.get('timing_curb_ms', 0)
        timing_s3 += result.get('timing_stage3_ms', 0)

        n_frames += 1

    if n_frames == 0:
        return None

    p = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0
    r = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
    iou = tp / (tp + fp + fn) * 100 if (tp + fp + fn) > 0 else 0
    curb_rec = curb_tp / curb_total * 100 if curb_total > 0 else 0

    return {
        'F1': f1, 'P': p, 'R': r, 'IoU': iou,
        'curb_recall': curb_rec,
        'curb_tp': curb_tp, 'curb_total': curb_total,
        'ms_per_frame': timing_total_ms / n_frames,
        's1_ms': timing_s1 / n_frames,
        's2_ms': timing_s2 / n_frames,
        's3_ms': timing_s3 / n_frames,
        'n_frames': n_frames,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str,
                        default=str(GOOSE_DATA_ROOT) if GOOSE_DATA_ROOT else 'path/to/goose_3d_val')
    parser.add_argument('--max_frames', type=int, default=None)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    label_files = sorted(glob.glob(str(data_dir / 'labels' / 'val' / '**' / '*.label'),
                                    recursive=True))
    lidar_root = data_dir / 'lidar' / 'val'

    print('=' * 100)
    print('ABLATION STUDY — GOOSE val')
    print('=' * 100)
    print(f'  Frames: {len(label_files) if not args.max_frames else args.max_frames}')
    print(f'  DBSCAN: defaults del config (restrictivo)')
    print()

    configs = {
        'A) PW++ vanilla': 'A',
        'B) + Wall Rejection': 'B',
        'C) + Curb Detection': 'C',
        'D) + DBSCAN (completo)': 'D',
    }

    results = {}
    for name, stage in configs.items():
        print(f'Evaluando {name}...')
        config = make_config(stage)
        r = evaluate_config(name, config, label_files, lidar_root, args.max_frames)
        if r:
            results[name] = r
            print(f'  F1={r["F1"]:.2f}% IoU={r["IoU"]:.2f}% '
                  f'CurbR={r["curb_recall"]:.1f}% '
                  f'({r["ms_per_frame"]:.0f} ms/frame)')

    # Tabla resumen
    print()
    print('=' * 100)
    print('RESUMEN — ABLATION GOOSE val')
    print('=' * 100)
    print(f'  {"Config":<28} | {"F1":>7} {"IoU":>7} {"P":>7} {"R":>7} {"dF1":>8} | '
          f'{"CurbR":>7} | {"ms/frame":>9}')
    print('  ' + '-' * 95)

    prev_f1 = None
    for name, r in results.items():
        if prev_f1 is None:
            df1_str = '   -   '
        else:
            df1 = r['F1'] - prev_f1
            df1_str = f'{df1:+.2f}%'
        prev_f1 = r['F1']

        print(f'  {name:<28} | {r["F1"]:>6.2f}% {r["IoU"]:>6.2f}% '
              f'{r["P"]:>6.2f}% {r["R"]:>6.2f}% {df1_str:>8} | '
              f'{r["curb_recall"]:>6.1f}% | {r["ms_per_frame"]:>8.0f}ms')


if __name__ == '__main__':
    main()
