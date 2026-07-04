#!/usr/bin/env python3
"""
Estudio de ablacion de las etapas del pipeline de deteccion de obstaculos.

Mide el impacto incremental de cada etapa sobre la deteccion, calculando
metricas por punto (precision, recall, F1, IoU) y tiempos de ejecucion por
etapa para cada configuracion.

Configuraciones evaluadas:
  A) Segmentacion de suelo Patchwork++ sin mejoras
  B) + Rechazo de paredes
  C) + Deteccion de bordillos
  D) Pipeline completo (añade clustering DBSCAN)

Protocolo: SemanticKITTI con etiquetas de bordillo mapeadas.

Uso:
    python3 tests/evaluation/test_kitti_ablation_stages_f1.py --seq 08 --stride 5
    python3 tests/evaluation/test_kitti_ablation_stages_f1.py --stride 10 --seq 00 04
"""

import sys
import numpy as np
from pathlib import Path
import argparse
import time

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from lidar_pipeline_suite import LidarPipelineSuite, HAS_CPP
from pipeline_params import get_kitti_config
from data_paths import (get_scan_file, get_label_file, get_velodyne_dir, get_labels_dir,
                        VELODYNE_ROOT, OBSTACLE_LABELS, IGNORE_LABELS)

SEMANTICKITTI_TRAIN = ['00', '01', '02', '03', '04', '05', '06', '07', '09', '10']
SEMANTICKITTI_VAL = ['08']


def discover_scan_ids(seq, stride=5, use_curb=True):
    """Descubre frames disponibles para una secuencia (con .bin y .label)."""
    vel_dir = get_velodyne_dir(seq)
    lab_dir = get_labels_dir(seq, use_curb=use_curb)
    if not vel_dir.exists() or not lab_dir.exists():
        return []
    vel_ids = {int(f.stem) for f in vel_dir.glob('*.bin')}
    lab_ids = {int(f.stem) for f in lab_dir.glob('*.label')}
    return sorted(vel_ids & lab_ids)[::stride]


def load_frames(seqs, stride, use_curb=True):
    """Carga rutas de .bin y .label para todas las secuencias."""
    frames = []
    for seq in seqs:
        sids = discover_scan_ids(seq, stride, use_curb=use_curb)
        for sid in sids:
            bf = str(get_scan_file(seq, sid))
            lf = str(get_label_file(seq, sid, use_curb=use_curb))
            frames.append((bf, lf))
    return frames


def evaluate(pipe, frames):
    """
    Ejecuta el pipeline en todos los frames y mide metricas + timing.

    Returns:
        prec, rec, f1, iou: metricas globales (%)
        timing_avg: dict con tiempos medios por stage (ms)
    """
    tp, fp, fn = 0, 0, 0
    timings = []

    for bf, lf in frames:
        pts = np.fromfile(bf, dtype=np.float32).reshape(-1, 4)[:, :3]
        lbl = np.fromfile(lf, dtype=np.uint32) & 0xFFFF

        gt = np.isin(lbl, OBSTACLE_LABELS)
        valid = ~np.isin(lbl, IGNORE_LABELS)

        # Medir timing total del pipeline
        t0 = time.time()
        r = pipe.stage3_complete(pts)
        t_total = (time.time() - t0) * 1000

        obs = r['obs_mask']
        g = gt & valid
        p = obs & valid
        tp += int(np.sum(g & p))
        fp += int(np.sum(~g & p))
        fn += int(np.sum(g & ~p))

        # Recoger tiempos por stage del resultado
        timings.append({
            'stage1': r.get('timing_ms', 0),
            'stage2': r.get('timing_stage2_ms', 0),
            'stage3': r.get('timing_stage3_ms', 0),
            'total': t_total,
        })

    prec = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
    iou = tp / (tp + fp + fn) * 100 if (tp + fp + fn) > 0 else 0

    # Tiempos medios
    timing_avg = {k: np.mean([t[k] for t in timings]) for k in timings[0]} if timings else {}

    return prec, rec, f1, iou, timing_avg


def main():
    parser = argparse.ArgumentParser(
        description='Ablation study de stages del pipeline (metricas + timing)')
    parser.add_argument('--stride', type=int, default=5)
    parser.add_argument('--seq', nargs='*', default=None,
                        help='Secuencias especificas (default: todas)')
    parser.add_argument('--use_original_labels', action='store_true',
                        help='Usar labels originales SemanticKITTI (sin curb=3)')
    args = parser.parse_args()

    if args.seq:
        train_seqs = [s for s in args.seq if s in SEMANTICKITTI_TRAIN]
        val_seqs = [s for s in args.seq if s in SEMANTICKITTI_VAL]
        if not val_seqs:
            val_seqs = []
    else:
        train_seqs = SEMANTICKITTI_TRAIN
        val_seqs = SEMANTICKITTI_VAL

    print("=" * 100)
    print("ABLATION STUDY — STAGES DEL PIPELINE (metricas + timing)")
    print("=" * 100)
    print(f"\nAceleracion C++: {'SI' if HAS_CPP else 'NO (Python fallback)'}")

    # Cargar datos
    print(f"\nCargando datos (stride={args.stride})...")
    use_curb = not args.use_original_labels
    train_frames = load_frames(train_seqs, args.stride, use_curb=use_curb)
    val_frames = load_frames(val_seqs, args.stride, use_curb=use_curb) if val_seqs else []
    print(f"  Train: {len(train_frames)} frames ({train_seqs})")
    if val_frames:
        print(f"  Val:   {len(val_frames)} frames ({val_seqs})")

    # --- Configuraciones a evaluar ---

    # A) Solo segmentacion de suelo, sin mejoras
    cfg_a = get_kitti_config()
    cfg_a.enable_hybrid_wall_rejection = False
    cfg_a.enable_curb_detection = False
    cfg_a.enable_cluster_filtering = False

    # B) PW++ + WR
    cfg_b = get_kitti_config()
    cfg_b.enable_curb_detection = False
    cfg_b.enable_cluster_filtering = False

    # C) Anade deteccion de bordillos (sin DBSCAN, para medir su impacto aislado)
    cfg_c = get_kitti_config(curb=True)
    cfg_c.enable_cluster_filtering = False

    # D) Pipeline completo (añade clustering DBSCAN)
    configs = [
        ("A) PW++ vanilla",              cfg_a),
        ("B) + Wall Rejection",          cfg_b),
        ("C) + Curb Detection",          cfg_c),
        ("D) + DBSCAN (pipeline completo)", get_kitti_config(curb=True)),
    ]

    # --- Evaluar ---
    header = (f"  {'Config':40s} | {'P':>7s} {'R':>7s} {'F1':>7s} {'dF1':>7s} {'IoU':>7s}"
              f" | {'S1':>6s} {'S2':>6s} {'S3':>6s} {'Total':>7s}")
    sep = f"  {'-' * 105}"

    for split_name, frames in [("TRAIN", train_frames), ("VAL", val_frames)]:
        if not frames:
            continue
        print(f"\n--- {split_name} ({len(frames)} frames) ---")
        print(header)
        print(sep)

        t0 = time.time()
        prev_f1 = None
        for name, cfg in configs:
            cfg.verbose = False
            pipe = LidarPipelineSuite(cfg)
            prec, rec, f1, iou, timing = evaluate(pipe, frames)
            s1 = timing.get('stage1', 0)
            s2 = timing.get('stage2', 0)
            s3 = timing.get('stage3', 0)
            total = timing.get('total', 0)
            df1 = f"{f1 - prev_f1:+6.2f}%" if prev_f1 is not None else "     -"
            prev_f1 = f1
            print(f"  {name:40s} | {prec:6.1f}% {rec:6.1f}% {f1:6.1f}% {df1:>7s} {iou:6.1f}%"
                  f" | {s1:5.0f}ms {s2:5.0f}ms {s3:5.0f}ms {total:6.0f}ms")
        elapsed = time.time() - t0
        print(f"\n  Tiempo total evaluacion: {elapsed:.0f}s")

    print(f"\n{'=' * 105}")


if __name__ == '__main__':
    main()