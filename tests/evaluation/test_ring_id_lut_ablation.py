#!/usr/bin/env python3
"""
Ablation: ring_id por discretización LINEAL vs LUT EMPÍRICA del reparto angular.

Compara CurbRecall y F1 obs/ground entre las dos estrategias de asignación de
ring_id sobre los mismos frames:

  A) Lineal:     ring_id = floor((α_up - α) / Δα_FOV · N_rings)
                 Asume reparto angular uniforme. Correcto en HDL-64E (KITTI),
                 incorrecto en VLS-128 (GOOSE) donde el reparto es no uniforme.

  B) LUT:        ring_id = arg min_k |α - α_k|, con {α_k} descubierto desde
                 los datos vía detección de picos en el histograma de elevación.

Hipótesis: en GOOSE (VLS-128) la LUT empírica debe mejorar CurbRecall sin
degradar el F1. En KITTI (HDL-64E ≈ uniforme) los dos métodos deben dar
resultados prácticamente idénticos.

Uso:
    python3 tests/evaluation/test_ring_id_lut_ablation.py --dataset goose --stride 5
    python3 tests/evaluation/test_ring_id_lut_ablation.py --dataset kitti --seq 08 --stride 5
    python3 tests/evaluation/test_ring_id_lut_ablation.py --dataset goose --max_frames 50
"""

import sys
import os
import time
import argparse
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from lidar_pipeline_suite import LidarPipelineSuite
from pipeline_params import get_kitti_config, get_goose_config
from data_paths import (
    get_scan_file, get_label_file, get_velodyne_dir, get_labels_dir,
    OBSTACLE_LABELS, CURB_LABEL,
    GOOSE_OBSTACLE_LABELS, GOOSE_CURB_LABEL,
    get_goose_scenarios, get_goose_frames,
)


# Silencia warnings de calibración para mantener output limpio
warnings.filterwarnings("ignore", message="discover_beam_elevations")


def _load_kitti_frame(seq, scan_id):
    pts = np.fromfile(str(get_scan_file(seq, scan_id)), dtype=np.float32).reshape(-1, 4)[:, :3]
    lbl = np.fromfile(str(get_label_file(seq, scan_id, use_curb=True)), dtype=np.uint32) & 0xFFFF
    N = min(len(pts), len(lbl))
    return pts[:N], lbl[:N]


def _load_goose_frame(bin_path, label_path):
    pts = np.fromfile(str(bin_path), dtype=np.float32).reshape(-1, 4)[:, :3]
    lbl = np.fromfile(str(label_path), dtype=np.uint32) & 0xFFFF
    N = min(len(pts), len(lbl))
    return pts[:N], lbl[:N]


def evaluate(cfg, frame_iter, dataset, max_frames=None):
    """Procesa una lista perezosa de frames y devuelve métricas agregadas."""
    pipe = LidarPipelineSuite(cfg)

    if dataset == "kitti":
        obs_labels = set(int(x) for x in OBSTACLE_LABELS)
        curb_label = int(CURB_LABEL)
    else:
        obs_labels = set(int(x) for x in GOOSE_OBSTACLE_LABELS)
        curb_label = int(GOOSE_CURB_LABEL)

    n_gt_curb = tp_curb = 0
    tp = fp = fn = 0
    t_total = 0.0
    n_frames = 0

    for idx, (pts, lbl) in enumerate(frame_iter):
        if max_frames is not None and idx >= max_frames:
            break

        t0 = time.time()
        result = pipe.stage3_complete(pts)
        t_total += time.time() - t0

        N = len(pts)
        obs_mask = result["obs_mask"]
        curb_mask = result.get("curb_mask", np.zeros(N, dtype=bool))

        gt_curb = lbl == curb_label
        gt_obs = np.isin(lbl, list(obs_labels))

        n_gt_curb += int(gt_curb.sum())
        tp_curb += int((curb_mask & gt_curb).sum())

        tp += int((obs_mask & gt_obs).sum())
        fp += int((obs_mask & ~gt_obs).sum())
        fn += int((~obs_mask & gt_obs).sum())
        n_frames += 1

    curb_recall = tp_curb / max(n_gt_curb, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return {
        "n_frames": n_frames,
        "curb_recall": curb_recall,
        "tp_curb": tp_curb,
        "n_gt_curb": n_gt_curb,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "avg_ms": 1000.0 * t_total / max(n_frames, 1),
    }


def build_frame_iter(args):
    """Devuelve (lista de pares (bin_path, label_path), cfg_factory)."""
    if args.dataset == "kitti":
        vel = get_velodyne_dir(args.seq)
        lab = get_labels_dir(args.seq, use_curb=True)
        if not vel.exists() or not lab.exists():
            raise FileNotFoundError(
                f"Datos KITTI no encontrados: {vel} / {lab}. "
                "Configura KITTI_DATA_ROOT o config/data_paths.yaml."
            )
        ids = sorted({int(f.stem) for f in vel.glob("*.bin")} &
                     {int(f.stem) for f in lab.glob("*.label")})[::args.stride]
        pairs = [(get_scan_file(args.seq, i),
                  get_label_file(args.seq, i, use_curb=True)) for i in ids]
        cfg_factory = get_kitti_config
        loader = lambda b, l: _load_kitti_frame_from_paths(b, l)
    else:
        scenarios = [args.scenario] if args.scenario else get_goose_scenarios("val")
        if not scenarios:
            raise FileNotFoundError(
                "No se encontraron escenarios GOOSE. Configura GOOSE_DATA_ROOT."
            )
        pairs = []
        for sc in scenarios:
            sc_frames = [f for f in get_goose_frames(sc, "val") if "label" in f]
            for f in sc_frames[::args.stride]:
                pairs.append((f["bin"], f["label"]))
        cfg_factory = get_goose_config
        loader = lambda b, l: _load_goose_frame(b, l)

    def gen():
        for b, l in pairs:
            yield loader(b, l)

    return gen, len(pairs), cfg_factory


def _load_kitti_frame_from_paths(bin_path, label_path):
    pts = np.fromfile(str(bin_path), dtype=np.float32).reshape(-1, 4)[:, :3]
    lbl = np.fromfile(str(label_path), dtype=np.uint32) & 0xFFFF
    N = min(len(pts), len(lbl))
    return pts[:N], lbl[:N]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=["kitti", "goose"], default="goose",
                        help="Dataset a evaluar (default: goose, donde la mejora es mayor)")
    parser.add_argument("--seq", default="08", help="Secuencia KITTI (default: 08)")
    parser.add_argument("--scenario", default=None,
                        help="Escenario GOOSE concreto (default: todos los val)")
    parser.add_argument("--stride", type=int, default=5,
                        help="Procesar 1 de cada N frames (default: 5)")
    parser.add_argument("--max_frames", type=int, default=None,
                        help="Tope de frames a procesar (default: sin límite)")
    args = parser.parse_args()

    gen_fn, n_total, cfg_factory = build_frame_iter(args)
    n_eval = min(n_total, args.max_frames) if args.max_frames else n_total

    print("=" * 70)
    print(f"Ablation ring_id: LINEAL vs LUT empírica")
    print(f"Dataset: {args.dataset.upper()}", end="")
    if args.dataset == "kitti":
        print(f"  |  seq={args.seq}")
    else:
        print(f"  |  scenario={'all val' if args.scenario is None else args.scenario}")
    print(f"Stride: {args.stride}  |  Frames a procesar: {n_eval}/{n_total}")
    print("=" * 70)

    # === A) Discretización LINEAL ===
    cfg_lin = cfg_factory(curb=True, dbscan=False, verbose=False)
    cfg_lin.use_empirical_ring_lut = False
    print("\n[A] ring_id LINEAL (línea base, asume reparto angular uniforme)")
    res_lin = evaluate(cfg_lin, gen_fn(), args.dataset, args.max_frames)
    print(f"    Frames           : {res_lin['n_frames']}")
    print(f"    CurbRecall       : {100*res_lin['curb_recall']:.2f}% "
          f"({res_lin['tp_curb']:,} / {res_lin['n_gt_curb']:,})")
    print(f"    F1 obs/ground    : {100*res_lin['f1']:.2f}% "
          f"(P={100*res_lin['precision']:.2f}%, R={100*res_lin['recall']:.2f}%)")
    print(f"    Tiempo medio     : {res_lin['avg_ms']:.1f} ms/frame")

    # === B) LUT empírica ===
    cfg_lut = cfg_factory(curb=True, dbscan=False, verbose=False)
    cfg_lut.use_empirical_ring_lut = True
    print("\n[B] ring_id LUT EMPÍRICA (descubre el reparto angular real)")
    res_lut = evaluate(cfg_lut, gen_fn(), args.dataset, args.max_frames)
    print(f"    Frames           : {res_lut['n_frames']}")
    print(f"    CurbRecall       : {100*res_lut['curb_recall']:.2f}% "
          f"({res_lut['tp_curb']:,} / {res_lut['n_gt_curb']:,})")
    print(f"    F1 obs/ground    : {100*res_lut['f1']:.2f}% "
          f"(P={100*res_lut['precision']:.2f}%, R={100*res_lut['recall']:.2f}%)")
    print(f"    Tiempo medio     : {res_lut['avg_ms']:.1f} ms/frame")

    # === Comparativa ===
    d_curb = (res_lut['curb_recall'] - res_lin['curb_recall']) * 100
    d_f1 = (res_lut['f1'] - res_lin['f1']) * 100
    d_ms = res_lut['avg_ms'] - res_lin['avg_ms']

    print("\n" + "=" * 70)
    print(f"COMPARATIVA  ({'GOOSE / VLS-128' if args.dataset=='goose' else 'KITTI / HDL-64E'})")
    print("=" * 70)
    print(f"  Δ CurbRecall   : {d_curb:+.2f} pp")
    print(f"  Δ F1 obs/grd   : {d_f1:+.2f} pp")
    print(f"  Δ latencia     : {d_ms:+.1f} ms/frame")
    print()
    if args.dataset == "goose":
        if d_curb > 0.5:
            print("  ✅ La LUT empírica mejora la detección de bordillos en VLS-128.")
        elif abs(d_curb) <= 0.5:
            print("  ⚠️  Mejora marginal. Revisar logs de calibración del LUT.")
        else:
            print("  ❌ La LUT empíricamente empeora. Revisar implementación.")
    else:
        if abs(d_curb) <= 0.5:
            print("  ✅ KITTI (sensor uniforme): los dos métodos son equivalentes "
                  "como predice la teoría.")
        else:
            print(f"  ⚠️  Diferencia inesperada en KITTI ({d_curb:+.2f} pp). Investigar.")


if __name__ == "__main__":
    main()
