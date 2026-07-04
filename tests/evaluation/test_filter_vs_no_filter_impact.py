#!/usr/bin/env python3
"""
Impacto exacto de FILTRAR vs NO FILTRAR obs_mask por tamaño mínimo de cluster.

Pregunta: ¿qué pasaría si filtráramos la máscara de obstáculos (obs_mask)
eliminando los clusters pequeños? ¿Cuánto se perdería en recall sobre
obstáculos reales por cada falso positivo eliminado?

Para cada frame:
  1. Ejecuta el pipeline → obs_mask + cluster_labels.
  2. Calcula obs_mask filtrada: solo puntos cuyo cluster tiene
     ≥ min_pts (simulando que SÍ se filtrara).
  3. Compara métricas point-wise (F1) e instance-wise (E1)
     entre las dos.

Salida: tabla con la diferencia exacta entre ambas variantes, que permite
contrastar empíricamente cuántos obstáculos reales se destruyen frente a
cuántos falsos positivos se eliminan al activar el filtrado.

Uso:
    python3 tests/evaluation/test_filter_vs_no_filter_impact.py
    python3 tests/evaluation/test_filter_vs_no_filter_impact.py --stride 3 --max_frames 200
"""
import sys
import time
import argparse
import warnings
from pathlib import Path
import numpy as np

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from lidar_pipeline_suite import LidarPipelineSuite
from pipeline_params import get_kitti_config
from data_paths import (
    get_scan_file, get_label_file, get_velodyne_dir, get_labels_dir,
    OBSTACLE_LABELS, IGNORE_LABELS, CURB_LABEL,
)


def compute_f1(obs_mask, gt_obs, valid):
    """F1 obstáculo/suelo point-wise sobre puntos válidos."""
    p = obs_mask & valid
    g = gt_obs & valid
    tp = int(np.sum(p & g))
    fp = int(np.sum(p & ~g))
    fn = int(np.sum(~p & g))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return f1 * 100, prec * 100, rec * 100, tp, fp, fn


def compute_e1_recall(obs_mask, lbl_full, valid, obstacle_classes,
                       coverage_threshold=0.5):
    """
    E1 = % de instancias GT cuya cobertura en obs_mask supera el threshold.
    Cada instancia se identifica por (panoptic_id, class) — los 16 bits
    altos del label son el instance ID y los bajos la clase semántica.
    """
    # panoptic ID = bits altos (>> 16), class = bits bajos (& 0xFFFF)
    inst_ids = (lbl_full >> 16).astype(np.int64)
    classes = lbl_full & 0xFFFF
    # Solo clases con instance ID (las dinámicas)
    is_obstacle = np.isin(classes, list(obstacle_classes))
    has_instance = inst_ids > 0
    instance_mask = is_obstacle & has_instance & valid

    if not np.any(instance_mask):
        return None, 0, 0

    # Compuesto único (clase, instance_id)
    keys = (classes[instance_mask].astype(np.int64) << 32) | inst_ids[instance_mask]
    obs_in = obs_mask[instance_mask]

    # Por cada instancia única, contar total y cuántos están en obs_mask
    unique_keys, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    n_in_mask = np.bincount(inverse, weights=obs_in.astype(np.float64),
                              minlength=len(unique_keys))
    coverage = n_in_mask / np.maximum(counts, 1)
    hits = int(np.sum(coverage >= coverage_threshold))
    total = len(unique_keys)
    return 100.0 * hits / max(total, 1), hits, total


def filter_obs_mask_by_cluster_size(obs_mask, cluster_labels, min_pts):
    """
    Simula el filtrado de obs_mask por tamaño mínimo de cluster.
    Devuelve obs_mask donde solo se mantienen los puntos cuyo cluster
    tiene ≥ min_pts. Los puntos con label = -1 (ruido) y los de clusters
    pequeños se eliminan.
    """
    N = len(obs_mask)
    obs_filt = np.zeros(N, dtype=bool)
    in_obs = obs_mask & (cluster_labels >= 0)
    if not np.any(in_obs):
        return obs_filt

    labels_valid = cluster_labels[in_obs]
    max_label = labels_valid.max()
    sizes = np.bincount(labels_valid, minlength=max_label + 1)
    point_cluster_size = np.where(
        cluster_labels >= 0,
        sizes[cluster_labels.clip(0)],
        0
    )
    keep_mask = (cluster_labels >= 0) & (point_cluster_size >= min_pts)
    obs_filt[keep_mask & obs_mask] = True
    return obs_filt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="08")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--max_frames", type=int, default=None)
    ap.add_argument("--min_pts", type=int, default=10,
                     help="Umbral de filtrado simulado (default 10)")
    args = ap.parse_args()

    vel_dir = get_velodyne_dir(args.seq)
    lab_dir = get_labels_dir(args.seq, use_curb=True)
    if not vel_dir.exists() or not lab_dir.exists():
        print(f"[ERROR] no encontrados {vel_dir} / {lab_dir}")
        return

    ids = sorted({int(f.stem) for f in vel_dir.glob('*.bin')} &
                  {int(f.stem) for f in lab_dir.glob('*.label')})[::args.stride]
    if args.max_frames:
        ids = ids[:args.max_frames]

    print("=" * 80)
    print(f"FILTRAR vs NO FILTRAR obs_mask por cluster_min_pts = {args.min_pts}")
    print(f"KITTI seq {args.seq}, stride {args.stride}, {len(ids)} frames")
    print("=" * 80)

    cfg = get_kitti_config(curb=True, dbscan=True, verbose=False)
    pipe = LidarPipelineSuite(cfg)

    obs_set = set(int(x) for x in OBSTACLE_LABELS) | {int(CURB_LABEL)}
    ignore_set = set(int(x) for x in IGNORE_LABELS)

    # Acumuladores totales
    tp_nf=fp_nf=fn_nf=0   # No filter
    tp_f=fp_f=fn_f=0      # Filter
    e1_nf_hits=e1_nf_total=0
    e1_f_hits=e1_f_total=0
    pts_eliminated_total = 0
    tp_eliminated_total = 0
    fp_eliminated_total = 0

    t0 = time.time()
    for i, scan_id in enumerate(ids):
        pts = np.fromfile(str(get_scan_file(args.seq, scan_id)),
                            dtype=np.float32).reshape(-1, 4)[:, :3]
        lbl = np.fromfile(str(get_label_file(args.seq, scan_id, use_curb=True)),
                            dtype=np.uint32)
        N = min(len(pts), len(lbl))
        pts, lbl = pts[:N], lbl[:N]

        # IMPORTANTE: para el ground truth usamos los bits bajos del label
        classes = lbl & 0xFFFF
        gt_obs = np.isin(classes, list(obs_set))
        valid = ~np.isin(classes, list(ignore_set))

        r = pipe.stage3_complete(pts)
        obs_mask = r['obs_mask']
        cluster_labels = r.get('cluster_labels',
                                np.full(N, -1, dtype=np.int32))

        # === No filter (pipeline actual) ===
        f1_nf, p_nf, rec_nf, tpn, fpn, fnn = compute_f1(
            obs_mask, gt_obs, valid)
        tp_nf += tpn; fp_nf += fpn; fn_nf += fnn

        # E1 sin filtro
        e1_nf, hits_nf, total_nf = compute_e1_recall(
            obs_mask, lbl, valid, obs_set)
        if e1_nf is not None:
            e1_nf_hits += hits_nf
            e1_nf_total += total_nf

        # === Filter activo (qué pasaría si...) ===
        obs_filt = filter_obs_mask_by_cluster_size(
            obs_mask, cluster_labels, args.min_pts)
        f1_f, p_f, rec_f, tpf, fpf, fnf = compute_f1(
            obs_filt, gt_obs, valid)
        tp_f += tpf; fp_f += fpf; fn_f += fnf

        # E1 con filtro
        e1_f, hits_f, total_f = compute_e1_recall(
            obs_filt, lbl, valid, obs_set)
        if e1_f is not None:
            e1_f_hits += hits_f
            e1_f_total += total_f

        # Análisis de la eliminación
        eliminated = obs_mask & ~obs_filt & valid
        tp_eliminated_total += int(np.sum(eliminated & gt_obs))
        fp_eliminated_total += int(np.sum(eliminated & ~gt_obs))
        pts_eliminated_total += int(np.sum(eliminated))

        if (i + 1) % 50 == 0:
            print(f"  frame {i+1}/{len(ids)}  "
                   f"({(time.time()-t0)/(i+1):.2f} s/frame)")

    elapsed = time.time() - t0
    print(f"\n  Procesados {len(ids)} frames en {elapsed:.0f} s "
           f"({elapsed/len(ids):.2f} s/frame)")

    # === Resultados ===
    def f1_from(tp, fp, fn):
        p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
        return 2*p*r/max(p+r, 1e-9)*100, p*100, r*100

    f1_NF, p_NF, r_NF = f1_from(tp_nf, fp_nf, fn_nf)
    f1_F,  p_F,  r_F  = f1_from(tp_f,  fp_f,  fn_f)
    e1_NF = 100.0 * e1_nf_hits / max(e1_nf_total, 1)
    e1_F  = 100.0 * e1_f_hits  / max(e1_f_total, 1)

    print()
    print("=" * 80)
    print("RESULTADOS (totales agregados sobre todos los frames)")
    print("=" * 80)
    print()
    print(f"{'Métrica':<35} {'NO filtrar (actual)':>22} {'Filtrar (>={})':>22}".format(args.min_pts))
    print("-" * 80)
    print(f"{'F1 obstáculo/suelo':<35} {f1_NF:>20.2f} %  {f1_F:>20.2f} %")
    print(f"{'  Precision':<35} {p_NF:>20.2f} %  {p_F:>20.2f} %")
    print(f"{'  Recall':<35} {r_NF:>20.2f} %  {r_F:>20.2f} %")
    print(f"{'E1 instance recall (cov ≥ 0.5)':<35} {e1_NF:>20.2f} %  {e1_F:>20.2f} %")
    print("-" * 80)
    print(f"{'ΔF1':<35} {'':<22} {f1_F - f1_NF:>+20.2f} pp")
    print(f"{'ΔE1':<35} {'':<22} {e1_F - e1_NF:>+20.2f} pp")
    print()
    print("ANÁLISIS DE LOS PUNTOS ELIMINADOS POR EL FILTRO")
    print("-" * 80)
    pct_tp = 100.0 * tp_eliminated_total / max(pts_eliminated_total, 1)
    ratio = tp_eliminated_total / max(fp_eliminated_total, 1)
    print(f"{'Puntos eliminados totales':<35} {pts_eliminated_total:>20,}")
    print(f"{'  TPs eliminados (obstáculos reales)':<35} {tp_eliminated_total:>20,}")
    print(f"{'  FPs eliminados (suelo erróneo)':<35} {fp_eliminated_total:>20,}")
    print(f"{'  % TPs en los eliminados':<35} {pct_tp:>20.2f} %")
    print(f"{'  Ratio TP/FP eliminados':<35} {ratio:>20.1f} ×")
    print()
    print("=" * 80)
    print("CONCLUSIÓN")
    print("=" * 80)
    if f1_F < f1_NF and e1_F < e1_NF:
        print(f"✅ La decisión de NO filtrar se confirma empíricamente:")
        print(f"   Filtrar destruye {f1_NF - f1_F:.2f} pp de F1 y {e1_NF - e1_F:.2f} pp de E1,")
        print(f"   eliminando {tp_eliminated_total:,} obstáculos reales por")
        print(f"   {fp_eliminated_total:,} falsos positivos (ratio {ratio:.1f}× TPs perdidos / FP eliminado).")
    elif f1_F > f1_NF:
        print(f"⚠️  Filtrar MEJORA el F1 en {f1_F - f1_NF:.2f} pp.")
        print(f"   Revisar la decisión metodológica.")
    else:
        print(f"⚠️  Resultado mixto: F1 cambia {f1_F - f1_NF:+.2f} pp, E1 cambia {e1_F - e1_NF:+.2f} pp.")


if __name__ == "__main__":
    main()
