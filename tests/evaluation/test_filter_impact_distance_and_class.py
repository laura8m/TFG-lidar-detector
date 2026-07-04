#!/usr/bin/env python3
"""
Impacto del filtrado de obs_mask por tamaño mínimo de cluster, descompuesto
SIMULTÁNEAMENTE por BANDA DE DISTANCIA y por CLASE SEMÁNTICA del ground truth.

Para cada frame ejecuta el pipeline, simula eliminar de obs_mask los puntos
cuyo cluster tiene menos de `min_pts` puntos y cuantifica qué obstáculos
reales (TPs) se pierden frente a qué falsos positivos (FPs) se eliminan.
`cluster_max_range` se eleva al rango operativo máximo del sensor (default
80 m) para que toda la escena entre al clustering sin cortes artificiales.
Además del desglose por distancia, acumula qué clases semánticas concretas
pierden más TPs al activar el filtrado por tamaño de cluster.

Salida:
  - F1 y E1 por banda de distancia, comparando con/sin filtro.
  - TPs y FPs eliminados por banda.
  - Por cada clase semántica: cuántos TPs (puntos GT obstáculo) elimina el
    filtro, % del total de TPs eliminados que esa clase representa, y
    cuántas instancias enteras de esa clase desaparecen.

Uso:
    python3 tests/evaluation/test_filter_impact_distance_and_class.py
    python3 tests/evaluation/test_filter_impact_distance_and_class.py --stride 3
    python3 tests/evaluation/test_filter_impact_distance_and_class.py --cluster_max_range 80.0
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
    OBSTACLE_LABELS, IGNORE_LABELS, GROUND_LABELS, CURB_LABEL,
)

# Bins de distancia (en metros, horizontal r_xy)
DISTANCE_BINS = [0, 10, 20, 30, 50, 80]
BIN_LABELS = ['0-10 m', '10-20 m', '20-30 m', '30-50 m', '50-80 m']

# Mapeo de label semántico → nombre legible (SemanticKITTI / 3D-Curb)
# Los códigos coinciden con el mapping interno del pipeline (data_paths.py).
CLASS_NAMES = {
    0: 'unlabeled',
    1: 'outlier',
    3: 'curb',
    10: 'car',
    11: 'bicycle',
    13: 'bus',
    15: 'motorcycle',
    16: 'on-rails',
    18: 'truck',
    20: 'other-vehicle',
    30: 'person',
    31: 'bicyclist',
    32: 'motorcyclist',
    40: 'road',
    44: 'parking',
    48: 'sidewalk',
    49: 'other-ground',
    50: 'building',
    51: 'fence',
    52: 'other-structure',
    60: 'lane-marking',
    70: 'vegetation',
    71: 'trunk',
    72: 'terrain',
    80: 'pole',
    81: 'traffic-sign',
    99: 'other-object',
    252: 'mov-car',
    253: 'mov-bicyclist',
    254: 'mov-person',
    255: 'mov-motorcyclist',
    256: 'mov-on-rails',
    257: 'mov-bus',
    258: 'mov-truck',
    259: 'mov-other-vehicle',
}


def filter_obs_mask_by_cluster_size(obs_mask, cluster_labels, min_pts):
    N = len(obs_mask)
    obs_filt = np.zeros(N, dtype=bool)
    if cluster_labels.max() < 0:
        return obs_filt
    in_obs = obs_mask & (cluster_labels >= 0)
    if not np.any(in_obs):
        return obs_filt
    max_label = cluster_labels.max()
    sizes = np.bincount(cluster_labels[in_obs], minlength=max_label + 1)
    point_cluster_size = np.where(
        cluster_labels >= 0,
        sizes[cluster_labels.clip(0)], 0)
    keep_mask = (cluster_labels >= 0) & (point_cluster_size >= min_pts)
    obs_filt[keep_mask & obs_mask] = True
    return obs_filt


def per_bin_f1_stats(obs_mask, gt_obs, valid, bin_idx, n_bins):
    out = []
    for b in range(n_bins):
        in_bin = bin_idx == b
        v = valid & in_bin
        p = obs_mask & v
        g = gt_obs & v
        tp = int(np.sum(p & g))
        fp = int(np.sum(p & ~g))
        fn = int(np.sum(~p & g))
        out.append((tp, fp, fn))
    return out


def per_bin_instance_stats(obs_mask, lbl_full, valid, obstacle_classes, pts, bins):
    inst_ids = (lbl_full >> 16).astype(np.int64)
    classes = lbl_full & 0xFFFF
    is_obstacle = np.isin(classes, list(obstacle_classes))
    has_instance = inst_ids > 0
    instance_mask = is_obstacle & has_instance & valid
    n_bins = len(bins) - 1
    if not np.any(instance_mask):
        return [(0, 0) for _ in range(n_bins)]

    keys = (classes[instance_mask].astype(np.int64) << 32) | inst_ids[instance_mask]
    pts_inst = pts[instance_mask]
    obs_in = obs_mask[instance_mask]

    unique_keys, inverse = np.unique(keys, return_inverse=True)
    n_inst = len(unique_keys)
    counts = np.bincount(inverse, minlength=n_inst).astype(np.float64)

    cx = np.bincount(inverse, weights=pts_inst[:, 0], minlength=n_inst) / counts
    cy = np.bincount(inverse, weights=pts_inst[:, 1], minlength=n_inst) / counts
    r_centroid = np.sqrt(cx*cx + cy*cy)

    n_in_mask = np.bincount(inverse, weights=obs_in.astype(np.float64), minlength=n_inst)
    coverage = n_in_mask / counts
    hit = coverage >= 0.5

    bin_idx_centroid = np.digitize(r_centroid, bins) - 1
    out = []
    for b in range(n_bins):
        in_bin = bin_idx_centroid == b
        n_in_bin = int(in_bin.sum())
        hits_in_bin = int(np.sum(in_bin & hit))
        out.append((hits_in_bin, n_in_bin))
    return out


def per_class_filter_stats(eliminated_mask, lbl_full, valid, obstacle_classes, ground_classes):
    """Por cada clase semántica, cuenta TPs y FPs eliminados por el filtro.
    Devuelve dict {class_code: (tp_elim, fp_elim)}."""
    classes = lbl_full & 0xFFFF
    stats = {}
    mask = eliminated_mask & valid
    if not np.any(mask):
        return stats
    cls_in_elim = classes[mask]
    is_obs_in_elim = np.isin(cls_in_elim, list(obstacle_classes))
    unique_cls = np.unique(cls_in_elim)
    for c in unique_cls:
        in_c = cls_in_elim == c
        tp_c = int(np.sum(in_c & is_obs_in_elim))
        fp_c = int(np.sum(in_c & ~is_obs_in_elim))
        stats[int(c)] = (tp_c, fp_c)
    return stats


def per_class_instance_lost(obs_mask_nf, obs_mask_f, lbl_full, valid, obstacle_classes):
    """Por cada clase, cuántas instancias enteras se pierden al filtrar.
    Una instancia se considera "detectada" si tiene ≥50% de sus puntos en obs_mask."""
    inst_ids = (lbl_full >> 16).astype(np.int64)
    classes = lbl_full & 0xFFFF
    is_obstacle = np.isin(classes, list(obstacle_classes))
    has_instance = inst_ids > 0
    instance_mask = is_obstacle & has_instance & valid
    if not np.any(instance_mask):
        return {}

    keys = (classes[instance_mask].astype(np.int64) << 32) | inst_ids[instance_mask]
    cls_inst = classes[instance_mask]
    in_nf = obs_mask_nf[instance_mask]
    in_f  = obs_mask_f[instance_mask]

    unique_keys, inverse = np.unique(keys, return_inverse=True)
    counts = np.bincount(inverse).astype(np.float64)
    n_in_nf = np.bincount(inverse, weights=in_nf.astype(np.float64))
    n_in_f  = np.bincount(inverse, weights=in_f.astype(np.float64))

    cov_nf = n_in_nf / counts
    cov_f  = n_in_f  / counts
    hit_nf = cov_nf >= 0.5
    hit_f  = cov_f  >= 0.5

    # Clase representativa por instancia (mayoría)
    inst_cls = np.zeros(len(unique_keys), dtype=np.int64)
    for i, k in enumerate(unique_keys):
        inst_cls[i] = (k >> 32) & 0xFFFF

    # Por cada clase, contar (hit_nf=True AND hit_f=False) = perdida
    lost_by_cls = {}
    for c in np.unique(inst_cls):
        in_c = inst_cls == c
        lost = int(np.sum(in_c & hit_nf & ~hit_f))
        total_nf = int(np.sum(in_c & hit_nf))
        lost_by_cls[int(c)] = (lost, total_nf)
    return lost_by_cls


def f1_from_counts(tp, fp, fn):
    if tp + fp == 0 and tp + fn == 0:
        return 0.0
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return 2*p*r/max(p+r, 1e-9)*100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="08")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--max_frames", type=int, default=None)
    ap.add_argument("--min_pts", type=int, default=10)
    ap.add_argument("--cluster_max_range", type=float, default=80.0,
                    help="Rango máximo de clustering (m). Default 80 = sin corte efectivo "
                         "(cubre todo el rango operativo del HDL-64E)")
    ap.add_argument("--top_classes", type=int, default=15,
                    help="Mostrar las N clases más afectadas en el desglose")
    args = ap.parse_args()

    vel_dir = get_velodyne_dir(args.seq)
    lab_dir = get_labels_dir(args.seq, use_curb=True)
    ids = sorted({int(f.stem) for f in vel_dir.glob('*.bin')} &
                  {int(f.stem) for f in lab_dir.glob('*.label')})[::args.stride]
    if args.max_frames:
        ids = ids[:args.max_frames]

    print("=" * 100)
    print(f"FILTRO obs_mask POR TAMAÑO DE CLUSTER  ·  DESCOMPOSICIÓN DISTANCIA + CLASE")
    print(f"KITTI seq {args.seq}, stride {args.stride}, {len(ids)} frames, min_pts={args.min_pts}")
    print(f"cluster_max_range = {args.cluster_max_range} m (escena completa, sin corte artificial)")
    print(f"Bins de distancia: {DISTANCE_BINS} m")
    print("=" * 100)

    cfg = get_kitti_config(curb=True, dbscan=True, verbose=False)
    cfg.cluster_max_range = float(args.cluster_max_range)
    pipe = LidarPipelineSuite(cfg)
    obs_set = set(int(x) for x in OBSTACLE_LABELS) | {int(CURB_LABEL)}
    ground_set = set(int(x) for x in GROUND_LABELS)
    ignore_set = set(int(x) for x in IGNORE_LABELS)

    n_bins = len(DISTANCE_BINS) - 1
    f1_nf = [[0,0,0] for _ in range(n_bins)]
    f1_f  = [[0,0,0] for _ in range(n_bins)]
    e1_nf = [[0,0] for _ in range(n_bins)]
    e1_f  = [[0,0] for _ in range(n_bins)]
    tp_elim_bin = [0]*n_bins
    fp_elim_bin = [0]*n_bins

    # Acumuladores por clase
    class_tp_elim = {}   # cls -> total TPs eliminados
    class_fp_elim = {}   # cls -> total FPs eliminados (puntos GT no-obstáculo erróneos)
    class_inst_lost = {} # cls -> (perdidas, total_nf)

    t0 = time.time()
    for i, scan_id in enumerate(ids):
        pts = np.fromfile(str(get_scan_file(args.seq, scan_id)),
                          dtype=np.float32).reshape(-1, 4)[:, :3]
        lbl = np.fromfile(str(get_label_file(args.seq, scan_id, use_curb=True)),
                          dtype=np.uint32)
        N = min(len(pts), len(lbl))
        pts, lbl = pts[:N], lbl[:N]

        classes = lbl & 0xFFFF
        gt_obs = np.isin(classes, list(obs_set))
        valid = ~np.isin(classes, list(ignore_set))

        r = pipe.stage3_complete(pts)
        obs_mask = r['obs_mask']
        cluster_labels = r.get('cluster_labels', np.full(N, -1, dtype=np.int32))

        obs_filt = filter_obs_mask_by_cluster_size(obs_mask, cluster_labels, args.min_pts)

        r_xy = np.sqrt(pts[:, 0]**2 + pts[:, 1]**2)
        bin_idx = np.clip(np.digitize(r_xy, DISTANCE_BINS) - 1, 0, n_bins - 1)

        # --- Métricas por distancia (igual que test original) ---
        for b, (tp, fp, fn) in enumerate(per_bin_f1_stats(obs_mask, gt_obs, valid, bin_idx, n_bins)):
            f1_nf[b][0] += tp; f1_nf[b][1] += fp; f1_nf[b][2] += fn
        for b, (tp, fp, fn) in enumerate(per_bin_f1_stats(obs_filt, gt_obs, valid, bin_idx, n_bins)):
            f1_f[b][0]  += tp; f1_f[b][1]  += fp; f1_f[b][2]  += fn

        for b, (hits, total) in enumerate(per_bin_instance_stats(obs_mask, lbl, valid, obs_set, pts, DISTANCE_BINS)):
            e1_nf[b][0] += hits; e1_nf[b][1] += total
        for b, (hits, total) in enumerate(per_bin_instance_stats(obs_filt, lbl, valid, obs_set, pts, DISTANCE_BINS)):
            e1_f[b][0]  += hits; e1_f[b][1]  += total

        eliminated = obs_mask & ~obs_filt
        for b in range(n_bins):
            in_bin = bin_idx == b
            tp_elim_bin[b] += int(np.sum(eliminated & gt_obs & in_bin & valid))
            fp_elim_bin[b] += int(np.sum(eliminated & ~gt_obs & in_bin & valid))

        # --- Métricas por clase (nuevo) ---
        cls_stats = per_class_filter_stats(eliminated, lbl, valid, obs_set, ground_set)
        for c, (tp_c, fp_c) in cls_stats.items():
            class_tp_elim[c] = class_tp_elim.get(c, 0) + tp_c
            class_fp_elim[c] = class_fp_elim.get(c, 0) + fp_c

        inst_lost = per_class_instance_lost(obs_mask, obs_filt, lbl, valid, obs_set)
        for c, (lost, total_nf) in inst_lost.items():
            cur_l, cur_t = class_inst_lost.get(c, (0, 0))
            class_inst_lost[c] = (cur_l + lost, cur_t + total_nf)

        if (i + 1) % 100 == 0:
            print(f"  frame {i+1}/{len(ids)}  ({(time.time()-t0)/(i+1):.2f} s/frame)")

    elapsed = time.time() - t0
    print(f"\n  {len(ids)} frames en {elapsed:.0f} s ({elapsed/len(ids):.2f} s/frame)")

    # ===================== Reporte =====================
    total_tp_elim = sum(tp_elim_bin)
    total_fp_elim = sum(fp_elim_bin)
    ratio = total_tp_elim / max(total_fp_elim, 1)

    print()
    print("=" * 100)
    print(f"RESUMEN GLOBAL")
    print("=" * 100)
    print(f"  TPs eliminados (obs reales): {total_tp_elim:>10,}")
    print(f"  FPs eliminados (suelo erróneo): {total_fp_elim:>10,}")
    print(f"  Ratio TP/FP eliminados:       {ratio:>10.2f}x  (más alto = peor para el filtro)")
    print(f"  % TPs en lo eliminado: {100*total_tp_elim/max(total_tp_elim+total_fp_elim,1):.1f} %")

    print()
    print("=" * 100)
    print("F1 OBSTÁCULO/SUELO POR BANDA DE DISTANCIA  (sobre puntos)")
    print("=" * 100)
    print(f"  {'Banda':<10} {'F1 NF':>9} {'F1 F':>9} {'ΔF1':>9} {'TP_elim':>10} {'FP_elim':>10} {'%TP':>7}")
    print("  " + "-"*68)
    for b in range(n_bins):
        tp,fp,fn = f1_nf[b]; f1_n = f1_from_counts(tp,fp,fn)
        tp,fp,fn = f1_f[b];  f1_F = f1_from_counts(tp,fp,fn)
        elim_tot = tp_elim_bin[b] + fp_elim_bin[b]
        pct = 100*tp_elim_bin[b]/max(elim_tot,1)
        print(f"  {BIN_LABELS[b]:<10} {f1_n:>7.2f} % {f1_F:>7.2f} % {f1_F-f1_n:>+7.2f}pp  "
              f"{tp_elim_bin[b]:>10,} {fp_elim_bin[b]:>10,} {pct:>5.1f} %")

    print()
    print("=" * 100)
    print("E1 INSTANCE RECALL POR BANDA DE DISTANCIA")
    print("=" * 100)
    print(f"  {'Banda':<10} {'#inst':>8} {'E1 NF':>9} {'E1 F':>9} {'ΔE1':>9} {'Perdidas':>10}")
    print("  " + "-"*60)
    for b in range(n_bins):
        h_n, t_n = e1_nf[b]
        h_f, t_f = e1_f[b]
        e1_n = 100*h_n/max(t_n,1)
        e1_F = 100*h_f/max(t_f,1)
        print(f"  {BIN_LABELS[b]:<10} {t_n:>8} {e1_n:>7.2f} % {e1_F:>7.2f} % "
              f"{e1_F-e1_n:>+7.2f}pp  {h_n-h_f:>10}")

    # ===== Desglose por CLASE =====
    print()
    print("=" * 100)
    print(f"DESGLOSE POR CLASE SEMÁNTICA  ·  TPs (obs reales) eliminados por el filtro")
    print(f"(top {args.top_classes} clases con más TPs eliminados — el resto se agrega como 'otros')")
    print("=" * 100)
    # Ordenar por TPs eliminados (descendente)
    sorted_cls = sorted(class_tp_elim.items(), key=lambda kv: -kv[1])
    top = sorted_cls[:args.top_classes]
    tail = sorted_cls[args.top_classes:]
    total_tp_classes = sum(class_tp_elim.values())

    print(f"  {'Clase':<22} {'TPs elim':>12} {'%TPs':>8} {'FPs elim':>10} "
          f"{'Inst perdidas':>16} {'/ Inst total NF':>18}")
    print("  " + "-"*100)
    for c, tp_c in top:
        name = CLASS_NAMES.get(c, f"clase_{c}")
        fp_c = class_fp_elim.get(c, 0)
        lost, total_nf = class_inst_lost.get(c, (0, 0))
        pct = 100*tp_c/max(total_tp_classes, 1)
        print(f"  {name:<22} {tp_c:>12,} {pct:>6.1f} % {fp_c:>10,} "
              f"{lost:>10}  {total_nf:>15}")
    if tail:
        tp_tail = sum(t for _, t in tail)
        fp_tail = sum(class_fp_elim.get(c, 0) for c, _ in tail)
        pct_tail = 100*tp_tail/max(total_tp_classes, 1)
        print(f"  {'... ' + str(len(tail)) + ' clases más':<22} {tp_tail:>12,} {pct_tail:>6.1f} % "
              f"{fp_tail:>10,}")

    print()
    print("=" * 100)
    print("INTERPRETACIÓN")
    print("=" * 100)
    if len(top) >= 3:
        top3 = top[:3]
        pct_top3 = sum(100*tp/max(total_tp_classes, 1) for _, tp in top3)
        names3 = ", ".join(CLASS_NAMES.get(c, f"clase_{c}") for c, _ in top3)
        print(f"  Las 3 clases más afectadas ({names3}) concentran el {pct_top3:.1f}% "
              f"de los TPs eliminados.")
    inst_total_lost = sum(l for l, _ in class_inst_lost.values())
    print(f"  Total instancias enteras perdidas por el filtrado: {inst_total_lost:,}")


if __name__ == "__main__":
    main()
