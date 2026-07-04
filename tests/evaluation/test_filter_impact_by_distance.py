#!/usr/bin/env python3
"""
Impacto del filtrado obs_mask por cluster_min_pts DESCOMPUESTO POR DISTANCIA.

Hipótesis a verificar:
  - En distancias cortas (objetos densos: coches, edificios) → filtrar quizá
    no daña mucho porque los obstáculos tienen muchos puntos.
  - En distancias largas (peatones lejanos, postes a 40+ m) → filtrar destruye
    instancias enteras que naturalmente tienen pocos puntos.

Si el daño está concentrado en distancias largas, una política adaptativa
("filtrar solo dentro de X metros") podría mejorar F1 sin perder E1 lejano.

Mide por banda de distancia:
  - F1 obstáculo/suelo (puntos cuya distancia r_xy está en el bin)
  - E1 instance recall (instancias cuyo centroide está en el bin)
  - Δ entre filtrar y no filtrar
  - # TPs / FPs eliminados por banda

Uso:
    python3 tests/evaluation/test_filter_impact_by_distance.py
    python3 tests/evaluation/test_filter_impact_by_distance.py --stride 3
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

# Bins de distancia (en metros, horizontal r_xy)
DISTANCE_BINS = [0, 10, 20, 30, 50, 80]
BIN_LABELS = ['0-10 m', '10-20 m', '20-30 m', '30-50 m', '50-80 m']


def filter_obs_mask_by_cluster_size(obs_mask, cluster_labels, min_pts):
    """Simula el filtrado de obs_mask por tamaño mínimo de cluster."""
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
    """Devuelve (tp, fp, fn) por bin."""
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
    """Devuelve (hits, total) por bin, basado en centroide de cada instancia."""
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

    # Centroide por instancia
    cx = np.bincount(inverse, weights=pts_inst[:, 0], minlength=n_inst) / counts
    cy = np.bincount(inverse, weights=pts_inst[:, 1], minlength=n_inst) / counts
    r_centroid = np.sqrt(cx*cx + cy*cy)

    # Cobertura por instancia
    n_in_mask = np.bincount(inverse, weights=obs_in.astype(np.float64), minlength=n_inst)
    coverage = n_in_mask / counts
    hit = coverage >= 0.5

    # Asignar a bin
    bin_idx_centroid = np.digitize(r_centroid, bins) - 1
    out = []
    for b in range(n_bins):
        in_bin = bin_idx_centroid == b
        n_in_bin = int(in_bin.sum())
        hits_in_bin = int(np.sum(in_bin & hit))
        out.append((hits_in_bin, n_in_bin))
    return out


def f1_from_counts(tp, fp, fn):
    if tp + fp == 0 and tp + fn == 0:
        return 0.0, 0.0, 0.0
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return 2*p*r/max(p+r, 1e-9)*100, p*100, r*100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="08")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--max_frames", type=int, default=None)
    ap.add_argument("--min_pts", type=int, default=10)
    args = ap.parse_args()

    vel_dir = get_velodyne_dir(args.seq)
    lab_dir = get_labels_dir(args.seq, use_curb=True)
    ids = sorted({int(f.stem) for f in vel_dir.glob('*.bin')} &
                  {int(f.stem) for f in lab_dir.glob('*.label')})[::args.stride]
    if args.max_frames:
        ids = ids[:args.max_frames]

    print("=" * 90)
    print(f"FILTRAR vs NO FILTRAR  ·  DESCOMPOSICIÓN POR DISTANCIA")
    print(f"KITTI seq {args.seq}, stride {args.stride}, {len(ids)} frames, min_pts={args.min_pts}")
    print(f"Bins: {DISTANCE_BINS} m")
    print("=" * 90)

    cfg = get_kitti_config(curb=True, dbscan=True, verbose=False)
    pipe = LidarPipelineSuite(cfg)
    obs_set = set(int(x) for x in OBSTACLE_LABELS) | {int(CURB_LABEL)}
    ignore_set = set(int(x) for x in IGNORE_LABELS)

    n_bins = len(DISTANCE_BINS) - 1
    # Acumuladores: (tp, fp, fn) por bin × {NF, F}
    f1_nf = [[0,0,0] for _ in range(n_bins)]
    f1_f  = [[0,0,0] for _ in range(n_bins)]
    e1_nf = [[0,0] for _ in range(n_bins)]   # (hits, total)
    e1_f  = [[0,0] for _ in range(n_bins)]
    # Eliminados por bin
    tp_elim = [0]*n_bins
    fp_elim = [0]*n_bins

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

        # Bin de distancia de cada punto
        r_xy = np.sqrt(pts[:, 0]**2 + pts[:, 1]**2)
        bin_idx = np.digitize(r_xy, DISTANCE_BINS) - 1
        # cap to [0, n_bins-1]
        bin_idx = np.clip(bin_idx, 0, n_bins - 1)

        # F1 por bin × {NF, F}
        for b, (tp, fp, fn) in enumerate(per_bin_f1_stats(obs_mask, gt_obs, valid, bin_idx, n_bins)):
            f1_nf[b][0] += tp; f1_nf[b][1] += fp; f1_nf[b][2] += fn
        for b, (tp, fp, fn) in enumerate(per_bin_f1_stats(obs_filt, gt_obs, valid, bin_idx, n_bins)):
            f1_f[b][0]  += tp; f1_f[b][1]  += fp; f1_f[b][2]  += fn

        # E1 por bin × {NF, F}
        for b, (hits, total) in enumerate(per_bin_instance_stats(obs_mask, lbl, valid, obs_set, pts, DISTANCE_BINS)):
            e1_nf[b][0] += hits; e1_nf[b][1] += total
        for b, (hits, total) in enumerate(per_bin_instance_stats(obs_filt, lbl, valid, obs_set, pts, DISTANCE_BINS)):
            e1_f[b][0]  += hits; e1_f[b][1]  += total

        # Eliminados por bin
        eliminated = obs_mask & ~obs_filt & valid
        for b in range(n_bins):
            in_bin = bin_idx == b
            tp_elim[b] += int(np.sum(eliminated & gt_obs & in_bin))
            fp_elim[b] += int(np.sum(eliminated & ~gt_obs & in_bin))

        if (i + 1) % 100 == 0:
            print(f"  frame {i+1}/{len(ids)}  ({(time.time()-t0)/(i+1):.2f} s/frame)")

    elapsed = time.time() - t0
    print(f"\n  {len(ids)} frames en {elapsed:.0f} s ({elapsed/len(ids):.2f} s/frame)")

    # ===================== Reporte =====================
    print()
    print("=" * 90)
    print("F1 OBSTÁCULO/SUELO POR BANDA DE DISTANCIA  (sobre puntos)")
    print("=" * 90)
    print(f"  {'Banda':<10} {'F1 NF':>9} {'F1 F':>9} {'ΔF1':>9} {'TP_elim':>10} {'FP_elim':>10} {'%TP_elim':>10}")
    print("  " + "-"*72)
    for b in range(n_bins):
        tp,fp,fn = f1_nf[b]; f1_n,_,_ = f1_from_counts(tp,fp,fn)
        tp,fp,fn = f1_f[b];  f1_F,_,_ = f1_from_counts(tp,fp,fn)
        elim_tot = tp_elim[b] + fp_elim[b]
        pct = 100*tp_elim[b]/max(elim_tot,1)
        print(f"  {BIN_LABELS[b]:<10} {f1_n:>7.2f} % {f1_F:>7.2f} % {f1_F-f1_n:>+7.2f}pp  {tp_elim[b]:>10,} {fp_elim[b]:>10,} {pct:>8.1f} %")

    print()
    print("=" * 90)
    print("E1 INSTANCE RECALL POR BANDA DE DISTANCIA  (sobre instancias, centroide en bin)")
    print("=" * 90)
    print(f"  {'Banda':<10} {'#inst':>8} {'E1 NF':>9} {'E1 F':>9} {'ΔE1':>9} {'#perdidas':>11}")
    print("  " + "-"*60)
    for b in range(n_bins):
        h_n, t_n = e1_nf[b]
        h_f, t_f = e1_f[b]
        e1_n = 100*h_n/max(t_n,1)
        e1_F = 100*h_f/max(t_f,1)
        perdidas = h_n - h_f
        print(f"  {BIN_LABELS[b]:<10} {t_n:>8} {e1_n:>7.2f} % {e1_F:>7.2f} % {e1_F-e1_n:>+7.2f}pp  {perdidas:>11}")

    # ===================== Conclusión =====================
    print()
    print("=" * 90)
    print("CONCLUSIÓN")
    print("=" * 90)
    # ¿Hay algún bin donde filtrar mejore?
    better = []
    worse = []
    for b in range(n_bins):
        tp,fp,fn = f1_nf[b]; f1_n,_,_ = f1_from_counts(tp,fp,fn)
        tp,fp,fn = f1_f[b];  f1_F,_,_ = f1_from_counts(tp,fp,fn)
        h_n, t_n = e1_nf[b]; h_f, t_f = e1_f[b]
        d_e1 = 100*h_f/max(t_f,1) - 100*h_n/max(t_n,1)
        if f1_F > f1_n + 0.1 and d_e1 > -0.5:
            better.append((BIN_LABELS[b], f1_F - f1_n, d_e1))
        elif d_e1 < -2:
            worse.append((BIN_LABELS[b], f1_F - f1_n, d_e1))

    if better:
        print(f"  Bins donde FILTRAR mejoraría F1 sin destruir instancias:")
        for lbl, df1, de1 in better:
            print(f"    · {lbl}: ΔF1 = {df1:+.2f}pp, ΔE1 = {de1:+.2f}pp")
    else:
        print(f"  ❌ NINGÚN bin de distancia mejora el F1 ni preserva E1 al filtrar.")

    if worse:
        print(f"\n  Bins donde FILTRAR destruye instancias (>2pp E1):")
        for lbl, df1, de1 in worse:
            print(f"    · {lbl}: ΔF1 = {df1:+.2f}pp, ΔE1 = {de1:+.2f}pp")

    print(f"\n  → Decisión metodológica: la política uniforme de NO filtrar se ", end="")
    if not better and worse:
        print("CONFIRMA. No hay ningún rango donde filtrar mejore.")
    elif better and not worse:
        print("PODRÍA AFINARSE: filtrar selectivamente en bins favorables.")
    else:
        print("se mantiene; ninguna política adaptativa simple aporta beneficio claro.")


if __name__ == "__main__":
    main()
