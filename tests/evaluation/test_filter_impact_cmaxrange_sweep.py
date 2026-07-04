#!/usr/bin/env python3
"""
Sweep de cluster_max_range para responder: ¿dónde colapsa el clustering por sí
mismo, independientemente del corte de cluster_max_range?

Replica el test test_filter_impact_by_distance.py pero parametriza el rango
máximo del clustering. Para cada valor de cluster_max_range, mide el impacto
del filtrado por tamaño de cluster (cluster_min_pts) descompuesto por bandas
de distancia.

Tres preguntas que el experimento resuelve:
  1) ¿El bin 50-80 m sigue colapsando si se permite clustering hasta 80 m?
     - Si sí → el clustering en sí pierde coherencia. Justifica el corte a 50.
     - Si no → el corte a 50 m está dejando puntos legítimos sin clusterizar.
  2) ¿Cuánto recupera E1 a 50-80 m al subir el rango?
  3) ¿La forma del daño por filtrado cambia con el rango?

Uso:
    python3 tests/evaluation/test_filter_impact_cmaxrange_sweep.py
    python3 tests/evaluation/test_filter_impact_cmaxrange_sweep.py --values 50 60 70 80
    python3 tests/evaluation/test_filter_impact_cmaxrange_sweep.py --stride 3 --seq 08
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

DISTANCE_BINS = [0, 10, 20, 30, 50, 80]
BIN_LABELS = ['0-10 m', '10-20 m', '20-30 m', '30-50 m', '50-80 m']


# ---------------------------------------------------------------------------
# Helpers (idénticos a test_filter_impact_by_distance.py para reproducibilidad)
# ---------------------------------------------------------------------------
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


def f1_from_counts(tp, fp, fn):
    if tp + fp == 0 and tp + fn == 0:
        return 0.0, 0.0, 0.0
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return 2*p*r/max(p+r, 1e-9)*100, p*100, r*100


# ---------------------------------------------------------------------------
# Run one configuration end-to-end
# ---------------------------------------------------------------------------
def run_one_cmaxrange(cmax_range, ids, seq, min_pts, obs_set, ignore_set, n_bins):
    """Procesa todos los frames con cluster_max_range = cmax_range y devuelve
    los acumuladores por bin (f1_nf, f1_f, e1_nf, e1_f, tp_elim, fp_elim)."""
    cfg = get_kitti_config(curb=True, dbscan=True, verbose=False)
    cfg.cluster_max_range = float(cmax_range)
    pipe = LidarPipelineSuite(cfg)

    f1_nf = [[0,0,0] for _ in range(n_bins)]
    f1_f  = [[0,0,0] for _ in range(n_bins)]
    e1_nf = [[0,0] for _ in range(n_bins)]
    e1_f  = [[0,0] for _ in range(n_bins)]
    tp_elim = [0]*n_bins
    fp_elim = [0]*n_bins

    t0 = time.time()
    for i, scan_id in enumerate(ids):
        pts = np.fromfile(str(get_scan_file(seq, scan_id)),
                          dtype=np.float32).reshape(-1, 4)[:, :3]
        lbl = np.fromfile(str(get_label_file(seq, scan_id, use_curb=True)),
                          dtype=np.uint32)
        N = min(len(pts), len(lbl))
        pts, lbl = pts[:N], lbl[:N]

        classes = lbl & 0xFFFF
        gt_obs = np.isin(classes, list(obs_set))
        valid = ~np.isin(classes, list(ignore_set))

        r = pipe.stage3_complete(pts)
        obs_mask = r['obs_mask']
        cluster_labels = r.get('cluster_labels', np.full(N, -1, dtype=np.int32))

        obs_filt = filter_obs_mask_by_cluster_size(obs_mask, cluster_labels, min_pts)

        r_xy = np.sqrt(pts[:, 0]**2 + pts[:, 1]**2)
        bin_idx = np.clip(np.digitize(r_xy, DISTANCE_BINS) - 1, 0, n_bins - 1)

        for b, (tp, fp, fn) in enumerate(per_bin_f1_stats(obs_mask, gt_obs, valid, bin_idx, n_bins)):
            f1_nf[b][0] += tp; f1_nf[b][1] += fp; f1_nf[b][2] += fn
        for b, (tp, fp, fn) in enumerate(per_bin_f1_stats(obs_filt, gt_obs, valid, bin_idx, n_bins)):
            f1_f[b][0]  += tp; f1_f[b][1]  += fp; f1_f[b][2]  += fn

        for b, (hits, total) in enumerate(per_bin_instance_stats(obs_mask, lbl, valid, obs_set, pts, DISTANCE_BINS)):
            e1_nf[b][0] += hits; e1_nf[b][1] += total
        for b, (hits, total) in enumerate(per_bin_instance_stats(obs_filt, lbl, valid, obs_set, pts, DISTANCE_BINS)):
            e1_f[b][0]  += hits; e1_f[b][1]  += total

        eliminated = obs_mask & ~obs_filt & valid
        for b in range(n_bins):
            in_bin = bin_idx == b
            tp_elim[b] += int(np.sum(eliminated & gt_obs & in_bin))
            fp_elim[b] += int(np.sum(eliminated & ~gt_obs & in_bin))

        if (i + 1) % 100 == 0:
            print(f"    frame {i+1}/{len(ids)}  ({(time.time()-t0)/(i+1):.2f} s/frame)")

    elapsed = time.time() - t0
    print(f"    [cmax_range={cmax_range}m]  {len(ids)} frames en {elapsed:.0f} s "
          f"({elapsed/len(ids):.2f} s/frame)")

    return f1_nf, f1_f, e1_nf, e1_f, tp_elim, fp_elim


def report_one(cmax_range, n_bins, f1_nf, f1_f, e1_nf, e1_f, tp_elim, fp_elim):
    print()
    print("=" * 90)
    print(f"  cluster_max_range = {cmax_range:.0f} m")
    print("=" * 90)
    print(f"  {'Banda':<10} {'F1 NF':>9} {'F1 F':>9} {'ΔF1':>9} {'TP_elim':>10} {'FP_elim':>10} {'%TP':>7}")
    print("  " + "-"*68)
    for b in range(n_bins):
        tp,fp,fn = f1_nf[b]; f1_n,_,_ = f1_from_counts(tp,fp,fn)
        tp,fp,fn = f1_f[b];  f1_F,_,_ = f1_from_counts(tp,fp,fn)
        elim_tot = tp_elim[b] + fp_elim[b]
        pct = 100*tp_elim[b]/max(elim_tot,1)
        print(f"  {BIN_LABELS[b]:<10} {f1_n:>7.2f} % {f1_F:>7.2f} % {f1_F-f1_n:>+7.2f}pp  "
              f"{tp_elim[b]:>10,} {fp_elim[b]:>10,} {pct:>5.1f} %")

    print()
    print(f"  {'Banda':<10} {'#inst':>8} {'E1 NF':>9} {'E1 F':>9} {'ΔE1':>9} {'Perdidas':>10}")
    print("  " + "-"*60)
    for b in range(n_bins):
        h_n, t_n = e1_nf[b]; h_f, t_f = e1_f[b]
        e1_n = 100*h_n/max(t_n,1)
        e1_F = 100*h_f/max(t_f,1)
        print(f"  {BIN_LABELS[b]:<10} {t_n:>8} {e1_n:>7.2f} % {e1_F:>7.2f} % "
              f"{e1_F-e1_n:>+7.2f}pp  {h_n-h_f:>10}")


def report_sweep(values, results, n_bins):
    """Tabla cruzada: cómo cambia el comportamiento con cluster_max_range."""
    print()
    print("=" * 90)
    print("RESUMEN COMPARATIVO  ·  efecto de cluster_max_range sobre el bin 50-80 m")
    print("=" * 90)
    b50 = 4  # índice del bin 50-80 m
    print(f"  {'cmax_range':<14} {'F1 NF':>9} {'F1 F':>9} {'ΔF1':>9} {'E1 NF':>9} {'E1 F':>9} {'ΔE1':>9} "
          f"{'#inst':>8}")
    print("  " + "-"*82)
    for cmax, (f1_nf, f1_f, e1_nf, e1_f, _, _) in zip(values, results):
        tp,fp,fn = f1_nf[b50]; f1_n,_,_ = f1_from_counts(tp,fp,fn)
        tp,fp,fn = f1_f[b50];  f1_F,_,_ = f1_from_counts(tp,fp,fn)
        h_n, t_n = e1_nf[b50]; h_f, t_f = e1_f[b50]
        e1_n = 100*h_n/max(t_n,1); e1_F = 100*h_f/max(t_f,1)
        print(f"  {cmax:>6.0f} m       {f1_n:>7.2f} % {f1_F:>7.2f} % {f1_F-f1_n:>+7.2f}pp  "
              f"{e1_n:>7.2f} % {e1_F:>7.2f} % {e1_F-e1_n:>+7.2f}pp  {t_n:>8}")

    print()
    print("=" * 90)
    print("INTERPRETACIÓN")
    print("=" * 90)
    f1nf_base = f1_from_counts(*results[0][0][b50])[0]
    e1nf_base = 100*results[0][2][b50][0]/max(results[0][2][b50][1],1)
    f1nf_max  = f1_from_counts(*results[-1][0][b50])[0]
    e1nf_max  = 100*results[-1][2][b50][0]/max(results[-1][2][b50][1],1)
    print(f"  Bin 50-80 m, métricas SIN filtrar:")
    print(f"    F1 con cmax_range={values[0]:.0f}: {f1nf_base:.2f} %")
    print(f"    F1 con cmax_range={values[-1]:.0f}: {f1nf_max:.2f} %  (Δ = {f1nf_max-f1nf_base:+.2f} pp)")
    print(f"    E1 con cmax_range={values[0]:.0f}: {e1nf_base:.2f} %")
    print(f"    E1 con cmax_range={values[-1]:.0f}: {e1nf_max:.2f} %  (Δ = {e1nf_max-e1nf_base:+.2f} pp)")
    print()
    if e1nf_max - e1nf_base > 3.0:
        print("  → Subir cluster_max_range RECUPERA instancias a larga distancia.")
        print("    El valor 50 m está dejando obstáculos sin clusterizar.")
    elif e1nf_max - e1nf_base < 0.5:
        print("  → Subir cluster_max_range NO recupera apenas instancias.")
        print("    Confirma que el clustering pierde coherencia más allá de 50 m.")
    else:
        print("  → Mejora marginal al subir el rango. Decisión revisable según trade-off.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="08")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--max_frames", type=int, default=None)
    ap.add_argument("--min_pts", type=int, default=10)
    ap.add_argument("--values", type=float, nargs='+', default=[50.0, 65.0, 80.0],
                    help="Lista de valores de cluster_max_range a sweepear (m)")
    args = ap.parse_args()

    vel_dir = get_velodyne_dir(args.seq)
    lab_dir = get_labels_dir(args.seq, use_curb=True)
    ids = sorted({int(f.stem) for f in vel_dir.glob('*.bin')} &
                 {int(f.stem) for f in lab_dir.glob('*.label')})[::args.stride]
    if args.max_frames:
        ids = ids[:args.max_frames]

    obs_set = set(int(x) for x in OBSTACLE_LABELS) | {int(CURB_LABEL)}
    ignore_set = set(int(x) for x in IGNORE_LABELS)
    n_bins = len(DISTANCE_BINS) - 1

    print("=" * 90)
    print("SWEEP cluster_max_range  ·  ¿dónde colapsa el clustering en sí mismo?")
    print("=" * 90)
    print(f"  KITTI seq {args.seq}, stride {args.stride}, {len(ids)} frames")
    print(f"  min_pts = {args.min_pts}")
    print(f"  Valores de cluster_max_range: {args.values}")
    print(f"  Bins de distancia: {DISTANCE_BINS} m")

    results = []
    for cmax in args.values:
        print(f"\n  → Procesando cluster_max_range = {cmax} m ...")
        res = run_one_cmaxrange(cmax, ids, args.seq, args.min_pts,
                                 obs_set, ignore_set, n_bins)
        results.append(res)
        report_one(cmax, n_bins, *res)

    # Informe comparativo final
    if len(args.values) > 1:
        report_sweep(args.values, results, n_bins)


if __name__ == "__main__":
    main()
