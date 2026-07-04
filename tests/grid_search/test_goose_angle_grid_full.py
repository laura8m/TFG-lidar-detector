#!/usr/bin/env python3
"""
Grid 1D del ángulo máximo de la normal del detector de bordillos sobre GOOSE val.

Propósito:
  Barrer el parámetro `curb_normal_angle_max` y evaluar simultáneamente las
  métricas relevantes para identificar el ángulo Pareto-óptimo entre precisión y
  recall de bordillos.

Métricas evaluadas por ángulo:
  1. CurbF1 sintético (precisión/recall/F1 sobre todos los puntos de bordillo).
  2. Recall del conjunto físico de bordillos (criterio del cuartil superior,
     restringido a bordillos de altura suficiente típicos en entorno urbano).
  3. F1 binario obstáculo/suelo global.

Ángulos evaluados: {62, 65, 68, 70, 72, 75}°

Produce:
  Tabla por ángulo y análisis Pareto, incluyendo un F1 compuesto entre el CurbF1
  sintético y el recall del conjunto físico.

Uso:
    python3 tests/grid_search/test_goose_angle_grid_full.py --n_frames 100
"""

import argparse, sys, time, glob
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from lidar_pipeline_suite import LidarPipelineSuite
from pipeline_params import get_goose_config
from data_paths import (GOOSE_OBSTACLE_LABELS, GOOSE_IGNORE_LABELS,
                        GOOSE_CURB_LABEL, GOOSE_DATA_ROOT)

GOOSE_ROAD_LABELS = [3, 7, 9, 11, 23, 24, 26, 31, 50]
GOOSE_SIDEWALK_LABELS = [21]


def iter_goose_frames(data_dir, max_frames=None, min_curb_pts=50):
    """Itera frames pre-filtrando los que tienen al menos `min_curb_pts` puntos curb=22.
    Esto enfoca la evaluación en frames con bordillos suficientes."""
    label_files = sorted(glob.glob(str(data_dir / 'labels' / 'val' / '**' / '*.label'),
                                    recursive=True))
    lidar_root = data_dir / 'lidar' / 'val'
    out = []
    for lf in label_files:
        stem = Path(lf).stem.replace('_goose', '')
        bf = lidar_root / Path(lf).parent.name / f'{stem}_vls128.bin'
        if not bf.exists():
            continue
        # Pre-filtro: solo frames con suficientes puntos curb
        lbl = np.fromfile(lf, dtype=np.uint32) & 0xFFFF
        if (lbl == GOOSE_CURB_LABEL).sum() < min_curb_pts:
            continue
        out.append((str(bf), lf))
        if max_frames and len(out) >= max_frames:
            break
    return out


def evaluate_angle(frames, angle_deg):
    """Evalúa un ángulo midiendo synthetic CurbF1 + Physical Set Recall."""
    cfg = get_goose_config(curb=True)
    cfg.verbose = False
    cfg.curb_normal_angle_max = angle_deg
    pipe = LidarPipelineSuite(cfg)

    # Métricas sintéticas globales
    tp, fp, fn = 0, 0, 0
    curb_tp, curb_fp, curb_fn, curb_total = 0, 0, 0, 0

    # Métricas Physical Set h>=10cm top25
    ps_total = 0
    ps_det = 0

    for bf, lf in frames:
        pts = np.fromfile(bf, dtype=np.float32).reshape(-1, 4)[:, :3]
        lbl = np.fromfile(lf, dtype=np.uint32) & 0xFFFF
        n = min(len(pts), len(lbl))
        pts, lbl = pts[:n], lbl[:n]

        curb_mask = (lbl == GOOSE_CURB_LABEL)
        if curb_mask.sum() < 3:
            continue
        road_mask = np.isin(lbl, GOOSE_ROAD_LABELS)
        sidewalk_mask = np.isin(lbl, GOOSE_SIDEWALK_LABELS)
        gt_obs = np.isin(lbl, GOOSE_OBSTACLE_LABELS)
        valid = ~np.isin(lbl, GOOSE_IGNORE_LABELS)
        if road_mask.sum() < 10:
            continue

        r = pipe.stage2_complete(pts)
        obs = r['obs_mask']
        curb_det = r.get('curb_mask', np.zeros(n, dtype=bool))

        # Métricas globales
        g, p = gt_obs & valid, obs & valid
        tp += int(np.sum(g & p))
        fp += int(np.sum(~g & p))
        fn += int(np.sum(g & ~p))
        nc = int(curb_mask.sum())
        curb_total += nc
        curb_tp += int(np.sum(curb_mask & obs))
        curb_fp += int(np.sum(curb_det & ~curb_mask))
        curb_fn += int(np.sum(curb_mask & ~obs))

        # Physical Set: bordillos h>=10cm con criterio top25
        curb_pts = pts[curb_mask]
        curb_global_idx = np.where(curb_mask)[0]
        clusters = DBSCAN(eps=0.5, min_samples=3).fit(curb_pts[:, :2]).labels_
        tree_road = cKDTree(pts[road_mask, :2])
        tree_sw = (cKDTree(pts[sidewalk_mask, :2])
                    if sidewalk_mask.sum() >= 3 else None)

        for cid in np.unique(clusters):
            if cid < 0:
                continue
            cluster_local_mask = clusters == cid
            cluster_pts = curb_pts[cluster_local_mask]
            cluster_global_idx = curb_global_idx[cluster_local_mask]

            centroid = cluster_pts[:, :2].mean(axis=0)
            z_max_curb = float(cluster_pts[:, 2].max())
            z_min_curb = float(cluster_pts[:, 2].min())
            _, idx_road = tree_road.query(centroid, k=min(5, road_mask.sum()))
            z_road = float(np.median(pts[road_mask][np.atleast_1d(idx_road), 2]))
            z_sw = -np.inf
            if tree_sw is not None:
                dist_sw, idx_sw = tree_sw.query(centroid, k=min(5, sidewalk_mask.sum()))
                idx_sw = np.atleast_1d(idx_sw)
                dist_sw = np.atleast_1d(dist_sw)
                near_mask = dist_sw <= 2.0
                if near_mask.any():
                    z_sw = float(np.median(pts[sidewalk_mask][idx_sw[near_mask], 2]))
            z_step_top = max(z_max_curb, z_sw)
            z_step_bot = min(z_min_curb, z_road)
            height = z_step_top - z_step_bot

            # Filtrar a h>=10cm (urbanos típicos)
            if height < 0.10:
                continue
            ps_total += 1

            # top25 criterio
            z_thr = float(np.percentile(cluster_pts[:, 2], 75))
            top_local = cluster_pts[:, 2] >= z_thr
            top_global = cluster_global_idx[top_local]
            if int(obs[top_global].sum()) >= 1:
                ps_det += 1

    obs_p = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0
    obs_r = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0
    obs_f1 = 2 * obs_p * obs_r / max(obs_p + obs_r, 1e-9)
    cr = curb_tp / curb_total * 100 if curb_total > 0 else 0
    cp = curb_tp / (curb_tp + curb_fp) * 100 if (curb_tp + curb_fp) > 0 else 0
    cf1 = 2 * cp * cr / max(cp + cr, 1e-9)
    ps_recall = ps_det / max(ps_total, 1) * 100

    return {
        'angle': angle_deg,
        'f1_obs': obs_f1,
        'curb_r_global': cr,
        'curb_p_global': cp,
        'curb_f1_global': cf1,
        'ps_recall_h10_top25': ps_recall,
        'ps_total_h10': ps_total,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', type=str,
                    default=str(GOOSE_DATA_ROOT) if GOOSE_DATA_ROOT else None)
    ap.add_argument('--n_frames', type=int, default=None,
                    help='Limitar frames (default: TODOS los con curb≥min_curb_pts)')
    ap.add_argument('--min_curb_pts', type=int, default=50,
                    help='Mínimo puntos curb por frame (filtro pre-loop, default 50)')
    args = ap.parse_args()

    if args.data_dir is None:
        print('ERROR: GOOSE_DATA_ROOT no configurado.')
        return

    frames = iter_goose_frames(Path(args.data_dir), args.n_frames,
                                 min_curb_pts=args.min_curb_pts)
    print('=' * 100)
    print(f'GRID 1D ÁNGULO — GOOSE val ({len(frames)} frames con curb≥{args.min_curb_pts})')
    print('=' * 100)

    angles = [62, 65, 68, 70, 72, 75]
    print(f'  Ángulos a evaluar: {angles}°\n')
    print(f"  {'Ángulo':>7} | {'F1 obs':>7} {'CurbR':>7} {'CurbP':>7} {'CurbF1':>7} | "
          f"{'PS Recall h≥10 top25':>22} {'PS #curbs':>10}")
    print('  ' + '-' * 90)

    results = []
    for angle in angles:
        t0 = time.time()
        r = evaluate_angle(frames, angle)
        elapsed = time.time() - t0
        results.append(r)
        print(f"  {angle:>6}° | {r['f1_obs']:>6.2f}% {r['curb_r_global']:>6.2f}% "
              f"{r['curb_p_global']:>6.2f}% {r['curb_f1_global']:>6.2f}% | "
              f"{r['ps_recall_h10_top25']:>21.2f}% {r['ps_total_h10']:>10}  [{elapsed:.0f}s]")

    print('\n' + '=' * 100)
    print('  ANÁLISIS PARETO')
    print('=' * 100)
    best_cf1 = max(results, key=lambda r: r['curb_f1_global'])
    best_ps = max(results, key=lambda r: r['ps_recall_h10_top25'])
    best_f1obs = max(results, key=lambda r: r['f1_obs'])

    print(f"  Mejor CurbF1 sintético: {best_cf1['angle']}° → {best_cf1['curb_f1_global']:.2f}%")
    print(f"  Mejor Physical Set Recall h≥10 top25: {best_ps['angle']}° → "
           f"{best_ps['ps_recall_h10_top25']:.2f}%")
    print(f"  Mejor F1 obs/ground: {best_f1obs['angle']}° → {best_f1obs['f1_obs']:.2f}%")

    # Métrica compuesta: armónica entre CurbF1 y PS Recall
    def compound(r):
        a, b = r['curb_f1_global'], r['ps_recall_h10_top25']
        return 2 * a * b / max(a + b, 1e-9)
    for r in results:
        r['compound'] = compound(r)
    best_comp = max(results, key=lambda r: r['compound'])
    print(f"  Mejor F1 compuesto (CurbF1 × PS_Recall): {best_comp['angle']}° → "
           f"{best_comp['compound']:.2f}%")

    print('\n  Tabla ranking F1 compuesto:')
    for r in sorted(results, key=lambda r: -r['compound']):
        print(f"    {r['angle']}° → compound={r['compound']:.2f}%  "
               f"(CurbF1={r['curb_f1_global']:.2f}, PS_R={r['ps_recall_h10_top25']:.2f})")


if __name__ == '__main__':
    main()
