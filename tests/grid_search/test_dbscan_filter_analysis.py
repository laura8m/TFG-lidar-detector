#!/usr/bin/env python3
"""
Análisis cuantitativo del filtrado DBSCAN: ¿qué tipo de puntos se eliminan?

Para cada combinación del grid search, reporta no solo F1 sino también:
  - TP eliminados:    puntos GT obstáculo que el filtro quita de obs_mask
  - FP eliminados:    puntos GT no-obstáculo (suelo) que el filtro quita
  - % TP sobre total: TP_eliminados / (TP_eliminados + FP_eliminados)
  - Ratio TP/FP:      cuántos verdaderos positivos se pierden por cada
                      falso positivo que se elimina.

El objetivo es respaldar empíricamente la decisión metodológica de NO usar
DBSCAN como filtro, documentando con cifras exactas que el filtrado destruye
recall sobre obstáculos reales para limpiar pocos falsos positivos.

Protocolo SemanticKITTI: train (seq 00-07, 09-10) por defecto.

Uso:
    python3 tests/grid_search/test_dbscan_filter_analysis.py --stride 5
    python3 tests/grid_search/test_dbscan_filter_analysis.py --stride 3 --seq 00 01 02
"""

import sys
import numpy as np
from pathlib import Path
import argparse
import time
from itertools import product
from sklearn.cluster import DBSCAN

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from lidar_pipeline_suite import LidarPipelineSuite, PipelineConfig
from pipeline_params import get_kitti_config
from data_paths import (get_scan_file, get_label_file, get_velodyne_dir, get_labels_dir,
                        VELODYNE_ROOT, OBSTACLE_LABELS, IGNORE_LABELS, CURB_LABEL)

SEMANTICKITTI_TRAIN = ['00', '01', '02', '03', '04', '05', '06', '07', '09', '10']
SEMANTICKITTI_VAL = ['08']

OUTPUT_FILE = Path(__file__).parent.parent / 'RESULTADOS_DBSCAN_FILTER_ANALYSIS.txt'


# ----------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------

def discover_scan_ids(seq, stride=5):
    vel_dir = get_velodyne_dir(seq)
    lab_dir = get_labels_dir(seq, use_curb=True)
    if not vel_dir.exists() or not lab_dir.exists():
        return []
    vel_ids = {int(f.stem) for f in vel_dir.glob('*.bin')}
    lab_ids = {int(f.stem) for f in lab_dir.glob('*.label')}
    return sorted(vel_ids & lab_ids)[::stride]


def replay_dbscan(points, obs_mask, curb_mask, eps, min_samples, min_pts):
    """Aplica DBSCAN + filtro por tamaño de cluster sobre obs_mask."""
    obs_indices = np.where(obs_mask)[0]
    n_obs = len(obs_indices)
    if n_obs == 0:
        return obs_mask.copy()

    obs_pts = points[obs_indices]

    # Voxel downsampling
    voxel_size = eps * 0.3
    vox_coords = np.floor(obs_pts / voxel_size).astype(np.int32)
    vox_keys = (vox_coords[:, 0].astype(np.int64) * 1000003 +
                vox_coords[:, 1].astype(np.int64) * 1009 +
                vox_coords[:, 2].astype(np.int64))

    unique_keys, inverse, counts = np.unique(vox_keys, return_inverse=True, return_counts=True)
    n_voxels = len(unique_keys)
    voxel_centroids = np.column_stack([
        np.bincount(inverse, weights=obs_pts[:, d], minlength=n_voxels)
        for d in range(3)
    ]) / counts[:, np.newaxis]

    db = DBSCAN(eps=eps, min_samples=max(2, min_samples // 2), n_jobs=1)
    voxel_labels = db.fit_predict(voxel_centroids.astype(np.float32))
    cluster_labels_obs = voxel_labels[inverse]

    max_label = cluster_labels_obs.max()
    N = len(points)
    if max_label >= 0:
        cluster_sizes = np.bincount(cluster_labels_obs[cluster_labels_obs >= 0],
                                     minlength=max_label + 1)
        point_cluster_size = np.where(
            cluster_labels_obs >= 0,
            cluster_sizes[cluster_labels_obs.clip(0)], 0)
        valid_mask_obs = point_cluster_size >= min_pts
    else:
        valid_mask_obs = np.zeros(n_obs, dtype=bool)

    obs_mask_new = np.zeros(N, dtype=bool)
    obs_mask_new[obs_indices[valid_mask_obs]] = True
    obs_mask_new |= curb_mask
    return obs_mask_new


def analyze_elimination(obs_mask_before, obs_mask_after, gt_obs, valid):
    """
    Analiza la naturaleza de los puntos eliminados por el filtro.

    Args:
        obs_mask_before: máscara de obstáculos ANTES del filtro DBSCAN
        obs_mask_after:  máscara de obstáculos DESPUÉS del filtro DBSCAN
        gt_obs:          ground truth (True = obstáculo)
        valid:           máscara de puntos no-IGNORE

    Returns:
        dict con tp_elim, fp_elim, tp_kept, fp_kept
    """
    eliminados = obs_mask_before & ~obs_mask_after & valid
    mantenidos = obs_mask_before & obs_mask_after & valid

    tp_elim = int(np.sum(eliminados & gt_obs))
    fp_elim = int(np.sum(eliminados & ~gt_obs))
    tp_kept = int(np.sum(mantenidos & gt_obs))
    fp_kept = int(np.sum(mantenidos & ~gt_obs))

    return {
        'tp_elim': tp_elim,
        'fp_elim': fp_elim,
        'tp_kept': tp_kept,
        'fp_kept': fp_kept,
    }


# ----------------------------------------------------------------------
# Bucle principal
# ----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Análisis cuantitativo del filtrado DBSCAN sobre KITTI'
    )
    parser.add_argument('--stride', type=int, default=5)
    parser.add_argument('--seq', nargs='*', default=None,
                        help='Secuencias específicas (por defecto: TRAIN completo)')
    args = parser.parse_args()

    # Determinar secuencias
    available = set()
    if VELODYNE_ROOT.exists():
        available = {d.name for d in VELODYNE_ROOT.iterdir() if d.is_dir()}

    if args.seq:
        eval_seqs = [s for s in args.seq if s in available]
    else:
        eval_seqs = [s for s in SEMANTICKITTI_TRAIN if s in available]

    if not eval_seqs:
        print("[ERROR] No hay secuencias disponibles para evaluar.")
        return

    print("=" * 100)
    print("ANÁLISIS DBSCAN FILTER — qué puntos elimina el filtro por tamaño de cluster")
    print("=" * 100)
    print(f"\nSeqs evaluadas: {eval_seqs}")
    print(f"Stride: {args.stride}")

    # Grid
    eps_values = [0.4, 0.6, 0.8, 1.0, 1.2, 1.5]
    min_samples_values = [5, 8, 12, 16]
    min_pts_values = [5, 10, 15, 20, 30]
    combos = list(product(eps_values, min_samples_values, min_pts_values))

    print(f"Combinaciones: {len(combos)} "
          f"({len(eps_values)} eps × {len(min_samples_values)} ms × {len(min_pts_values)} mp)")

    # ----------------------------------------------------------
    # Precomputar Stage 1+2 (sin Stage 3 — DBSCAN aplica sobre obs_mask)
    # ----------------------------------------------------------
    print(f"\nPrecomputando Stage 1+2 (PW++ + WR + Curb)...")
    cfg = get_kitti_config(curb=True)
    cfg.enable_cluster_filtering = False
    cfg.verbose = False
    pipe = LidarPipelineSuite(cfg)

    cached = []
    t_cache = time.time()
    for seq in eval_seqs:
        sids = discover_scan_ids(seq, args.stride)
        for sid in sids:
            pts = np.fromfile(
                str(get_scan_file(seq, sid)), dtype=np.float32
            ).reshape(-1, 4)[:, :3]
            lbl = np.fromfile(
                str(get_label_file(seq, sid, use_curb=True)), dtype=np.uint32
            ) & 0xFFFF
            r = pipe.stage2_complete(pts)
            gt_obs = np.isin(lbl, OBSTACLE_LABELS)
            valid = ~np.isin(lbl, IGNORE_LABELS)
            cached.append({
                'pts': pts,
                'obs_mask': r['obs_mask'],
                'curb_mask': r.get('curb_mask', np.zeros(len(pts), dtype=bool)),
                'gt_obs': gt_obs,
                'valid': valid,
            })
    print(f"  {len(cached)} frames cacheados en {time.time()-t_cache:.0f}s")

    # ----------------------------------------------------------
    # Grid search: F1 + análisis de eliminación
    # ----------------------------------------------------------
    print(f"\n--- ANÁLISIS: {len(combos)} combinaciones ---")
    results = []
    t0 = time.time()

    for idx, (eps, ms, mp) in enumerate(combos):
        # Acumuladores
        tp_elim_total = 0
        fp_elim_total = 0
        tp_kept_total = 0
        fp_kept_total = 0
        # Para F1 sobre la máscara post-filtro
        tp_f1, fp_f1, fn_f1 = 0, 0, 0

        for d in cached:
            obs_before = d['obs_mask']
            obs_after = replay_dbscan(
                d['pts'], obs_before, d['curb_mask'], eps, ms, mp
            )

            # Análisis del filtrado
            stats = analyze_elimination(
                obs_before, obs_after, d['gt_obs'], d['valid']
            )
            tp_elim_total += stats['tp_elim']
            fp_elim_total += stats['fp_elim']
            tp_kept_total += stats['tp_kept']
            fp_kept_total += stats['fp_kept']

            # F1 sobre obs_mask post-filtro
            g = d['gt_obs'] & d['valid']
            p = obs_after & d['valid']
            tp_f1 += int(np.sum(g & p))
            fp_f1 += int(np.sum(~g & p))
            fn_f1 += int(np.sum(g & ~p))

        # Métricas derivadas
        total_elim = tp_elim_total + fp_elim_total
        pct_tps_elim = (100.0 * tp_elim_total / max(total_elim, 1))
        ratio_tp_fp = tp_elim_total / max(fp_elim_total, 1)

        prec = 100.0 * tp_f1 / max(tp_f1 + fp_f1, 1)
        rec  = 100.0 * tp_f1 / max(tp_f1 + fn_f1, 1)
        f1   = 2 * prec * rec / max(prec + rec, 1e-9)

        results.append({
            'eps': eps, 'ms': ms, 'mp': mp,
            'f1': f1, 'prec': prec, 'rec': rec,
            'tp_elim': tp_elim_total,
            'fp_elim': fp_elim_total,
            'total_elim': total_elim,
            'pct_tps_elim': pct_tps_elim,
            'ratio_tp_fp': ratio_tp_fp,
        })

        if (idx + 1) % 20 == 0:
            elapsed = time.time() - t0
            eta = elapsed / (idx + 1) * (len(combos) - idx - 1)
            print(f"  [{idx+1}/{len(combos)}] ETA: {eta:.0f}s")

    elapsed = time.time() - t0
    print(f"\nGrid search completado en {elapsed:.0f}s")

    # ----------------------------------------------------------
    # Reporte
    # ----------------------------------------------------------
    pct_arr = np.array([r['pct_tps_elim'] for r in results])
    ratio_arr = np.array([r['ratio_tp_fp'] for r in results])

    pct_min, pct_max = pct_arr.min(), pct_arr.max()
    pct_mean = pct_arr.mean()
    ratio_min, ratio_max = ratio_arr.min(), ratio_arr.max()
    ratio_mean = ratio_arr.mean()

    # Salida en consola
    print(f"\n{'='*100}")
    print(f"RESUMEN — Naturaleza de los puntos eliminados por el filtro DBSCAN")
    print(f"{'='*100}")
    print(f"  Combinaciones evaluadas: {len(results)}")
    print(f"  Frames: {len(cached)}  |  Seqs: {eval_seqs}")
    print(f"")
    print(f"  % de TPs en los puntos eliminados:")
    print(f"    mínimo: {pct_min:.2f} %  |  medio: {pct_mean:.2f} %  |  máximo: {pct_max:.2f} %")
    print(f"")
    print(f"  Ratio TP eliminados / FP eliminados:")
    print(f"    mínimo: {ratio_min:.1f}×  |  medio: {ratio_mean:.1f}×  |  máximo: {ratio_max:.1f}×")
    print(f"")

    # Top 5 con menos daño (menos TPs eliminados sobre total)
    sorted_by_least_tp_elim = sorted(results, key=lambda r: r['pct_tps_elim'])
    print(f"--- TOP 5 con menor % TPs eliminados (configuraciones "
          f"que MENOS daño hacen) ---")
    print(f"  {'eps':>5} {'ms':>4} {'mp':>4} | "
          f"{'%TP':>7} {'ratio':>8} {'F1':>7} {'TP_el':>10} {'FP_el':>10}")
    print(f"  {'-'*60}")
    for r in sorted_by_least_tp_elim[:5]:
        print(f"  {r['eps']:5.1f} {r['ms']:4d} {r['mp']:4d} | "
              f"{r['pct_tps_elim']:6.2f}% {r['ratio_tp_fp']:7.1f}x "
              f"{r['f1']:6.2f}% {r['tp_elim']:10d} {r['fp_elim']:10d}")

    # Top 5 con más daño
    print(f"\n--- TOP 5 con MAYOR % TPs eliminados (configuraciones "
          f"que MÁS daño hacen) ---")
    print(f"  {'eps':>5} {'ms':>4} {'mp':>4} | "
          f"{'%TP':>7} {'ratio':>8} {'F1':>7} {'TP_el':>10} {'FP_el':>10}")
    print(f"  {'-'*60}")
    for r in sorted_by_least_tp_elim[-5:][::-1]:
        print(f"  {r['eps']:5.1f} {r['ms']:4d} {r['mp']:4d} | "
              f"{r['pct_tps_elim']:6.2f}% {r['ratio_tp_fp']:7.1f}x "
              f"{r['f1']:6.2f}% {r['tp_elim']:10d} {r['fp_elim']:10d}")

    # ----------------------------------------------------------
    # Guardar archivo de resultados
    # ----------------------------------------------------------
    print(f"\nGuardando resultados en: {OUTPUT_FILE}")
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        f.write("=" * 100 + "\n")
        f.write("ANÁLISIS CUANTITATIVO DEL FILTRADO DBSCAN\n")
        f.write("¿Qué tipo de puntos elimina el filtro por tamaño mínimo de cluster?\n")
        f.write("=" * 100 + "\n\n")
        f.write(f"Generado: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Secuencias evaluadas: {eval_seqs}\n")
        f.write(f"Stride: {args.stride}\n")
        f.write(f"Frames procesados: {len(cached)}\n")
        f.write(f"Combinaciones: {len(results)} "
                f"(eps × min_samples × min_pts = "
                f"{len(eps_values)} × {len(min_samples_values)} × {len(min_pts_values)})\n")
        f.write(f"Espacio explorado:\n")
        f.write(f"  cluster_eps:          {eps_values}\n")
        f.write(f"  cluster_min_samples:  {min_samples_values}\n")
        f.write(f"  cluster_min_pts:      {min_pts_values}\n\n")

        f.write("RESUMEN — Naturaleza de los puntos eliminados\n")
        f.write("-" * 100 + "\n")
        f.write(f"  % de TPs entre los puntos eliminados:\n")
        f.write(f"    mínimo: {pct_min:.2f} %  |  medio: {pct_mean:.2f} %  |  máximo: {pct_max:.2f} %\n\n")
        f.write(f"  Ratio TP eliminados / FP eliminados:\n")
        f.write(f"    mínimo: {ratio_min:.1f}x  |  medio: {ratio_mean:.1f}x  |  máximo: {ratio_max:.1f}x\n\n")

        f.write("INTERPRETACIÓN\n")
        f.write("-" * 100 + "\n")
        f.write(f"En el peor de los casos, el {pct_max:.0f} % de los puntos eliminados por el filtro\n")
        f.write(f"corresponden a obstáculos reales (verdaderos positivos), con un ratio de hasta\n")
        f.write(f"{ratio_max:.0f} verdaderos positivos perdidos por cada falso positivo eliminado.\n")
        f.write(f"Incluso en el mejor caso documentado, el filtro destruye {pct_min:.0f} % de TPs\n")
        f.write(f"(ratio {ratio_min:.1f}×). Esto justifica empíricamente la decisión de NO usar el\n")
        f.write(f"clustering como mecanismo de filtrado en el pipeline propuesto.\n\n")

        f.write("TABLA COMPLETA — Ordenada por % TPs eliminados (menor → mayor daño)\n")
        f.write("-" * 100 + "\n")
        f.write(f"{'eps':>6} {'ms':>4} {'mp':>4} | "
                f"{'%TP_elim':>10} {'ratio_TP/FP':>13} {'F1':>8} | "
                f"{'TP_elim':>12} {'FP_elim':>12} {'TP_kept':>12} {'FP_kept':>12}\n")
        f.write("-" * 100 + "\n")
        for r in sorted_by_least_tp_elim:
            f.write(f"{r['eps']:6.1f} {r['ms']:4d} {r['mp']:4d} | "
                    f"{r['pct_tps_elim']:9.2f}% {r['ratio_tp_fp']:12.1f}x "
                    f"{r['f1']:7.2f}% | "
                    f"{r['tp_elim']:12d} {r['fp_elim']:12d} "
                    f"{tp_kept_total:12d} {fp_kept_total:12d}\n")

        f.write("\n" + "=" * 100 + "\n")
        f.write("Fin de archivo.\n")

    print(f"\nArchivo guardado correctamente.")
    print(f"\n{'='*100}")
    print(f"Cifras clave para el TFG (Capítulo 4, Sección de Filtrado por clustering):")
    print(f"  · Entre el {pct_min:.0f} % y el {pct_max:.0f} % de los puntos eliminados son TPs")
    print(f"  · Ratio coste/beneficio: {ratio_min:.0f}× a {ratio_max:.0f}× TPs perdidos por FP eliminado")
    print(f"{'='*100}")


if __name__ == '__main__':
    main()
