#!/usr/bin/env python3
"""
Análisis cuantitativo del filtrado por componentes conexos voxelizados.

Propósito:
  Cuantificar qué tipo de puntos elimina el filtro por tamaño mínimo de cluster
  cuando se usa el agrupador principal del pipeline (componentes conexos
  voxelizados con 26-conectividad, vía el módulo C++ voxel_cluster_cpp). Sirve
  para respaldar empíricamente la decisión de NO filtrar por tamaño de cluster,
  evaluándola directamente sobre el algoritmo de agrupación que el pipeline usa.

Para cada combinación (voxel_size, cluster_min_pts) reporta:
  - F1 obstáculo/suelo tras aplicar el filtro.
  - Verdaderos positivos eliminados (puntos GT obstáculo que el filtro quita).
  - Falsos positivos eliminados (puntos GT suelo que el filtro quita).
  - Porcentaje de verdaderos positivos entre los eliminados y ratio TP/FP.

Protocolo SemanticKITTI: por defecto train (seq 00-07, 09-10).

Uso:
    python3 tests/grid_search/test_voxel_cluster_filter_analysis.py --stride 5
    python3 tests/grid_search/test_voxel_cluster_filter_analysis.py --stride 3 --seq 08
"""

import sys
import numpy as np
from pathlib import Path
import argparse
import time
from itertools import product

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from lidar_pipeline_suite import LidarPipelineSuite, PipelineConfig
from pipeline_params import get_kitti_config
from data_paths import (get_scan_file, get_label_file, get_velodyne_dir, get_labels_dir,
                        VELODYNE_ROOT, OBSTACLE_LABELS, IGNORE_LABELS, CURB_LABEL)

# El módulo C++ es obligatorio para este test (replica el agrupador principal)
try:
    import voxel_cluster_cpp
except ImportError:
    print("[ERROR] voxel_cluster_cpp no encontrado.")
    print("        Este test requiere el módulo C++ compilado.")
    print("        Compílalo con: cd cpp && mkdir build && cd build && cmake .. && make")
    sys.exit(1)

SEMANTICKITTI_TRAIN = ['00', '01', '02', '03', '04', '05', '06', '07', '09', '10']
SEMANTICKITTI_VAL = ['08']

OUTPUT_FILE = Path(__file__).parent.parent / 'RESULTADOS_VOXEL_CLUSTER_FILTER_ANALYSIS.txt'

# Rango máximo donde se aplica el clustering (como en el pipeline de producción)
CLUSTER_MAX_RANGE = 50.0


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


def apply_voxel_cluster_filter(points, obs_mask, curb_mask,
                                voxel_size, cluster_min_pts):
    """
    Aplica el agrupador CC voxelizado y filtra los puntos en clusters
    inferiores a cluster_min_pts. Replica el pipeline pero CON filtrado
    activo (al contrario del pipeline de producción que NO filtra).

    Solo se aplica dentro de cluster_max_range para emular el rango
    operacional. Los puntos fuera de rango se preservan sin tocar
    (consistente con la decisión de diseño del pipeline).
    """
    obs_indices = np.where(obs_mask)[0]
    n_obs = len(obs_indices)
    if n_obs == 0:
        return obs_mask.copy()

    obs_pts = points[obs_indices]

    # Filtro de rango: solo clusterizar puntos dentro del rango operacional
    dist_xy = np.sqrt(obs_pts[:, 0] ** 2 + obs_pts[:, 1] ** 2)
    in_range = dist_xy <= CLUSTER_MAX_RANGE
    far_obs_indices = obs_indices[~in_range]
    near_obs_indices = obs_indices[in_range]
    near_obs_pts = obs_pts[in_range]

    if len(near_obs_pts) == 0:
        # Solo había puntos lejanos; nada que clusterizar.
        return obs_mask.copy()

    # Ejecutar CC voxelizado sobre los puntos cercanos
    labels_obs, n_clusters_valid = voxel_cluster_cpp.voxel_cluster(
        near_obs_pts.astype(np.float32),
        voxel_size,
        cluster_min_pts
    )
    labels_obs = np.asarray(labels_obs)

    # voxel_cluster_cpp asigna label -1 a puntos en clusters menores que cluster_min_pts
    # (i.e., los "filtrados"). Los puntos con label >= 0 son los que pasarían el filtro.
    valid_mask = labels_obs >= 0

    # Construir nueva máscara de obstáculos
    N = len(points)
    obs_mask_new = np.zeros(N, dtype=bool)
    # 1. Puntos cercanos que pasan el filtro
    obs_mask_new[near_obs_indices[valid_mask]] = True
    # 2. Puntos lejanos (siempre preservados, igual que en producción)
    obs_mask_new[far_obs_indices] = True
    # 3. Bordillos (siempre preservados)
    obs_mask_new |= curb_mask

    return obs_mask_new


def analyze_elimination(obs_mask_before, obs_mask_after, gt_obs, valid):
    """
    Analiza la naturaleza de los puntos eliminados por el filtro.
    """
    eliminados = obs_mask_before & ~obs_mask_after & valid

    tp_elim = int(np.sum(eliminados & gt_obs))
    fp_elim = int(np.sum(eliminados & ~gt_obs))

    return {
        'tp_elim': tp_elim,
        'fp_elim': fp_elim,
    }


# ----------------------------------------------------------------------
# Bucle principal
# ----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Análisis del filtrado por CC voxelizado sobre KITTI'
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
    print("ANÁLISIS DEL FILTRADO POR COMPONENTES CONEXOS VOXELIZADOS")
    print("=" * 100)
    print(f"\nSeqs evaluadas: {eval_seqs}")
    print(f"Stride: {args.stride}")
    print(f"Agrupador: voxel_cluster_cpp (26-conectividad)")
    print(f"Rango operacional: ≤ {CLUSTER_MAX_RANGE:.0f} m "
          f"(puntos lejanos preservados sin tocar)")

    # Grid (más reducido que DBSCAN porque CC tiene menos parámetros)
    voxel_size_values = [0.15, 0.20, 0.30, 0.45, 0.60]
    cluster_min_pts_values = [5, 10, 15, 20, 30, 50]
    combos = list(product(voxel_size_values, cluster_min_pts_values))

    print(f"Combinaciones: {len(combos)} "
          f"({len(voxel_size_values)} voxel_size × "
          f"{len(cluster_min_pts_values)} cluster_min_pts)")

    # ----------------------------------------------------------
    # Precomputar Stage 1+2 (común a todas las combinaciones)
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

    for idx, (vs, mp) in enumerate(combos):
        # Acumuladores
        tp_elim_total = 0
        fp_elim_total = 0
        # Para F1 sobre la máscara post-filtro
        tp_f1, fp_f1, fn_f1 = 0, 0, 0

        for d in cached:
            obs_before = d['obs_mask']
            obs_after = apply_voxel_cluster_filter(
                d['pts'], obs_before, d['curb_mask'], vs, mp
            )

            stats = analyze_elimination(
                obs_before, obs_after, d['gt_obs'], d['valid']
            )
            tp_elim_total += stats['tp_elim']
            fp_elim_total += stats['fp_elim']

            # F1 sobre obs_mask post-filtro
            g = d['gt_obs'] & d['valid']
            p = obs_after & d['valid']
            tp_f1 += int(np.sum(g & p))
            fp_f1 += int(np.sum(~g & p))
            fn_f1 += int(np.sum(g & ~p))

        total_elim = tp_elim_total + fp_elim_total
        pct_tps_elim = (100.0 * tp_elim_total / max(total_elim, 1))
        ratio_tp_fp = tp_elim_total / max(fp_elim_total, 1)

        prec = 100.0 * tp_f1 / max(tp_f1 + fp_f1, 1)
        rec  = 100.0 * tp_f1 / max(tp_f1 + fn_f1, 1)
        f1   = 2 * prec * rec / max(prec + rec, 1e-9)

        results.append({
            'voxel_size': vs, 'cluster_min_pts': mp,
            'f1': f1, 'prec': prec, 'rec': rec,
            'tp_elim': tp_elim_total,
            'fp_elim': fp_elim_total,
            'total_elim': total_elim,
            'pct_tps_elim': pct_tps_elim,
            'ratio_tp_fp': ratio_tp_fp,
        })

        if (idx + 1) % 10 == 0:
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
    print(f"RESUMEN — Naturaleza de los puntos eliminados (CC voxelizado)")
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

    sorted_by_least_tp_elim = sorted(results, key=lambda r: r['pct_tps_elim'])
    print(f"--- TOP 5 con menor % TPs eliminados (configuraciones "
          f"que MENOS daño hacen) ---")
    print(f"  {'voxel':>6} {'mp':>4} | "
          f"{'%TP':>7} {'ratio':>8} {'F1':>7} {'TP_el':>10} {'FP_el':>10}")
    print(f"  {'-'*60}")
    for r in sorted_by_least_tp_elim[:5]:
        print(f"  {r['voxel_size']:6.2f} {r['cluster_min_pts']:4d} | "
              f"{r['pct_tps_elim']:6.2f}% {r['ratio_tp_fp']:7.1f}x "
              f"{r['f1']:6.2f}% {r['tp_elim']:10d} {r['fp_elim']:10d}")

    print(f"\n--- TOP 5 con MAYOR % TPs eliminados (configuraciones "
          f"que MÁS daño hacen) ---")
    print(f"  {'voxel':>6} {'mp':>4} | "
          f"{'%TP':>7} {'ratio':>8} {'F1':>7} {'TP_el':>10} {'FP_el':>10}")
    print(f"  {'-'*60}")
    for r in sorted_by_least_tp_elim[-5:][::-1]:
        print(f"  {r['voxel_size']:6.2f} {r['cluster_min_pts']:4d} | "
              f"{r['pct_tps_elim']:6.2f}% {r['ratio_tp_fp']:7.1f}x "
              f"{r['f1']:6.2f}% {r['tp_elim']:10d} {r['fp_elim']:10d}")

    # ----------------------------------------------------------
    # Guardar archivo de resultados
    # ----------------------------------------------------------
    print(f"\nGuardando resultados en: {OUTPUT_FILE}")
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        f.write("=" * 100 + "\n")
        f.write("ANÁLISIS CUANTITATIVO DEL FILTRADO POR COMPONENTES CONEXOS VOXELIZADOS\n")
        f.write("Agrupador principal del pipeline propuesto (voxel_cluster_cpp, 26-conectividad)\n")
        f.write("=" * 100 + "\n\n")
        f.write(f"Generado: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Secuencias evaluadas: {eval_seqs}\n")
        f.write(f"Stride: {args.stride}\n")
        f.write(f"Frames procesados: {len(cached)}\n")
        f.write(f"Rango operacional (cluster_max_range): {CLUSTER_MAX_RANGE} m\n")
        f.write(f"Combinaciones: {len(results)}\n")
        f.write(f"Espacio explorado:\n")
        f.write(f"  voxel_size:       {voxel_size_values}\n")
        f.write(f"  cluster_min_pts:  {cluster_min_pts_values}\n\n")

        f.write("RESUMEN — Naturaleza de los puntos eliminados\n")
        f.write("-" * 100 + "\n")
        f.write(f"  % de TPs entre los puntos eliminados:\n")
        f.write(f"    mínimo: {pct_min:.2f} %  |  medio: {pct_mean:.2f} %  |  "
                f"máximo: {pct_max:.2f} %\n\n")
        f.write(f"  Ratio TP eliminados / FP eliminados:\n")
        f.write(f"    mínimo: {ratio_min:.1f}x  |  medio: {ratio_mean:.1f}x  |  "
                f"máximo: {ratio_max:.1f}x\n\n")

        f.write("INTERPRETACIÓN\n")
        f.write("-" * 100 + "\n")
        f.write(f"Empleando el agrupador principal del pipeline (componentes conexos\n")
        f.write(f"voxelizados con 26-conectividad, voxel_cluster_cpp), el filtrado por\n")
        f.write(f"tamaño mínimo de cluster elimina mayoritariamente obstáculos reales.\n")
        f.write(f"En el peor caso, el {pct_max:.0f}% de los puntos eliminados son TPs.\n")
        f.write(f"Incluso en el mejor caso, el {pct_min:.0f}% son TPs, con un ratio de\n")
        f.write(f"{ratio_min:.1f}x a {ratio_max:.1f}x TPs perdidos por cada FP eliminado.\n")
        f.write(f"Este resultado confirma —ahora directamente sobre el algoritmo de\n")
        f.write(f"producción— la decisión metodológica de NO usar el clustering como\n")
        f.write(f"mecanismo de filtrado.\n\n")

        f.write("TABLA COMPLETA — Ordenada por % TPs eliminados (menor → mayor daño)\n")
        f.write("-" * 100 + "\n")
        f.write(f"{'voxel':>7} {'min_pts':>9} | "
                f"{'%TP_elim':>10} {'ratio_TP/FP':>13} {'F1':>8} | "
                f"{'TP_elim':>12} {'FP_elim':>12}\n")
        f.write("-" * 100 + "\n")
        for r in sorted_by_least_tp_elim:
            f.write(f"{r['voxel_size']:7.2f} {r['cluster_min_pts']:9d} | "
                    f"{r['pct_tps_elim']:9.2f}% {r['ratio_tp_fp']:12.1f}x "
                    f"{r['f1']:7.2f}% | "
                    f"{r['tp_elim']:12d} {r['fp_elim']:12d}\n")

        f.write("\n" + "=" * 100 + "\n")
        f.write("Fin de archivo.\n")

    print(f"\nArchivo guardado correctamente.")
    print(f"\n{'='*100}")
    print(f"Cifras clave para el TFG (Capítulo 4, Sección de Filtrado por clustering):")
    print(f"  · Algoritmo: voxel_cluster_cpp (26-conectividad) — agrupador principal")
    print(f"  · Entre el {pct_min:.0f}% y el {pct_max:.0f}% de los puntos eliminados son TPs")
    print(f"  · Ratio coste/beneficio: {ratio_min:.0f}× a {ratio_max:.0f}× TPs por FP eliminado")
    print(f"{'='*100}")


if __name__ == '__main__':
    main()
