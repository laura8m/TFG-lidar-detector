#!/usr/bin/env python3
"""
Evaluación de detección de bordillos sobre el conjunto de bordillos físicos
de GOOSE val.

Reporta métricas de detección de bordillos comparables entre datasets:
  - Comparativa Wall Rejection vs Wall Rejection + detector de bordillos
  - Tres criterios de detección (any / top25 / ge50p)
  - Métricas BEV de navegabilidad con varios radios de gap

Motivación
----------
GOOSE etiqueta como `curb` (label 22) bordillos en escenas off-road y
suburbanas, pero mezcla anotaciones de transición plana con bordillos físicos
reales. Para una evaluación justa, se filtran las anotaciones por la altura
física real del cluster respecto al road adyacente y solo se evalúan los
bordillos cuya altura supera distintos umbrales (≥ N cm).

Parámetros del detector
-----------------------
Por defecto usa la configuración de GOOSE (curb_max_range=50m, normal_angle=75°),
que valida la robustez off-road con un re-tuning mínimo del YAML.

Con --kitti_params usa los mismos thresholds que KITTI (curb_max_range=30m,
normal_angle=65°) para medir la portabilidad cross-sensor sin re-tuning.

Uso:
    python3 tests/evaluation/test_goose_curb_physical_set.py --stride 5
    python3 tests/evaluation/test_goose_curb_physical_set.py --kitti_params
"""

import argparse
import numpy as np
import glob
from pathlib import Path
import sys
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from lidar_pipeline_suite import LidarPipelineSuite
from data_paths import GOOSE_DATA_ROOT
from pipeline_params import get_goose_config


CURB_LABEL = 22

# ROAD_LABELS = suelo a nivel inferior del escalón (EXCLUYE sidewalk, que está elevado)
GOOSE_ROAD_LABELS = [
    3,   # cobble
    7,   # bikeway
    9,   # pedestrian_crossing
    11,  # road_marking
    23,  # asphalt
    24,  # gravel
    26,  # rail_track
    31,  # soil
    50,  # low_grass
]
# SIDEWALK_LABELS = suelo a nivel superior del escalón
GOOSE_SIDEWALK_LABELS = [21]   # sidewalk


def main():
    parser = argparse.ArgumentParser(description='Physical Curb Set evaluation — GOOSE')
    parser.add_argument('--data_dir', type=str,
                        default=str(GOOSE_DATA_ROOT) if GOOSE_DATA_ROOT else None,
                        help='Directorio raíz de GOOSE val (con lidar/val y labels/val)')
    parser.add_argument('--stride', type=int, default=1,
                        help='Sub-muestreo de frames')
    parser.add_argument('--max_frames', type=int, default=None,
                        help='Limitar número de frames (default: todos)')
    parser.add_argument('--curb_dbscan_eps', type=float, default=0.5,
                        help='Epsilon para clusterizar los puntos curb GT (m)')
    parser.add_argument('--curb_dbscan_min_samples', type=int, default=3)
    parser.add_argument('--kitti_params', action='store_true',
                        help='Forzar curb_max_range=30 y normal_angle_max=65 '
                             '(idénticos a KITTI). Mide la portabilidad cross-sensor.')
    args = parser.parse_args()

    if args.data_dir is None:
        print('ERROR: GOOSE_DATA_ROOT no configurado. Usa --data_dir.')
        return

    data_dir = Path(args.data_dir)
    label_files = sorted(glob.glob(str(data_dir / 'labels' / 'val' / '**' / '*.label'),
                                    recursive=True))[::args.stride]
    if args.max_frames:
        label_files = label_files[:args.max_frames]

    # Construir mode_str a partir de los valores reales (no hardcoded)
    if args.kitti_params:
        mode_str = 'KITTI-params (30m, 65°)'
    else:
        _tmp = get_goose_config(curb=True)
        mode_str = f'GOOSE-defaults ({_tmp.curb_max_range:.0f}m, {_tmp.curb_normal_angle_max:.0f}°)'

    print('=' * 80)
    print(f'PHYSICAL CURB SET — GOOSE val — MODO: {mode_str}')
    print('=' * 80)
    print(f'  Frames: {len(label_files)} (stride={args.stride})')
    print(f'  Curb label: {CURB_LABEL}')
    print(f'  Sensor: Ouster OS1-128 (vls128 .bin)')
    print()

    cfg_B = get_goose_config()
    cfg_B.enable_curb_detection = False
    cfg_B.enable_cluster_filtering = False
    cfg_B.verbose = False

    cfg_C = get_goose_config(curb=True)
    cfg_C.enable_curb_detection = True
    cfg_C.enable_cluster_filtering = False
    cfg_C.verbose = False

    if args.kitti_params:
        # Forzar parámetros KITTI sobre el pipeline GOOSE: mide si el
        # detector es portable sin re-tuning entre sensores.
        cfg_C.curb_max_range = 30.0
        cfg_C.curb_normal_angle_max = 65.0

    print(f'  Config C — curb_max_range:        {cfg_C.curb_max_range} m')
    print(f'  Config C — curb_normal_angle_max: {cfg_C.curb_normal_angle_max}°')
    print(f'  Config C — curb_height_min/max:   '
          f'{cfg_C.curb_height_min}/{cfg_C.curb_height_max} m')
    print()

    pipe_B = LidarPipelineSuite(cfg_B)
    pipe_C = LidarPipelineSuite(cfg_C)

    height_thresholds = [0.0, 0.05, 0.10, 0.15]
    detection_criteria = ['any', 'top25', 'ge50p']
    results = {h: {crit: {'total': 0, 'det_B': 0, 'det_C': 0}
                    for crit in detection_criteria}
                for h in height_thresholds}

    BEV_CELL_SIZE = 0.20
    GAP_THRESHOLDS = [0.30, 0.60, 1.00, 2.00]
    nav_results = {h: {'covs': [], 'gaps': [],
                        'n_navegables': {g: 0 for g in GAP_THRESHOLDS},
                        'n_clusters_total': 0}
                    for h in height_thresholds}

    n_frames_processed = 0
    n_frames_with_curb = 0

    for lf in label_files:
        stem = Path(lf).stem.replace('_goose', '')
        scenario = Path(lf).parent.name
        bf = data_dir / 'lidar' / 'val' / scenario / f'{stem}_vls128.bin'
        if not bf.exists():
            continue

        pts = np.fromfile(str(bf), dtype=np.float32).reshape(-1, 4)[:, :3]
        lbl = np.fromfile(str(lf), dtype=np.uint32) & 0xFFFF
        n = min(len(pts), len(lbl))
        pts, lbl = pts[:n], lbl[:n]

        n_frames_processed += 1

        curb_mask = lbl == CURB_LABEL
        road_mask = np.isin(lbl, GOOSE_ROAD_LABELS)
        sidewalk_mask = np.isin(lbl, GOOSE_SIDEWALK_LABELS)

        if curb_mask.sum() < args.curb_dbscan_min_samples or road_mask.sum() < 10:
            continue

        n_frames_with_curb += 1

        result_B = pipe_B.stage2_complete(pts)
        result_C = pipe_C.stage2_complete(pts)
        obs_mask_B = result_B['obs_mask']
        obs_mask_C = result_C['obs_mask']

        curb_pts = pts[curb_mask]
        curb_global_idx = np.where(curb_mask)[0]
        clusters = DBSCAN(
            eps=args.curb_dbscan_eps,
            min_samples=args.curb_dbscan_min_samples
        ).fit(curb_pts[:, :2]).labels_

        # KDTrees separados: road (nivel inferior) y sidewalk (nivel superior)
        tree_road = cKDTree(pts[road_mask, :2])
        tree_sidewalk = (cKDTree(pts[sidewalk_mask, :2])
                          if sidewalk_mask.sum() >= 3 else None)

        for cid in np.unique(clusters):
            if cid < 0:
                continue

            cluster_local_mask = clusters == cid
            cluster_pts = curb_pts[cluster_local_mask]
            cluster_global_idx = curb_global_idx[cluster_local_mask]

            # === Altura FÍSICA del escalón ===
            # Combinación de:
            #   z_step_top    = max(z_max_curb,  z_sidewalk_cercano)
            #   z_step_bottom = min(z_min_curb,  z_road_cercano)
            #   altura        = z_step_top - z_step_bottom
            # Robusto a anotaciones parciales (solo pie / solo top / full-curb).
            centroid = cluster_pts[:, :2].mean(axis=0)
            z_max_curb = float(cluster_pts[:, 2].max())
            z_min_curb = float(cluster_pts[:, 2].min())

            _, idx_road = tree_road.query(centroid, k=min(5, road_mask.sum()))
            z_road = float(np.median(pts[road_mask][np.atleast_1d(idx_road), 2]))

            z_sidewalk = -np.inf
            if tree_sidewalk is not None:
                dist_sw, idx_sw = tree_sidewalk.query(centroid, k=min(5, sidewalk_mask.sum()))
                idx_sw = np.atleast_1d(idx_sw)
                dist_sw = np.atleast_1d(dist_sw)
                near_mask = dist_sw <= 2.0
                if near_mask.any():
                    z_sidewalk = float(np.median(
                        pts[sidewalk_mask][idx_sw[near_mask], 2]))

            z_step_top = max(z_max_curb, z_sidewalk)
            z_step_bottom = min(z_min_curb, z_road)
            height = z_step_top - z_step_bottom

            n_cluster = len(cluster_pts)
            z_threshold_top = float(np.percentile(cluster_pts[:, 2], 75))
            top_local_mask = cluster_pts[:, 2] >= z_threshold_top
            top_global_idx = cluster_global_idx[top_local_mask]

            det_B_total = int(obs_mask_B[cluster_global_idx].sum())
            det_C_total = int(obs_mask_C[cluster_global_idx].sum())
            det_B_top = int(obs_mask_B[top_global_idx].sum())
            det_C_top = int(obs_mask_C[top_global_idx].sum())

            criteria_B = {
                'any':   det_B_total >= 1,
                'top25': det_B_top >= 1,
                'ge50p': (det_B_total / n_cluster) >= 0.5 if n_cluster > 0 else False,
            }
            criteria_C = {
                'any':   det_C_total >= 1,
                'top25': det_C_top >= 1,
                'ge50p': (det_C_total / n_cluster) >= 0.5 if n_cluster > 0 else False,
            }

            for h_min in height_thresholds:
                if height >= h_min:
                    for crit in detection_criteria:
                        results[h_min][crit]['total'] += 1
                        if criteria_B[crit]:
                            results[h_min][crit]['det_B'] += 1
                        if criteria_C[crit]:
                            results[h_min][crit]['det_C'] += 1

            # Navegabilidad BEV — sobre Config C, filtrado al top25 detectable
            if top_local_mask.sum() >= 2:
                top_pts = cluster_pts[top_local_mask]
                top_detected_mask = obs_mask_C[top_global_idx]

                cell_idx_top = np.floor(top_pts[:, :2] / BEV_CELL_SIZE).astype(np.int64)
                cells_top = {tuple(c) for c in cell_idx_top}
                if top_detected_mask.any():
                    cells_detected = {tuple(c) for c in cell_idx_top[top_detected_mask]}
                else:
                    cells_detected = set()
                coverage = len(cells_detected) / max(len(cells_top), 1)

                xy_centered = top_pts[:, :2] - top_pts[:, :2].mean(axis=0)
                cov_xy = np.cov(xy_centered.T)
                _, eigvecs = np.linalg.eigh(cov_xy)
                main_axis = eigvecs[:, -1]
                proj = xy_centered @ main_axis

                proj_min, proj_max = proj.min(), proj.max()
                n_bins = max(1, int(np.ceil((proj_max - proj_min) / BEV_CELL_SIZE)))
                bin_idx = np.minimum(
                    ((proj - proj_min) / BEV_CELL_SIZE).astype(int),
                    n_bins - 1,
                )
                bin_has_top = np.zeros(n_bins, dtype=bool)
                bin_has_det = np.zeros(n_bins, dtype=bool)
                for i, b in enumerate(bin_idx):
                    bin_has_top[b] = True
                    if top_detected_mask[i]:
                        bin_has_det[b] = True

                max_run = 0
                cur_run = 0
                for i in range(n_bins):
                    if bin_has_top[i] and not bin_has_det[i]:
                        cur_run += 1
                        max_run = max(max_run, cur_run)
                    else:
                        cur_run = 0
                max_gap = max_run * BEV_CELL_SIZE
            else:
                coverage = 0.0
                max_gap = float('inf')

            for h_min in height_thresholds:
                if height >= h_min:
                    nav_results[h_min]['covs'].append(coverage)
                    nav_results[h_min]['gaps'].append(max_gap)
                    nav_results[h_min]['n_clusters_total'] += 1
                    for g_thr in GAP_THRESHOLDS:
                        if coverage >= 0.3 and max_gap < g_thr:
                            nav_results[h_min]['n_navegables'][g_thr] += 1

        if n_frames_processed % 100 == 0:
            print(f'  Procesados {n_frames_processed} frames...')

    print()
    print(f'Frames procesados:    {n_frames_processed}')
    print(f'Frames con bordillos: {n_frames_with_curb}')

    crit_desc = {
        'any':   '≥1 pt cualquiera del cluster (laxo, operacional)',
        'top25': '≥1 pt del cuartil superior por Z (línea alta — fiel a Stage 2 inter-ring)',
        'ge50p': '≥50% pts del cluster (académicamente robusto)',
    }

    for crit in detection_criteria:
        print()
        print('=' * 100)
        print(f'CURB RECALL — criterio detección: {crit_desc[crit]}')
        print('=' * 100)
        print(f'  {"Umbral":<15} {"#Bordillos":>10} {"Det B":>10} {"Recall B":>10} '
               f'{"Det C":>10} {"Recall C":>10} {"Δ Stage 2":>11}')
        print('  ' + '-' * 80)
        for h in height_thresholds:
            r = results[h][crit]
            total = r['total']
            det_B = r['det_B']
            det_C = r['det_C']
            rec_B = det_B / total * 100 if total > 0 else 0
            rec_C = det_C / total * 100 if total > 0 else 0
            delta = rec_C - rec_B
            label = f'h >= {int(h*100)}cm'
            print(f'  {label:<15} {total:>10} {det_B:>10} {rec_B:>9.1f}% '
                   f'{det_C:>10} {rec_C:>9.1f}% {delta:>+9.2f}pp')

    print()
    print('=' * 110)
    print(f'MÉTRICAS DE NAVEGACIÓN (Config C — pipeline completo, celda BEV={BEV_CELL_SIZE*100:.0f}cm)')
    print('=' * 110)
    print(f'  Coverage = % celdas BEV del cluster con ≥1 punto en obs_mask del pipeline')
    print(f'  Max gap = mayor distancia entre puntos detectados a lo largo del eje principal')
    print(f'  Navegable = (coverage ≥ 30%) AND (max_gap < umbral) — distintos thresholds')
    print()
    print(f'  {"Umbral":<10} {"#Clust":>8} {"Cov med":>8} {"Gap med":>9} | '
           f'{"%nav<30cm":>10} {"%nav<60cm":>10} {"%nav<100cm":>11} {"%nav<200cm":>11}')
    print('  ' + '-' * 100)
    for h in height_thresholds:
        nr = nav_results[h]
        n_total = nr['n_clusters_total']
        if n_total == 0:
            continue
        covs = np.array(nr['covs'])
        cov_median = float(np.median(covs)) * 100
        finite_gaps = [g for g in nr['gaps'] if g != float('inf')]
        gap_median = float(np.median(finite_gaps)) if finite_gaps else float('nan')
        label = f'h>={int(h*100)}cm'
        line = f'  {label:<10} {n_total:>8} {cov_median:>7.1f}% {gap_median:>8.2f}m |'
        for g_thr in GAP_THRESHOLDS:
            pct = 100 * nr['n_navegables'][g_thr] / n_total
            line += f' {pct:>9.1f}%'
        print(line)

    print()
    print('=' * 100)
    print('INTERPRETACIÓN')
    print('=' * 100)
    print(f'  Modo: {mode_str}')
    print('  Umbrales de altura física del bordillo:')
    print('    h ≥ 0cm:  TODOS los puntos curb anotados (incluye anotaciones planas)')
    print('    h ≥ 5cm:  bordillos con altura mínima detectable angularmente')
    print('    h ≥ 10cm: bordillos urbanos típicos en España (10-15 cm)')
    print('    h ≥ 15cm: bordillos al LÍMITE SUPERIOR del estándar urbano español')
    print()
    print('  Configuraciones:')
    print('    B = PW++ + Wall Rejection (sin Stage 2 curb detector)')
    print('    C = PW++ + Wall Rejection + Stage 2 curb detector')
    print('    Δ Stage 2 = aporte específico del detector de bordillos sobre WR')


if __name__ == '__main__':
    main()
