#!/usr/bin/env python3
"""
Evaluación de detección de bordillos sobre el subconjunto de bordillos físicos.

Motivación:
  El dataset de bordillos anota como `curb` la línea fronteriza entre calzada y
  acera, no el escalón vertical real. Buena parte de esas anotaciones son zonas
  prácticamente planas (e incluso por debajo del nivel de la calzada), que
  ningún detector basado en discontinuidades de altura puede captar. Para una
  evaluación justa se filtran las anotaciones por su altura física real y se
  mide el detector solo sobre los bordillos con altura suficiente.

Algoritmo:
  1. Para cada frame:
     a. Cargar puntos y etiquetas (label de bordillo = 3).
     b. Agrupar los puntos de bordillo en clusters por proximidad XY (DBSCAN).
     c. Para cada cluster, estimar su altura física combinando el span del
        cluster con las referencias de calzada (nivel inferior) y acera (nivel
        superior) más cercanas.
     d. Clasificar el cluster como bordillo físico si su altura supera el umbral.
  2. Ejecutar el pipeline sobre el frame, con y sin detector de bordillos.
  3. Para cada cluster, comprobar la detección según varios criterios
     (al menos un punto, cuartil superior por Z, o mayoría del cluster).
  4. Reportar curb recall por umbral de altura y métricas de navegabilidad
     (cobertura BEV y mayor hueco a lo largo del eje del bordillo).

Uso:
    python3 tests/evaluation/test_kitti_curb_physical_set.py --seq 08 --stride 5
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
from pipeline_params import get_kitti_config
from data_paths import get_labels_dir, get_velodyne_dir


# Labels de SemanticKITTI relevantes
CURB_LABEL = 3
# ROAD_LABELS = suelo a nivel inferior del escalón (EXCLUYE sidewalk, que está elevado)
ROAD_LABELS = [40, 44, 49, 60, 72]   # road, parking, other-ground, lane-marking, terrain
# SIDEWALK_LABELS = suelo a nivel superior del escalón (la acera por encima del bordillo)
SIDEWALK_LABELS = [48]               # sidewalk


def main():
    parser = argparse.ArgumentParser(description='Physical Curb Set evaluation')
    parser.add_argument('--seq', type=str, default='08')
    parser.add_argument('--stride', type=int, default=5)
    parser.add_argument('--curb_dbscan_eps', type=float, default=0.5,
                        help='Epsilon para clusterizar los puntos curb GT (m)')
    parser.add_argument('--curb_dbscan_min_samples', type=int, default=3)
    args = parser.parse_args()

    # Rutas desde data_paths.py (resuelve automáticamente según env/yaml)
    labels_dir = get_labels_dir(args.seq, use_curb=True)
    vel_dir = get_velodyne_dir(args.seq)
    if not labels_dir.exists():
        print(f'ERROR: no se encontraron labels en {labels_dir}')
        return
    if not vel_dir.exists():
        print(f'ERROR: no se encontro velodyne en {vel_dir}')
        return
    print(f'  Labels: {labels_dir}')

    label_files = sorted(glob.glob(str(labels_dir / '*.label')))[::args.stride]
    print('=' * 80)
    print(f'PHYSICAL CURB SET — KITTI val (seq {args.seq})')
    print('=' * 80)
    print(f'  Frames: {len(label_files)} (stride={args.stride})')
    print()

    # Dos pipelines comparativos: con y sin detector de bordillos (Stage 2)
    cfg_B = get_kitti_config()
    cfg_B.enable_curb_detection = False
    cfg_B.enable_cluster_filtering = False
    cfg_B.verbose = False

    cfg_C = get_kitti_config(curb=True)
    cfg_C.enable_curb_detection = True
    cfg_C.enable_cluster_filtering = False
    cfg_C.verbose = False

    pipe_B = LidarPipelineSuite(cfg_B)
    pipe_C = LidarPipelineSuite(cfg_C)

    # Acumuladores con 3 criterios de detección complementarios:
    #   any:     ≥1 punto del cluster en obs_mask (laxo, operacional)
    #   top25:   ≥1 punto del cuartil superior por Z (fiel a Stage 2: detecta línea alta)
    #   ge50p:   ≥50% de puntos del cluster (académicamente estricto)
    height_thresholds = [0.0, 0.05, 0.10, 0.15]
    detection_criteria = ['any', 'top25', 'ge50p']
    results = {h: {crit: {'total': 0, 'det_B': 0, 'det_C': 0}
                    for crit in detection_criteria}
                for h in height_thresholds}

    # Acumuladores de métricas de navegación:
    #   - BEV coverage: % de celdas BEV del cluster cubiertas por puntos detectados
    #   - max_gap: distancia máxima entre puntos detectados consecutivos a lo largo
    #     del eje principal del cluster (continuidad espacial)
    # Reportadas por altura para Config C (pipeline final)
    BEV_CELL_SIZE = 0.20  # 20 cm — grid BEV típico para navegación
    # Umbrales múltiples de gap según el inflation radius del planner:
    #   30 cm  → raw BEV sin inflation (muy estricto)
    #   60 cm  → inflation ≈ 30 cm
    #   100 cm → inflation ≈ 50 cm (típico ROS / sistemas reales)
    #   200 cm → inflation ≈ 100 cm (planner conservador)
    GAP_THRESHOLDS = [0.30, 0.60, 1.00, 2.00]
    nav_results = {h: {'covs': [], 'gaps': [],
                        'n_navegables': {g: 0 for g in GAP_THRESHOLDS},
                        'n_clusters_total': 0}
                    for h in height_thresholds}

    for lf in label_files:
        sid = int(Path(lf).stem)
        bf = vel_dir / f'{sid:06d}.bin'
        if not bf.exists():
            continue

        pts = np.fromfile(str(bf), dtype=np.float32).reshape(-1, 4)[:, :3]
        lbl = np.fromfile(str(lf), dtype=np.uint32) & 0xFFFF
        n = min(len(pts), len(lbl))
        pts, lbl = pts[:n], lbl[:n]

        curb_mask = lbl == CURB_LABEL
        road_mask = np.isin(lbl, ROAD_LABELS)
        sidewalk_mask = np.isin(lbl, SIDEWALK_LABELS)

        if curb_mask.sum() < args.curb_dbscan_min_samples or road_mask.sum() < 10:
            continue

        # Pipelines (B: WR solo, C: WR + Curb)
        result_B = pipe_B.stage2_complete(pts)
        result_C = pipe_C.stage2_complete(pts)
        obs_mask_B = result_B['obs_mask']
        obs_mask_C = result_C['obs_mask']

        # Agrupar puntos curb GT en clusters físicos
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

        # Para cada cluster, calcular altura física y comprobar detección
        for cid in np.unique(clusters):
            if cid < 0:  # ruido DBSCAN
                continue

            cluster_local_mask = clusters == cid
            cluster_pts = curb_pts[cluster_local_mask]
            cluster_global_idx = curb_global_idx[cluster_local_mask]

            # === Altura FÍSICA del escalón ===
            # curb=3 en KITTI 3D-Curb (Zhao 2024) anota TODA la estructura del
            # bordillo: pie sobre calzada + cara vertical + borde superior. Si la
            # anotación es ideal, el cluster span ya da la altura. Si la anotación
            # es parcial (solo pie o solo top), necesitamos referencias externas.
            #
            # Fórmula que combina ambas señales:
            #     z_step_top    = max(z_max_curb,  z_sidewalk_cercano)
            #     z_step_bottom = min(z_min_curb,  z_road_cercano)
            #     altura        = z_step_top - z_step_bottom
            #
            # Esto da la altura física correcta sea cual sea el estilo de
            # anotación (KITTI plano, KITTI full-curb, GOOSE volumétrico).
            centroid = cluster_pts[:, :2].mean(axis=0)
            z_max_curb = float(cluster_pts[:, 2].max())
            z_min_curb = float(cluster_pts[:, 2].min())

            # Nivel inferior externo: road sin sidewalk
            _, idx_road = tree_road.query(centroid, k=min(5, road_mask.sum()))
            z_road = float(np.median(pts[road_mask][np.atleast_1d(idx_road), 2]))

            # Nivel superior externo: sidewalk cercano (si existe a <=2 m)
            z_sidewalk = -np.inf
            if tree_sidewalk is not None:
                dist_sw, idx_sw = tree_sidewalk.query(centroid, k=min(5, sidewalk_mask.sum()))
                idx_sw = np.atleast_1d(idx_sw)
                dist_sw = np.atleast_1d(dist_sw)
                near_mask = dist_sw <= 2.0
                if near_mask.any():
                    z_sidewalk = float(np.median(
                        pts[sidewalk_mask][idx_sw[near_mask], 2]))

            # Combinamos cluster span y referencias externas
            z_step_top = max(z_max_curb, z_sidewalk)
            z_step_bottom = min(z_min_curb, z_road)
            height = z_step_top - z_step_bottom

            # Identificar el cuartil superior por Z (línea alta del bordillo)
            # — fiel a lo que detecta Stage 2 inter-ring (el salto Z)
            n_cluster = len(cluster_pts)
            z_threshold_top = float(np.percentile(cluster_pts[:, 2], 75))
            top_local_mask = cluster_pts[:, 2] >= z_threshold_top
            top_global_idx = cluster_global_idx[top_local_mask]

            # Conteos por criterio (puntos detectados en obs_mask)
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

            # === Métricas de navegación (sobre Config C: pipeline completo) ===
            # Modelan exactamente lo que ve el planner: rejilla BEV con celdas 20x20cm.
            # Filtrado a "puntos detectables" (top 25% por Z) para excluir el sesgo de
            # anotaciones GT planas o por debajo del road (físicamente indetectables).

            if top_local_mask.sum() >= 2:
                top_pts = cluster_pts[top_local_mask]
                top_detected_mask = obs_mask_C[top_global_idx]

                # 1. Coverage BEV restringido a celdas con ground truth detectable
                # Discretizar puntos top25 en celdas BEV (XY plano)
                cell_idx_top = np.floor(top_pts[:, :2] / BEV_CELL_SIZE).astype(np.int64)
                cells_top = {tuple(c) for c in cell_idx_top}
                if top_detected_mask.any():
                    cells_detected = {tuple(c) for c in cell_idx_top[top_detected_mask]}
                else:
                    cells_detected = set()
                coverage = len(cells_detected) / max(len(cells_top), 1)

                # 2. Max BEV gap: racha más larga de celdas BEV consecutivas SIN
                # detección a lo largo del eje principal del bordillo (PCA en XY).
                xy_centered = top_pts[:, :2] - top_pts[:, :2].mean(axis=0)
                cov_xy = np.cov(xy_centered.T)
                _, eigvecs = np.linalg.eigh(cov_xy)
                main_axis = eigvecs[:, -1]  # mayor varianza
                proj = xy_centered @ main_axis  # 1D

                # Discretizar el eje en bins BEV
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

                # Racha más larga de bins consecutivos con GT detectable pero sin detección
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
                # Cluster demasiado pequeño en zona detectable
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

    # === Reporte navegación ===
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
    print('  Umbrales de altura física del bordillo:')
    print('    h ≥ 0cm:  TODOS los puntos curb anotados (incluye anotaciones planas, mediana 1.6cm)')
    print('    h ≥ 5cm:  bordillos con altura mínima detectable angularmente')
    print('    h ≥ 10cm: bordillos urbanos típicos en España (10-15 cm es el rango habitual)')
    print('    h ≥ 15cm: bordillos al LÍMITE SUPERIOR del estándar urbano español')
    print()
    print('  Configuraciones:')
    print('    B = PW++ + Wall Rejection (sin Stage 2 curb detector)')
    print('    C = PW++ + Wall Rejection + Stage 2 curb detector')
    print('    Δ Stage 2 = aporte específico del detector de bordillos sobre WR')
    print()
    print('  Criterios de detección (instance-level):')
    print('    any   = laxo: cualquier punto del cluster cuenta como detección')
    print('    top25 = el más fiel a Stage 2 inter-ring (línea alta del bordillo)')
    print('    ge50p = robusto: mayoría del cluster debe estar detectada')
    print()
    print('  Métrica navegación con distintos inflation radius del planner:')
    print('    %nav<30cm:  raw BEV sin inflation (muy estricto, casos ideales)')
    print('    %nav<60cm:  inflation ≈ 30 cm')
    print('    %nav<100cm: inflation ≈ 50 cm (típico ROS / sistemas reales)')
    print('    %nav<200cm: inflation ≈ 100 cm (planner conservador para vehículo)')
    print('  El planner moderno usa inflation; gaps de 1 m son cubiertos por el radio de seguridad.')


if __name__ == '__main__':
    main()
