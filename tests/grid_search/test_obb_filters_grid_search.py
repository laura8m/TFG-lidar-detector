#!/usr/bin/env python3
"""
Grid search de los filtros aplicados a las cajas orientadas (OBB).

Propósito:
  Buscar la combinación de filtros de OBB (mínimo de puntos, dimensión máxima,
  volumen mínimo y máximo) que mejor compromiso ofrezca entre recall y precisión
  de las cajas extraídas.

Estrategia:
  Ejecuta el pipeline completo SIN filtros una sola vez por frame y guarda todas
  las OBB en memoria. Después evalúa miles de combinaciones de filtros en pocos
  segundos aplicándolas sobre la salida precalculada.

Para cada combinación reporta:
  - Recall por criterio de centro dentro de la OBB sobre las instancias panópticas.
  - Precisión de navegación (OBB con contenido de instancia, obstáculo estático o
    vegetación frente al total de OBB).
  - Número de OBB producidas.

Uso:
    python3 tests/grid_search/test_obb_filters_grid_search.py --seq 08 --n_frames 200
"""

import argparse
import sys
from itertools import product
from pathlib import Path
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from lidar_pipeline_suite import LidarPipelineSuite, PipelineConfig
from pipeline_params import get_kitti_config
from data_paths import get_scan_file, get_label_file

# Clases panopticas con instance ID (de SemanticKITTI)
INSTANCE_CLASSES = {
    10, 11, 13, 15, 18, 20, 30, 31, 32,
    252, 253, 254, 255, 257, 258, 259,
}
# Para clasificar OBBs por contenido semántico
STATIC_OBSTACLE = {50, 51, 71, 80, 81}
VEGETATION = {70}
GROUND = {40, 44, 48, 49, 60, 72}


def precompute_all_obbs_multi_seq(pipeline, scan_list):
    """
    Versión multi-secuencia: scan_list = [(seq, scan_id), ...].
    Mismo output que precompute_all_obbs pero iterando sobre varias secuencias.
    """
    frames_data = []
    last_seq = None
    n_done = 0
    for seq, sid in scan_list:
        if seq != last_seq:
            print(f'  Procesando seq {seq}...')
            last_seq = seq
        bf = get_scan_file(seq, sid)
        lf = get_label_file(seq, sid, use_curb=True)
        if not bf.exists() or not lf.exists():
            continue
        pts = np.fromfile(str(bf), dtype=np.float32).reshape(-1, 4)[:, :3]
        raw = np.fromfile(str(lf), dtype=np.uint32)
        sem = raw & 0xFFFF
        inst = (raw >> 16) & 0xFFFF
        frame = _precompute_one_frame(pipeline, pts, sem, inst)
        if frame is not None:
            frames_data.append(frame)
        n_done += 1
        if n_done % 100 == 0:
            print(f'    {n_done}/{len(scan_list)} frames...')
    return frames_data


def _precompute_one_frame(pipeline, pts, sem, inst):
    """Procesa un frame y devuelve dict {obbs, gt_instances} o None."""
    cfg = pipeline.config
    cfg_orig = (cfg.obb_min_points, cfg.obb_filter_max_dim,
                cfg.obb_filter_min_volume, cfg.obb_filter_max_volume)
    # Desactivar filtros para capturar TODOS los OBBs sin descartar nada
    cfg.obb_min_points = 3
    cfg.obb_filter_max_dim = 1e6
    cfg.obb_filter_min_volume = 0.0
    cfg.obb_filter_max_volume = 1e9

    r3 = pipeline.stage3_complete(pts)
    obbs_raw = pipeline.stage4_extract_obbs(pts, r3)

    # Restaurar filtros originales del config
    (cfg.obb_min_points, cfg.obb_filter_max_dim,
     cfg.obb_filter_min_volume, cfg.obb_filter_max_volume) = cfg_orig

    # Clasificar cada OBB por voto mayoritario semántico
    cluster_labels = r3.get('cluster_labels')
    for obb in obbs_raw:
        cid = obb['cluster_id']
        mask = cluster_labels == cid
        sem_inside = sem[mask]
        if len(sem_inside) == 0:
            obb['semantic_majority'] = 0
            continue
        unique_sem, counts = np.unique(sem_inside, return_counts=True)
        obb['semantic_majority'] = int(unique_sem[np.argmax(counts)])
        dx, dy, dz = obb['size']
        obb['max_dim'] = float(max(dx, dy, dz))
        obb['volume'] = float(dx * dy * dz)

    # GT instances panopticas
    gt_instances = []
    for cls in INSTANCE_CLASSES:
        cls_mask = (sem == cls)
        if not cls_mask.any():
            continue
        for iid in np.unique(inst[cls_mask]):
            if iid == 0:
                continue
            m = cls_mask & (inst == iid)
            if int(m.sum()) < 5:
                continue
            pts_inst = pts[m]
            gt_instances.append({
                'class': int(cls),
                'center': pts_inst.mean(axis=0),
                'n_points': int(m.sum()),
            })

    return {
        'obbs': obbs_raw,
        'gt_instances': gt_instances,
    }


def evaluate_filter_config(frames_data, min_points, max_dim, min_volume, max_volume,
                           center_margin=0.5):
    """Evalúa una combinación de filtros sobre los datos pre-calculados."""
    e3_tp = 0
    e3_total = 0
    n_obbs_total = 0
    n_tp_instance = 0
    n_tp_static = 0
    n_vegetation = 0
    n_ground = 0
    n_empty = 0

    for frame in frames_data:
        # Filtrar OBBs
        kept_obbs = []
        for obb in frame['obbs']:
            if obb['n_points'] < min_points:
                continue
            if obb['max_dim'] > max_dim:
                continue
            if obb['volume'] < min_volume:
                continue
            if obb['volume'] > max_volume:
                continue
            kept_obbs.append(obb)

        n_obbs_total += len(kept_obbs)

        # Clasificar por contenido
        for obb in kept_obbs:
            sem = obb.get('semantic_majority', 0)
            if sem in INSTANCE_CLASSES:
                n_tp_instance += 1
            elif sem in STATIC_OBSTACLE:
                n_tp_static += 1
            elif sem in VEGETATION:
                n_vegetation += 1
            elif sem in GROUND:
                n_ground += 1
            else:
                n_empty += 1

        # E3 Center-in-OBB: para cada GT, ¿centroide en algún OBB pred?
        for gt in frame['gt_instances']:
            e3_total += 1
            gx, gy, gz = gt['center']
            for obb in kept_obbs:
                cx, cy, cz = obb['center']
                dx, dy, dz = obb['size']
                # Caja axis-aligned con margen — aproximación rápida
                # (para precisión real habría que rotar al frame del OBB)
                half_dx = dx * 0.5 + center_margin
                half_dy = dy * 0.5 + center_margin
                half_dz = dz * 0.5 + center_margin
                if (abs(gx - cx) <= half_dx and
                    abs(gy - cy) <= half_dy and
                    abs(gz - cz) <= half_dz):
                    e3_tp += 1
                    break

    e3_recall = e3_tp / e3_total * 100 if e3_total > 0 else 0.0
    precision_navigation = (n_tp_instance + n_tp_static + n_vegetation) / max(n_obbs_total, 1) * 100
    precision_instancia = n_tp_instance / max(n_obbs_total, 1) * 100
    fp_real = (n_ground + n_empty) / max(n_obbs_total, 1) * 100

    return {
        'min_points': min_points,
        'max_dim': max_dim,
        'min_volume': min_volume,
        'max_volume': max_volume,
        'e3_recall': e3_recall,
        'precision_navigation': precision_navigation,
        'precision_instancia': precision_instancia,
        'fp_real': fp_real,
        'n_obbs_total': n_obbs_total,
        'n_tp_instance': n_tp_instance,
        'n_tp_static': n_tp_static,
        'n_vegetation': n_vegetation,
        'n_ground': n_ground,
        'n_empty': n_empty,
    }


SEMANTICKITTI_TRAIN = ['00', '01', '02', '03', '04', '05', '06', '07', '09', '10']
SEMANTICKITTI_VAL = ['08']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', type=str, default='train',
                    choices=['train', 'val', 'all'],
                    help='Conjunto sobre el que hacer el grid search. '
                         "'train' = secuencias 00-07,09-10 (METODOLÓGICAMENTE CORRECTO). "
                         "'val' = solo seq 08 (NO usar para tuning final, es overfitting).")
    ap.add_argument('--stride', type=int, default=10,
                    help='Subsampling de frames en train (default 10 → ~1900 frames). '
                         'Usa stride=1 para grid completo (~19000 frames, lento).')
    ap.add_argument('--max_frames_per_seq', type=int, default=None,
                    help='Limitar frames por secuencia (debug rápido).')
    args = ap.parse_args()

    # Selección de secuencias según split
    if args.split == 'train':
        seqs = SEMANTICKITTI_TRAIN
    elif args.split == 'val':
        seqs = SEMANTICKITTI_VAL
    else:
        seqs = SEMANTICKITTI_TRAIN + SEMANTICKITTI_VAL

    print('=' * 90)
    print(f'GRID SEARCH OBB FILTERS — SemanticKITTI {args.split.upper()}')
    print('=' * 90)
    print(f'  Secuencias: {seqs}')
    print(f'  Stride: {args.stride}')
    if args.split == 'val':
        print('  ⚠️ MODO VAL — solo para análisis exploratorio. NO usar para seleccionar config final.')

    cfg = get_kitti_config(curb=True)
    cfg.verbose = False
    pipe = LidarPipelineSuite(cfg)

    # === Paso 1 — Recolectar scan_ids de todas las secuencias ===
    from data_paths import get_velodyne_dir
    scan_list = []
    for seq in seqs:
        vel_dir = get_velodyne_dir(seq)
        if not vel_dir.exists():
            print(f'  ⚠️ Velodyne dir no existe para seq {seq}: {vel_dir}')
            continue
        ids = sorted(int(f.stem) for f in vel_dir.glob('*.bin'))[::args.stride]
        if args.max_frames_per_seq:
            ids = ids[:args.max_frames_per_seq]
        scan_list.extend((seq, sid) for sid in ids)
    print(f'  Scans totales: {len(scan_list)}')

    # === Paso 2 — Pre-computar OBBs sin filtros ===
    print('\nPre-computando OBBs sin filtros...')
    t0 = time.time()
    frames_data = precompute_all_obbs_multi_seq(pipe, scan_list)
    elapsed = time.time() - t0
    total_obbs = sum(len(f['obbs']) for f in frames_data)
    total_gt = sum(len(f['gt_instances']) for f in frames_data)
    print(f'  Frames procesados: {len(frames_data)}, {elapsed:.0f}s')
    print(f'  OBBs raw totales: {total_obbs}')
    print(f'  GT instances totales: {total_gt}')

    # === Paso 3 — Grid de combinaciones ===
    grid_min_points = [4, 6, 8, 10, 15]
    grid_max_dim = [8.0, 10.0, 15.0, 20.0, 30.0]
    grid_min_volume = [0.005, 0.02, 0.05, 0.10]
    grid_max_volume = [60.0, 80.0, 120.0, 200.0, 500.0]

    n_combos = (len(grid_min_points) * len(grid_max_dim) *
                len(grid_min_volume) * len(grid_max_volume))
    print(f'\nGrid: {n_combos} combinaciones')

    # === Paso 4 — Evaluar grid ===
    print('\nEvaluando combinaciones...')
    t0 = time.time()
    results = []
    for mp, md, mnv, mxv in product(grid_min_points, grid_max_dim,
                                      grid_min_volume, grid_max_volume):
        r = evaluate_filter_config(frames_data, mp, md, mnv, mxv)
        results.append(r)
    elapsed = time.time() - t0
    print(f'  {n_combos} combos en {elapsed:.1f}s ({elapsed/n_combos*1000:.1f}ms/combo)')

    # === Paso 5 — Reportar top configs ===
    # Métrica compuesta — Pareto entre E3 Recall y Precision navegación
    print('\n' + '=' * 90)
    print('  TOP 10 por E3 Center-in-OBB Recall')
    print('=' * 90)
    print(f'  {"min_pts":>7} {"max_dim":>8} {"min_vol":>8} {"max_vol":>8} | '
           f'{"E3 R":>6} {"PrecNav":>8} {"PrecInst":>9} {"FPreal":>7} {"N_OBBs":>8}')
    print('  ' + '-' * 95)
    top_by_e3 = sorted(results, key=lambda r: -r['e3_recall'])[:10]
    for r in top_by_e3:
        print(f"  {r['min_points']:>7} {r['max_dim']:>7.1f}m {r['min_volume']:>7.3f} "
               f"{r['max_volume']:>7.1f} | "
               f"{r['e3_recall']:>5.1f}% {r['precision_navigation']:>7.1f}% "
               f"{r['precision_instancia']:>8.1f}% {r['fp_real']:>6.1f}% "
               f"{r['n_obbs_total']:>8}")

    print('\n' + '=' * 90)
    print('  TOP 10 por Precision Navegación')
    print('=' * 90)
    print(f'  {"min_pts":>7} {"max_dim":>8} {"min_vol":>8} {"max_vol":>8} | '
           f'{"E3 R":>6} {"PrecNav":>8} {"PrecInst":>9} {"FPreal":>7} {"N_OBBs":>8}')
    print('  ' + '-' * 95)
    top_by_prec = sorted(results, key=lambda r: -r['precision_navigation'])[:10]
    for r in top_by_prec:
        print(f"  {r['min_points']:>7} {r['max_dim']:>7.1f}m {r['min_volume']:>7.3f} "
               f"{r['max_volume']:>7.1f} | "
               f"{r['e3_recall']:>5.1f}% {r['precision_navigation']:>7.1f}% "
               f"{r['precision_instancia']:>8.1f}% {r['fp_real']:>6.1f}% "
               f"{r['n_obbs_total']:>8}")

    print('\n' + '=' * 90)
    print('  TOP 10 por F1 compuesto = 2*E3*PrecNav / (E3+PrecNav)')
    print('=' * 90)
    def f1_compound(r):
        e3 = r['e3_recall']
        pn = r['precision_navigation']
        return 2 * e3 * pn / max(e3 + pn, 1e-9)
    for r in results:
        r['f1_compound'] = f1_compound(r)
    print(f'  {"min_pts":>7} {"max_dim":>8} {"min_vol":>8} {"max_vol":>8} | '
           f'{"E3 R":>6} {"PrecNav":>8} {"F1":>7} {"N_OBBs":>8}')
    print('  ' + '-' * 90)
    top_by_f1 = sorted(results, key=lambda r: -r['f1_compound'])[:10]
    for r in top_by_f1:
        print(f"  {r['min_points']:>7} {r['max_dim']:>7.1f}m {r['min_volume']:>7.3f} "
               f"{r['max_volume']:>7.1f} | "
               f"{r['e3_recall']:>5.1f}% {r['precision_navigation']:>7.1f}% "
               f"{r['f1_compound']:>6.1f}% {r['n_obbs_total']:>8}")

    print('\n' + '=' * 90)
    print('  CONFIG ACTUAL (referencia) vs MEJOR')
    print('=' * 90)
    # Buscar config actual: min_points=10, max_dim=10, min_vol=0.05, max_vol=80
    actual = next((r for r in results
                    if r['min_points'] == 10 and r['max_dim'] == 10.0
                    and r['min_volume'] == 0.05 and r['max_volume'] == 80.0), None)
    if actual:
        print(f"  ACTUAL: min_pts=10, max_dim=10, min_vol=0.05, max_vol=80")
        print(f"    → E3={actual['e3_recall']:.1f}%  "
               f"PrecNav={actual['precision_navigation']:.1f}%  "
               f"N_OBBs={actual['n_obbs_total']}")
    best = top_by_f1[0]
    print(f"\n  MEJOR F1 compuesto: min_pts={best['min_points']}, "
           f"max_dim={best['max_dim']}, min_vol={best['min_volume']}, "
           f"max_vol={best['max_volume']}")
    print(f"    → E3={best['e3_recall']:.1f}%  "
           f"PrecNav={best['precision_navigation']:.1f}%  "
           f"N_OBBs={best['n_obbs_total']}")


if __name__ == '__main__':
    main()
