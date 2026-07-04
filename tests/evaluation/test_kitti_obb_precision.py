#!/usr/bin/env python3
"""
Evaluación de la precisión de los OBB predichos sobre SemanticKITTI.

Para cada OBB predicho, clasifica su contenido por voto mayoritario sobre las
etiquetas semánticas del ground truth de los puntos que encierra, y reporta el
desglose y varias precisiones según el criterio. Categorías:

  - TP instancia:  mayoría de clases dinámicas con id de instancia (coche, persona...).
  - TP estática:   mayoría de obstáculo sólido sin id (edificio, valla, poste, señal...).
  - Vegetación:    mayoría vegetación (obstáculo real pero ambiguo).
  - Ground/road:   mayoría de clases de suelo (no debería tener OBB → falso positivo).
  - Vacío:         muy pocos puntos dentro del OBB (ruido del clustering).

Reporta precisión estricta (solo instancias con id), funcional (añade estáticas
sólidas) y de navegación (añade vegetación), la tasa de falsos positivos reales
y el volumen de dichos falsos positivos.

Uso:
    python3 tests/evaluation/test_kitti_obb_precision.py --seq 08 --stride 5
"""

import argparse, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from lidar_pipeline_suite import LidarPipelineSuite
from pipeline_params import get_kitti_config
from data_paths import get_scan_file, get_labels_dir

# Grupos semánticos
INSTANCE_CLASSES = {
    10, 11, 13, 15, 18, 20, 30, 31, 32,
    252, 253, 254, 255, 257, 258, 259,
}
STATIC_OBSTACLE = {50, 51, 71, 80, 81}  # building, fence, trunk, pole, traffic-sign
VEGETATION = {70}                         # vegetation
GROUND_CLASSES = {40, 44, 48, 49, 60, 72} # road, parking, sidewalk, other-ground, lane, terrain
IGNORE_CLASSES = {0, 1, 52, 99}           # unlabeled, outlier


def classify_obb(sem_inside):
    """Clasifica un OBB por voto mayoritario de etiquetas semánticas."""
    if len(sem_inside) < 5:
        return 'vacio'

    # Contar puntos por grupo (ignorando unlabeled/outlier)
    valid = sem_inside[~np.isin(sem_inside, list(IGNORE_CLASSES))]
    if len(valid) == 0:
        return 'vacio'

    n_instance = np.isin(valid, list(INSTANCE_CLASSES)).sum()
    n_static = np.isin(valid, list(STATIC_OBSTACLE)).sum()
    n_veg = np.isin(valid, list(VEGETATION)).sum()
    n_ground = np.isin(valid, list(GROUND_CLASSES)).sum()
    n_other = len(valid) - n_instance - n_static - n_veg - n_ground

    # Voto mayoritario
    counts = {
        'tp_instancia': n_instance,
        'tp_estatica': n_static,
        'vegetacion': n_veg,
        'ground': n_ground,
        'otro': n_other,
    }
    return max(counts, key=counts.get)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', type=str, default='08')
    ap.add_argument('--stride', type=int, default=5)
    args = ap.parse_args()

    cfg = get_kitti_config(curb=True); cfg.verbose = False
    pipe = LidarPipelineSuite(cfg)
    label_files = sorted(get_labels_dir(args.seq, use_curb=True).glob('*.label'))[::args.stride]

    print(f'OBB PRECISION — KITTI val seq {args.seq} | {len(label_files)} frames')
    print('=' * 70)

    # Contadores por categoría
    cats = {'tp_instancia': 0, 'tp_estatica': 0, 'vegetacion': 0,
            'ground': 0, 'otro': 0, 'vacio': 0}
    n_total = 0
    fp_sizes = []
    t0 = time.time()

    for i, lf in enumerate(label_files):
        bf = get_scan_file(args.seq, int(lf.stem))
        if not bf.exists():
            continue
        pts = np.fromfile(str(bf), dtype=np.float32).reshape(-1, 4)[:, :3]
        raw = np.fromfile(str(lf), dtype=np.uint32)
        sem = raw & 0xFFFF
        n = min(len(pts), len(sem))
        pts, sem = pts[:n], sem[:n]

        _, pred_obbs = pipe.stage4_complete(pts)
        n_total += len(pred_obbs)

        for obb in pred_obbs:
            p = pts - obb['center']
            cy, sy = np.cos(-obb['yaw']), np.sin(-obb['yaw'])
            px = p[:, 0] * cy - p[:, 1] * sy
            py = p[:, 0] * sy + p[:, 1] * cy
            pz = p[:, 2]
            dx, dy, dz = obb['size']
            inside = (np.abs(px) <= dx/2) & (np.abs(py) <= dy/2) & (np.abs(pz) <= dz/2)

            cat = classify_obb(sem[inside])
            cats[cat] += 1
            if cat in ('ground', 'vacio'):
                fp_sizes.append(dx * dy * dz)

        if (i + 1) % 50 == 0:
            print(f'  {i+1}/{len(label_files)}...')

    elapsed = time.time() - t0

    # Métricas
    tp_total = cats['tp_instancia'] + cats['tp_estatica']
    tp_nav = tp_total + cats['vegetacion']  # para navegación, vegetación = obstáculo
    fp_real = cats['ground'] + cats['vacio']

    print(f'\nTiempo: {elapsed:.0f}s | OBBs totales: {n_total}\n')
    print(f'  Clasificación por voto mayoritario semántico:')
    print(f'  ───────────────────────────────────────────────────────')
    print(f'  TP instancia (car/person/truck...):   {cats["tp_instancia"]:>8}  ({cats["tp_instancia"]/n_total*100:>5.1f}%)')
    print(f'  TP estática (building/fence/pole...): {cats["tp_estatica"]:>8}  ({cats["tp_estatica"]/n_total*100:>5.1f}%)')
    print(f'  Vegetación (árbol/arbusto):           {cats["vegetacion"]:>8}  ({cats["vegetacion"]/n_total*100:>5.1f}%)')
    print(f'  Ground/road (FP real):                {cats["ground"]:>8}  ({cats["ground"]/n_total*100:>5.1f}%)')
    print(f'  Otro (clases minoritarias):            {cats["otro"]:>8}  ({cats["otro"]/n_total*100:>5.1f}%)')
    print(f'  Vacío (<5 puntos, ruido):             {cats["vacio"]:>8}  ({cats["vacio"]/n_total*100:>5.1f}%)')
    print(f'  ───────────────────────────────────────────────────────')
    print(f'  TOTAL                                 {n_total:>8}')
    print()
    print(f'  Precision estricta (solo instancias con ID):  {cats["tp_instancia"]/n_total*100:.1f}%')
    print(f'  Precision funcional (+ estáticas sólidas):    {tp_total/n_total*100:.1f}%')
    print(f'  Precision navegación (+ vegetación):          {tp_nav/n_total*100:.1f}%')
    print(f'  FP real (ground + vacío):                     {fp_real/n_total*100:.1f}%')

    if fp_sizes:
        s = np.array(fp_sizes)
        print(f'\n  Volumen FP real [m³]: mean={s.mean():.1f}  median={np.median(s):.1f}  max={s.max():.1f}')


if __name__ == '__main__':
    main()
