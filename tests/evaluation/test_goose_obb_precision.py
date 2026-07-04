#!/usr/bin/env python3
"""
Precisión por OBB predicho — GOOSE val.

Clasifica cada OBB predicho por el pipeline mediante voto mayoritario de las
etiquetas semánticas del ground truth de los puntos que contiene, y agrega los
recuentos para estimar la precisión del detector según distintos criterios
(solo instancias, instancias + estáticos sólidos, y añadiendo vegetación).

Categorías:
  - TP instancia:  clases con has_instance=1 en GOOSE
  - TP estática:   obstáculos sólidos sin instancia (building, wall, fence...)
  - Vegetación:    árboles, arbustos, hierba
  - Ground/road:   road, sidewalk, gravel, soil...
  - Vacío:         menos de 5 puntos totales (ruido de DBSCAN)

Uso:
    python3 tests/evaluation/test_goose_obb_precision.py
    python3 tests/evaluation/test_goose_obb_precision.py --stride 5
"""

import argparse, sys, time, glob
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from lidar_pipeline_suite import LidarPipelineSuite
from pipeline_params import get_goose_config
from data_paths import (GOOSE_DATA_ROOT, GOOSE_OBSTACLE_LABELS,
                        GOOSE_GROUND_LABELS, GOOSE_IGNORE_LABELS,
                        GOOSE_INSTANCE_CLASSES)

# Clasificación basada en goose_label_mapping.csv oficial.
# Las 26 clases con has_instance=1 se importan del set canonico unificado
# en data_paths.py (fuente unica de verdad para todos los tests).
INSTANCE_CLASSES = set(GOOSE_INSTANCE_CLASSES.keys())

# Obstáculos estáticos sólidos (has_instance=0 pero son obstáculos reales)
STATIC_OBSTACLE = {
    4,   # obstacle (genérico)
    38,  # building
    39,  # wall
    41,  # fence
    42,  # guard_rail
    43,  # bridge
    44,  # tunnel
    48,  # barrier_tape
    55,  # wire
    61,  # pipe
    29,  # debris
}

# Vegetación (obstáculo ambiguo: árbol sólido vs hierba traversable)
VEGETATION = {
    16,  # forest
    17,  # bush
    27,  # tree_crown
    50,  # low_grass
    51,  # high_grass
    52,  # scenery_vegetation
    59,  # hedge
    62,  # tree_root
    5,   # leaves
    18,  # moss
    30,  # crops
}

# Ground (no debería tener OBB → FP real)
GROUND_CLASSES = {
    3,   # cobble
    7,   # bikeway
    9,   # pedestrian_crossing
    11,  # road_marking
    21,  # sidewalk
    22,  # curb
    23,  # asphalt
    24,  # gravel
    26,  # rail_track
    31,  # soil
}

# Ignore
IGNORE_CLASSES = {0, 2, 8, 53, 54, 56}  # undefined, snow, ego, sky, water, outlier


def classify_obb(sem_inside):
    """Clasifica un OBB por voto mayoritario de etiquetas semánticas."""
    if len(sem_inside) < 5:
        return 'vacio'
    valid = sem_inside[~np.isin(sem_inside, list(IGNORE_CLASSES))]
    if len(valid) == 0:
        return 'vacio'

    n_instance = np.isin(valid, list(INSTANCE_CLASSES)).sum()
    n_static = np.isin(valid, list(STATIC_OBSTACLE)).sum()
    n_veg = np.isin(valid, list(VEGETATION)).sum()
    n_ground = np.isin(valid, list(GROUND_CLASSES)).sum()
    n_other = len(valid) - n_instance - n_static - n_veg - n_ground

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
    ap.add_argument('--data_dir', type=str,
                    default=str(GOOSE_DATA_ROOT) if GOOSE_DATA_ROOT else
                    'path/to/goose_3d_val')
    ap.add_argument('--stride', type=int, default=1)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    label_files = sorted(glob.glob(
        str(data_dir / 'labels' / 'val' / '*' / '*.label')))[::args.stride]

    cfg = get_goose_config(curb=True)
    cfg.verbose = False
    pipe = LidarPipelineSuite(cfg)

    print(f'OBB PRECISION — GOOSE val | {len(label_files)} frames')
    print('=' * 70)

    cats = {'tp_instancia': 0, 'tp_estatica': 0, 'vegetacion': 0,
            'ground': 0, 'otro': 0, 'vacio': 0}
    n_total = 0
    t0 = time.time()

    for i, lf in enumerate(label_files):
        lf = Path(lf)
        stem = lf.stem.replace('_goose', '')
        scenario = lf.parent.name
        bf = data_dir / 'lidar' / 'val' / scenario / f'{stem}_vls128.bin'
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

        if (i + 1) % 100 == 0:
            elapsed = time.time() - t0
            fps = (i + 1) / elapsed
            eta = (len(label_files) - i - 1) / fps / 60
            print(f'  {i+1}/{len(label_files)}... ({fps:.1f} f/s, ETA {eta:.0f} min)')

    elapsed = time.time() - t0

    tp_total = cats['tp_instancia'] + cats['tp_estatica']
    tp_nav = tp_total + cats['vegetacion']
    fp_real = cats['ground'] + cats['vacio']

    print(f'\nTiempo: {elapsed:.0f}s | OBBs totales: {n_total}\n')
    print(f'  Clasificación por voto mayoritario semántico:')
    print(f'  ───────────────────────────────────────────────────────')
    print(f'  TP instancia (person/car/bicycle...):  {cats["tp_instancia"]:>8}  ({cats["tp_instancia"]/n_total*100:>5.1f}%)')
    print(f'  TP estática (building/wall/fence...):  {cats["tp_estatica"]:>8}  ({cats["tp_estatica"]/n_total*100:>5.1f}%)')
    print(f'  Vegetación (tree/bush/grass):          {cats["vegetacion"]:>8}  ({cats["vegetacion"]/n_total*100:>5.1f}%)')
    print(f'  Ground/road (FP real):                 {cats["ground"]:>8}  ({cats["ground"]/n_total*100:>5.1f}%)')
    print(f'  Otro (clases minoritarias):             {cats["otro"]:>8}  ({cats["otro"]/n_total*100:>5.1f}%)')
    print(f'  Vacío (<5 puntos, ruido):              {cats["vacio"]:>8}  ({cats["vacio"]/n_total*100:>5.1f}%)')
    print(f'  ───────────────────────────────────────────────────────')
    print(f'  TOTAL                                  {n_total:>8}')
    print()
    print(f'  Precision estricta (solo instancias):          {cats["tp_instancia"]/n_total*100:.1f}%')
    print(f'  Precision funcional (+ estáticas sólidas):     {tp_total/n_total*100:.1f}%')
    print(f'  Precision navegación (+ vegetación):           {tp_nav/n_total*100:.1f}%')
    print(f'  FP real (ground + vacío):                      {fp_real/n_total*100:.1f}%')


if __name__ == '__main__':
    main()
