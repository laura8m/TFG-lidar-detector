#!/usr/bin/env python3
"""
Estima el techo teórico de un hipotético módulo de "object completion" sobre KITTI-360.

Propósito:
  Cuantificar cuántas instancias de ground truth (GT) podrían recuperarse como
  verdaderos positivos si se completase la geometría de clusters parciales hasta
  su bounding box real. Sirve para decidir si merece la pena implementar dicho
  módulo antes de invertir esfuerzo en él.

Método:
  Para cada GT se mide la distancia 3D entre su centro y el centroide del cluster
  predicho más cercano. Variando un margen de tolerancia se obtiene una curva de
  recall vs margen: un margen pequeño solo cuenta clusters casi coincidentes,
  mientras que un margen amplio aproxima el techo máximo alcanzable. El plateau
  de esa curva indica el potencial real de la técnica.

Produce:
  - Curva recall vs margen para objetos dinámicos y estáticos.
  - Distribución de distancias GT-cluster (percentiles).
  - Desglose por clase y por familia de objetos.

Configuración: valores por defecto del pipeline; una pasada por frame.

Uso:
    export KITTI360_DATASET=<ruta>/KITTI-360
    export PYTHONPATH=$PYTHONPATH:<ruta>/kitti360Scripts
    python3 -u tests/grid_search/test_completion_potential_kitti360.py --stride 10
"""
import argparse
import sys
import time
import warnings
import functools
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

print = functools.partial(print, flush=True)

from lidar_pipeline_suite import LidarPipelineSuite, HAS_CPP
from pipeline_params import get_kitti_config

sys.path.insert(0, str(Path(__file__).parent.parent / 'evaluation'))
from kitti360_loader import KITTI360Sequence


DYNAMIC_CLASSES = {
    'car', 'truck', 'bus', 'caravan', 'trailer', 'train',
    'motorcycle', 'bicycle', 'person', 'rider',
}

# Márgenes a evaluar (m). El plateau de esta curva es el techo alcanzable.
MARGINS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sequence', type=str,
                    default='2013_05_28_drive_0000_sync')
    ap.add_argument('--stride', type=int, default=10)
    ap.add_argument('--max_frames', type=int, default=None)
    ap.add_argument('--max_range', type=float, default=50.0)
    args = ap.parse_args()

    seq = KITTI360Sequence(args.sequence)
    frames = seq.available_frames()[::args.stride]
    if args.max_frames:
        frames = frames[:args.max_frames]

    print('=' * 90)
    print(f'TECHO DE COMPLETION — KITTI-360 {args.sequence}')
    print('=' * 90)
    print(f'  Frames: {len(frames)} (stride={args.stride})')
    print(f'  Config: voxel=0.45, cluster_min_pts=10 (defaults)')
    print(f'  HAS_CPP = {HAS_CPP}')
    print()

    cfg = get_kitti_config(curb=True, dbscan=True, verbose=False)
    pipe = LidarPipelineSuite(cfg)

    # Acumuladores
    tp_dyn = {m: 0 for m in MARGINS}
    tp_stat = {m: 0 for m in MARGINS}
    n_gt_dyn = 0
    n_gt_stat = 0
    dist_hist_dyn = []   # distancias cluster-más-cercano para histograma
    dist_hist_stat = []

    # Desglose por clase: dict[clase] = {tp: {m: ...}, n: int, dists: [...]}
    from collections import defaultdict
    per_class = defaultdict(lambda: {
        'tp': {m: 0 for m in MARGINS},
        'n': 0,
        'dists': [],
    })

    t0 = time.time()
    n_proc = 0
    for fid in frames:
        try:
            pts = seq.get_scan(fid)
        except FileNotFoundError:
            continue
        gt_all = seq.get_bboxes_velo(fid)
        gt = [g for g in gt_all
              if np.linalg.norm(g['center'][:2]) <= args.max_range]
        if not gt:
            continue

        # Pipeline completo (Stage 1-4)
        r = pipe.stage3_complete(pts)
        cluster_labels = r.get('cluster_labels',
                                np.full(len(pts), -1, dtype=np.int32))
        obs_mask = r.get('obs_mask', np.zeros(len(pts), dtype=bool))
        obbs = pipe.stage4_extract_obbs(
            pts, {'cluster_labels': cluster_labels, 'obs_mask': obs_mask})

        if not obbs:
            # Sin clusters → todos los GTs son "perdidos"
            n_gt_dyn += sum(1 for g in gt if g['name'] in DYNAMIC_CLASSES)
            n_gt_stat += sum(1 for g in gt if g['name'] not in DYNAMIC_CLASSES)
            n_proc += 1
            continue

        pred_centers = np.array([o['center'] for o in obbs])  # (P, 3)

        for g in gt:
            gt_c = g['center']
            # Distancia 3D del centro GT al centroide de cluster más cercano
            d = np.linalg.norm(pred_centers - gt_c, axis=1).min()
            cls = g['name']
            is_dyn = cls in DYNAMIC_CLASSES

            # Acumulador global dyn/stat
            if is_dyn:
                n_gt_dyn += 1
                dist_hist_dyn.append(d)
                for m in MARGINS:
                    if d <= m:
                        tp_dyn[m] += 1
            else:
                n_gt_stat += 1
                dist_hist_stat.append(d)
                for m in MARGINS:
                    if d <= m:
                        tp_stat[m] += 1

            # Acumulador por clase
            pc = per_class[cls]
            pc['n'] += 1
            pc['dists'].append(d)
            for m in MARGINS:
                if d <= m:
                    pc['tp'][m] += 1

        n_proc += 1
        if n_proc % 100 == 0:
            elapsed = time.time() - t0
            eta = elapsed / n_proc * (len(frames) - n_proc)
            print(f'  [{n_proc}/{len(frames)}] {elapsed:.0f}s elapsed, ETA {eta:.0f}s')

    print(f'\nProcesados {n_proc} frames en {(time.time()-t0)/60:.1f} min')
    print()

    # ===========================================================
    # Reporte
    # ===========================================================
    print('=' * 90)
    print('TECHO DE COMPLETION — Recall vs margen (centro GT ↔ centroide cluster)')
    print('=' * 90)
    print(f"  Total GTs dinámicos: {n_gt_dyn}")
    print(f"  Total GTs estáticos: {n_gt_stat}")
    print()
    print(f"  {'Margen (m)':>12} {'Recall dyn':>14} {'Recall stat':>14}")
    print(f"  {'-'*12} {'-'*14} {'-'*14}")
    for m in MARGINS:
        rd = 100.0 * tp_dyn[m] / max(n_gt_dyn, 1)
        rs = 100.0 * tp_stat[m] / max(n_gt_stat, 1)
        print(f"  {m:>12.2f} {rd:>13.2f}% {rs:>13.2f}%")

    print()
    print('=' * 90)
    print('INTERPRETACIÓN')
    print('=' * 90)

    # Buscar el plateau (mayor diferencia entre marginales)
    recalls_d = [100.0 * tp_dyn[m] / max(n_gt_dyn, 1) for m in MARGINS]
    deltas = [recalls_d[i+1] - recalls_d[i] for i in range(len(MARGINS)-1)]

    print(f"  Recall actual @ IoU 3D 0.25 (sample 30 frames): ~28%")
    print(f"  Recall actual @ BEV 0.25:                       ~34%")
    print(f"  Recall actual by center (margen 0.5m):          ~42%")
    print(f"  → Techo de completion @ margen 1.0m:            {recalls_d[MARGINS.index(1.0)]:.1f}%")
    print(f"  → Techo de completion @ margen 2.0m:            {recalls_d[MARGINS.index(2.0)]:.1f}%")
    print(f"  → Plateau absoluto @ margen 5.0m:                {recalls_d[MARGINS.index(5.0)]:.1f}%")
    print()

    # Análisis de distribución de distancias
    if dist_hist_dyn:
        arr = np.array(dist_hist_dyn)
        print(f"  Distribución de distancias (GT dinámicos):")
        print(f"    p10  = {np.percentile(arr, 10):.2f} m")
        print(f"    p25  = {np.percentile(arr, 25):.2f} m")
        print(f"    p50  = {np.percentile(arr, 50):.2f} m  (mediana)")
        print(f"    p75  = {np.percentile(arr, 75):.2f} m")
        print(f"    p90  = {np.percentile(arr, 90):.2f} m")

    print()
    print(f"  Veredicto:")
    techo_2m = recalls_d[MARGINS.index(2.0)]
    actual = 28.0
    delta = techo_2m - actual
    if delta >= 25:
        print(f"  ✅ COMPLETION VALE LA PENA: +{delta:.1f} pp recall @ margen 2m (de {actual}% a {techo_2m:.1f}%)")
    elif delta >= 15:
        print(f"  ⚠  COMPLETION MARGINAL: +{delta:.1f} pp recall. Considerar otras técnicas.")
    else:
        print(f"  ❌ COMPLETION NO VALE LA PENA: solo +{delta:.1f} pp. La mayoría de GTs no tiene cluster próximo.")

    # ===========================================================
    # Desglose por clase
    # ===========================================================
    print()
    print('=' * 90)
    print('DESGLOSE POR CLASE — recall a varios márgenes')
    print('=' * 90)
    print('  Pregunta: ¿la mejora del techo viene de vehículos (completion aplicable)')
    print('  o de peatones/postes/edificios (completion no aplicable)?')
    print()

    # Ordenar clases por número de instancias descendente
    classes_sorted = sorted(per_class.items(),
                             key=lambda kv: kv[1]['n'], reverse=True)

    # Filtrar clases con muy pocas instancias (ruidosas)
    classes_sorted = [(c, d) for c, d in classes_sorted if d['n'] >= 20]

    # Tamaños típicos para contexto (m, dim mayor)
    SIZE_HINT = {
        'car': 4.5, 'truck': 7.0, 'bus': 12.0, 'caravan': 6.0,
        'trailer': 8.0, 'train': 20.0, 'motorcycle': 2.0, 'bicycle': 1.8,
        'person': 0.5, 'rider': 0.7,
        'building': 15.0, 'wall': 5.0, 'fence': 3.0,
        'pole': 0.3, 'traffic light': 0.5, 'traffic sign': 0.5,
        'vegetation': 5.0, 'trunk': 0.5,
        'guard rail': 3.0, 'bridge': 20.0, 'tunnel': 30.0,
        'box': 1.0, 'lamp': 0.5, 'trash bin': 0.7,
        'unknown construction': 5.0, 'unknown vehicle': 4.5,
        'unknown object': 1.0,
    }

    margins_to_show = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
    print(f"  {'Clase':<22} {'#GT':>6} {'tam':>6}", end='')
    for m in margins_to_show:
        print(f" {'@'+str(m)+'m':>7}", end='')
    print(f" {'p50_d':>7} {'dyn?':>5}")
    print(f"  {'-'*22} {'-'*6} {'-'*6}", end='')
    for _ in margins_to_show:
        print(f" {'-'*7}", end='')
    print(f" {'-'*7} {'-'*5}")

    for cls, d in classes_sorted:
        n = d['n']
        tam = SIZE_HINT.get(cls, 0.0)
        is_dyn = cls in DYNAMIC_CLASSES
        p50 = float(np.median(d['dists'])) if d['dists'] else 0.0
        print(f"  {cls:<22} {n:>6} {tam:>6.1f}", end='')
        for m in margins_to_show:
            r = 100.0 * d['tp'][m] / max(n, 1)
            print(f" {r:>6.1f}%", end='')
        print(f" {p50:>6.2f}m {('SI' if is_dyn else 'no'):>5}")

    print()
    print('=' * 90)
    print('VEREDICTO REFINADO (por familia de objetos)')
    print('=' * 90)

    # Agrupar: vehículos grandes (>2m), peatones, infraestructura
    families = {
        'Vehículos grandes (car/truck/bus/...)': [
            'car', 'truck', 'bus', 'caravan', 'trailer', 'train',
            'unknown vehicle'],
        'Vehículos pequeños (moto/bici)': ['motorcycle', 'bicycle'],
        'Peatones (person/rider)': ['person', 'rider'],
        'Infraestructura grande (building/wall/...)': [
            'building', 'wall', 'bridge', 'tunnel', 'guard rail',
            'unknown construction'],
        'Mobiliario fino (pole/sign/lamp/...)': [
            'pole', 'traffic light', 'traffic sign', 'lamp', 'trash bin',
            'trunk'],
        'Vegetación': ['vegetation'],
    }

    for fname, cls_list in families.items():
        agg_n = 0
        agg_tp = {m: 0 for m in MARGINS}
        for c in cls_list:
            if c in per_class:
                agg_n += per_class[c]['n']
                for m in MARGINS:
                    agg_tp[m] += per_class[c]['tp'][m]
        if agg_n == 0:
            continue
        r1 = 100.0 * agg_tp[1.0] / agg_n
        r15 = 100.0 * agg_tp[1.5] / agg_n
        r2 = 100.0 * agg_tp[2.0] / agg_n
        print(f"  {fname:<48} n={agg_n:>5}")
        print(f"    @1.0m={r1:>5.1f}%  @1.5m={r15:>5.1f}%  @2.0m={r2:>5.1f}%")


if __name__ == "__main__":
    main()
