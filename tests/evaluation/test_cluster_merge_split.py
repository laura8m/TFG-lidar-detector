#!/usr/bin/env python3
"""
Evalua la calidad del clustering (Etapa 3) frente a las instancias panoptic de
SemanticKITTI, midiendo sus dos modos de fallo:

  - FUSION (under-segmentation): varios objetos reales caen en un mismo cluster.
    Un cluster se considera fusion si captura de forma dominante (>=50% de sus
    puntos) dos o mas instancias panoptic distintas.

  - FRAGMENTACION (over-segmentation): un objeto real se reparte en varios
    clusters. Una instancia esta fragmentada si sus puntos se reparten en >=2
    clusters significativos (cada uno con >= frac_split del objeto).

Solo se cuentan instancias panoptic contables (vehiculos, peatones, etc., segun
KITTI_INSTANCE_CLASSES). La vegetacion, los bordillos y demas 'stuff' no tienen
ID de instancia y se ignoran en el recuento, de modo que un cluster con un coche
mas vegetacion/bordillo no se considera fusion.

Reporta resultados a nivel global, por clase y por banda de distancia.

Uso:
    python3 tests/evaluation/test_cluster_merge_split.py --seq 08 --stride 1
"""

import argparse
import numpy as np
import sys
from pathlib import Path
import time

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from lidar_pipeline_suite import LidarPipelineSuite
from pipeline_params import get_kitti_config
from data_paths import (get_scan_file, get_labels_dir, get_velodyne_dir,
                         KITTI_INSTANCE_CLASSES)

INSTANCE_CLASSES = KITTI_INSTANCE_CLASSES
DIST_BANDS = [(0, 10), (10, 20), (20, 30), (30, 50), (50, 80)]


def band_of(r):
    for lo, hi in DIST_BANDS:
        if lo <= r < hi:
            return (lo, hi)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', type=str, default='08')
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--dom_threshold', type=float, default=0.50,
                    help='fraccion de puntos de la instancia para que un cluster sea su dominante')
    ap.add_argument('--frac_split', type=float, default=0.20,
                    help='fraccion minima de la instancia para que un cluster cuente como significativo')
    args = ap.parse_args()

    config = get_kitti_config(curb=True)
    config.verbose = False
    pipe = LidarPipelineSuite(config)

    vel_dir = get_velodyne_dir(args.seq)
    lab_dir = get_labels_dir(args.seq, use_curb=True)
    label_files = sorted(lab_dir.glob('*.label'))[::args.stride]

    print('=' * 80)
    print(f'CLUSTERING MERGE/SPLIT — KITTI val (seq {args.seq})')
    print('  (solo instancias panoptic contables; vegetacion/bordillos/stuff excluidos)')
    print('=' * 80)
    print(f'  Frames: {len(label_files)} | dom_threshold={args.dom_threshold} '
          f'frac_split={args.frac_split}')
    print()

    # Acumuladores globales
    G = {
        'frag_detected': 0, 'frag_count': 0, 'n_sig_sum': 0, 'best_frac_sum': 0,
        'dom_inst': 0, 'inst_in_merge': 0,
        'clusters_with_inst': 0, 'merge_clusters': 0,
    }
    per_class = {c: {'frag_detected': 0, 'frag_count': 0,
                     'dom_inst': 0, 'inst_in_merge': 0} for c in INSTANCE_CLASSES}
    per_band = {b: {'frag_detected': 0, 'frag_count': 0,
                    'dom_inst': 0, 'inst_in_merge': 0} for b in DIST_BANDS}

    n_frames = 0
    t0 = time.time()

    for lf in label_files:
        sid = int(lf.stem)
        bf = get_scan_file(args.seq, sid)
        if not bf.exists():
            continue

        pts = np.fromfile(str(bf), dtype=np.float32).reshape(-1, 4)[:, :3]
        raw = np.fromfile(str(lf), dtype=np.uint32)
        sem = raw & 0xFFFF
        inst = raw >> 16
        n = min(len(pts), len(sem))
        pts, sem, inst = pts[:n], sem[:n], inst[:n]

        result, _ = pipe.stage4_complete(pts)
        cluster_labels = result.get('cluster_labels', np.full(n, -1))
        if len(cluster_labels) != n:
            cluster_labels = cluster_labels[:n]

        # GT instancias contables
        gts = []
        for cls in INSTANCE_CLASSES:
            cls_mask = sem == cls
            if not cls_mask.any():
                continue
            for iid in np.unique(inst[cls_mask]):
                inst_mask = cls_mask & (inst == iid)
                npi = int(inst_mask.sum())
                if npi < config.cluster_min_pts:
                    continue
                r = float(np.hypot(*pts[inst_mask].mean(axis=0)[:2]))
                gts.append({'class': int(cls), 'mask': inst_mask,
                            'n_pts': npi, 'band': band_of(r)})

        # Por instancia: reparto de sus puntos sobre clusters
        # dom_map: cluster_id -> nº de instancias de las que es dominante (>=dom_threshold)
        dom_assign = {}   # idx_gt -> cluster dominante (o None)
        for gi, gt in enumerate(gts):
            lbls = cluster_labels[gt['mask']]
            lbls = lbls[lbls >= 0]
            npi = gt['n_pts']
            coverage = len(lbls) / npi if npi else 0.0
            if len(lbls) == 0:
                gt['detected'] = False
                gt['n_sig'] = 0
                gt['best_frac'] = 0.0
                gt['dom_cluster'] = None
                continue
            cids, counts = np.unique(lbls, return_counts=True)
            fracs = counts / npi
            n_sig = int((fracs >= args.frac_split).sum())
            best = int(np.argmax(counts))
            best_frac = float(fracs[best])
            gt['detected'] = coverage >= 0.5
            gt['n_sig'] = n_sig
            gt['best_frac'] = best_frac
            gt['dom_cluster'] = int(cids[best]) if best_frac >= args.dom_threshold else None

        # FRAGMENTACION (entre detectadas)
        for gt in gts:
            if not gt.get('detected'):
                continue
            G['frag_detected'] += 1
            G['n_sig_sum'] += gt['n_sig']
            G['best_frac_sum'] += gt['best_frac']
            per_class[gt['class']]['frag_detected'] += 1
            if gt['band']:
                per_band[gt['band']]['frag_detected'] += 1
            if gt['n_sig'] >= 2:
                G['frag_count'] += 1
                per_class[gt['class']]['frag_count'] += 1
                if gt['band']:
                    per_band[gt['band']]['frag_count'] += 1

        # FUSION (entre instancias con cluster dominante)
        cluster_to_insts = {}
        for gi, gt in enumerate(gts):
            dc = gt.get('dom_cluster')
            if dc is None:
                continue
            cluster_to_insts.setdefault(dc, []).append(gi)

        G['clusters_with_inst'] += len(cluster_to_insts)
        for dc, gilist in cluster_to_insts.items():
            is_merge = len(gilist) >= 2
            if is_merge:
                G['merge_clusters'] += 1
            for gi in gilist:
                gt = gts[gi]
                G['dom_inst'] += 1
                per_class[gt['class']]['dom_inst'] += 1
                if gt['band']:
                    per_band[gt['band']]['dom_inst'] += 1
                if is_merge:
                    G['inst_in_merge'] += 1
                    per_class[gt['class']]['inst_in_merge'] += 1
                    if gt['band']:
                        per_band[gt['band']]['inst_in_merge'] += 1

        n_frames += 1
        if n_frames % 200 == 0:
            print(f'  [{n_frames}/{len(label_files)}]')

    dt = time.time() - t0
    print(f'\n{n_frames} frames en {dt:.0f} s')

    # ===================== RESULTADOS =====================
    fd = max(G['frag_detected'], 1)
    cwi = max(G['clusters_with_inst'], 1)
    di = max(G['dom_inst'], 1)

    print('\n' + '=' * 80)
    print('GLOBAL')
    print('=' * 80)
    print('  --- FRAGMENTACION (un objeto -> varios clusters) ---')
    print(f'  Instancias evaluadas (detectadas, cov>=50%): {G["frag_detected"]}')
    print(f'  % instancias fragmentadas (>=2 clusters signif.): '
          f'{100*G["frag_count"]/fd:.1f}%')
    print(f'  N medio de clusters significativos por instancia: {G["n_sig_sum"]/fd:.2f}')
    print(f'  Cobertura media del cluster dominante (pureza lado-instancia): '
          f'{100*G["best_frac_sum"]/fd:.1f}%')
    print()
    print('  --- FUSION (varios objetos -> un cluster) ---')
    print(f'  Instancias con cluster dominante (>=50%): {G["dom_inst"]}')
    print(f'  Clusters que capturan >=1 instancia: {G["clusters_with_inst"]}')
    print(f'  % de esos clusters que fusionan >=2 instancias: '
          f'{100*G["merge_clusters"]/cwi:.1f}%')
    print(f'  % instancias implicadas en una fusion: '
          f'{100*G["inst_in_merge"]/di:.1f}%')

    print('\n' + '=' * 80)
    print('POR CLASE')
    print('=' * 80)
    print(f'  {"Clase":<16} {"#det":>7} {"%frag":>8} {"#dom":>7} {"%fusion":>9}')
    print('  ' + '-' * 50)
    for cls, nm in INSTANCE_CLASSES.items():
        s = per_class[cls]
        if s['frag_detected'] == 0 and s['dom_inst'] == 0:
            continue
        pf = 100*s['frag_count']/s['frag_detected'] if s['frag_detected'] else 0.0
        pm = 100*s['inst_in_merge']/s['dom_inst'] if s['dom_inst'] else 0.0
        print(f'  {nm:<16} {s["frag_detected"]:>7} {pf:>7.1f}% '
              f'{s["dom_inst"]:>7} {pm:>8.1f}%')

    print('\n' + '=' * 80)
    print('POR BANDA DE DISTANCIA')
    print('=' * 80)
    print(f'  {"Banda":<10} {"#det":>7} {"%frag":>8} {"#dom":>7} {"%fusion":>9}')
    print('  ' + '-' * 48)
    for b in DIST_BANDS:
        s = per_band[b]
        if s['frag_detected'] == 0 and s['dom_inst'] == 0:
            continue
        pf = 100*s['frag_count']/s['frag_detected'] if s['frag_detected'] else 0.0
        pm = 100*s['inst_in_merge']/s['dom_inst'] if s['dom_inst'] else 0.0
        print(f'  {b[0]:>2}-{b[1]:<3} m   {s["frag_detected"]:>7} {pf:>7.1f}% '
              f'{s["dom_inst"]:>7} {pm:>8.1f}%')


if __name__ == '__main__':
    main()
