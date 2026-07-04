#!/usr/bin/env python3
"""
Recall @ IoU 3D real — KITTI-360 (seq 2013_05_28_drive_0000_sync por defecto).

KITTI-360 provee bounding boxes 3D reales por instancia, con su transformación
R|T en world frame. Este test las carga del XML, las transforma al frame del
velodyne usando la pose de cam0 y calcula la IoU 3D exacta (con shapely) contra
los OBBs predichos por el pipeline.

Reporta el recall por clase y agregado para los grupos dinámico (vehículos y
peatones) e infraestructura, bajo cuatro criterios de matching:
  - greedy 1-a-1 @ IoU 0.25 y @ IoU 0.5 (estándar)
  - multi-match @ IoU 0.25 (un pred puede cubrir varios GT)
  - center-in-OBB (centro del GT contenido en algún pred, sin IoU)

Es la métrica de detección 3D más rigurosa disponible sobre este detector
geométrico, comparable con la literatura de detección 3D en KITTI-360.

Uso:
    # Asegurarse de que kitti360Scripts está en PYTHONPATH
    export PYTHONPATH=$PYTHONPATH:/ruta/a/kitti360Scripts
    export KITTI360_DATASET=/ruta/a/KITTI-360

    python3 tests/evaluation/test_kitti360_recall_iou3d.py --stride 10
"""

import argparse, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from lidar_pipeline_suite import LidarPipelineSuite
from pipeline_params import get_kitti_config
from obb_metrics import match_obbs, iou_3d_obb_exact

# kitti360_loader está en el mismo directorio que este test
sys.path.insert(0, str(Path(__file__).parent))
from kitti360_loader import KITTI360Sequence, INSTANCE_LABELS


# Clasificación de clases para reportar dinámicos vs infraestructura por separado
DYNAMIC_CLASSES = {
    'car', 'truck', 'bus', 'caravan', 'trailer', 'train',
    'motorcycle', 'bicycle', 'person', 'rider',
}


def match_multi(pred_obbs, gt_list, iou_thr):
    """
    Matching multi-assign: un mismo pred puede cubrir múltiples GT.
    Para cada GT, TP si existe algún pred con IoU >= thr. No hay assignment
    mutuamente exclusivo. Útil para clases donde el pipeline hace
    under-segmentation natural (edificios, paredes fragmentadas en XML).
    """
    tp = 0
    for g in gt_list:
        for p in pred_obbs:
            if iou_3d_obb_exact(p, g) >= iou_thr:
                tp += 1
                break
    return tp


def match_center_in_obb(pred_obbs, gt_list, margin=0.5):
    """
    Matching por contención: TP si el centro del GT está dentro de algún
    pred OBB (con margen). Métrica E3 clásica, robusta a over/under
    segmentation. No usa IoU.
    """
    tp = 0
    for g in gt_list:
        c = g['center']
        for p in pred_obbs:
            diff = c - p['center']
            cy, sy = np.cos(-p['yaw']), np.sin(-p['yaw'])
            px = diff[0] * cy - diff[1] * sy
            py = diff[0] * sy + diff[1] * cy
            pz = diff[2]
            dx, dy, dz = p['size']
            if (abs(px) <= dx / 2 + margin
                    and abs(py) <= dy / 2 + margin
                    and abs(pz) <= dz / 2 + margin):
                tp += 1
                break
    return tp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sequence', type=str,
                    default='2013_05_28_drive_0000_sync')
    ap.add_argument('--stride', type=int, default=10,
                    help='Procesar 1 de cada N frames')
    ap.add_argument('--max_frames', type=int, default=None)
    ap.add_argument('--max_range', type=float, default=50.0,
                    help='Descartar GT a más de max_range metros del velo')
    args = ap.parse_args()

    seq = KITTI360Sequence(args.sequence)
    frames = seq.available_frames()[::args.stride]
    if args.max_frames:
        frames = frames[:args.max_frames]

    cfg = get_kitti_config(curb=True)
    cfg.verbose = False
    pipe = LidarPipelineSuite(cfg)

    print('=' * 80)
    print(f'mAP @ IoU 3D — KITTI-360  {args.sequence}')
    print('=' * 80)
    print(f'  Frames a procesar: {len(frames)} (stride={args.stride})')
    print(f'  max_range GT: {args.max_range} m')
    print()

    iou_thresholds = [0.25, 0.5]
    cls_list = sorted(INSTANCE_LABELS)
    # Acumuladores por modo de matching:
    #   greedy  -> assignación mutuamente exclusiva (estándar)
    #   multi   -> un pred puede cubrir N GT (perdona under-segmentation)
    #   center  -> centro GT dentro de algún pred OBB (métrica E3)
    stats = {thr: {c: {'tp': 0, 'fn': 0} for c in cls_list}
             for thr in iou_thresholds}
    stats_multi = {c: {'tp': 0, 'fn': 0} for c in cls_list}   # IoU >= 0.25
    stats_center = {c: {'tp': 0, 'fn': 0} for c in cls_list}  # sin IoU

    # Sanity check: primer frame con GT — muestra distancias GT y preds
    for fid in frames:
        gt = seq.get_bboxes_velo(fid)
        if not gt:
            continue
        try:
            pts_dbg = seq.get_scan(fid)
        except FileNotFoundError:
            continue
        _, pred_dbg = pipe.stage4_complete(pts_dbg)
        gt_dists = sorted([float(np.linalg.norm(g['center'][:2])) for g in gt])
        pr_dists = sorted([float(np.linalg.norm(p['center'][:2])) for p in pred_dbg])
        print(f'  [SANITY] frame={fid}  GT={len(gt)}  pred={len(pred_dbg)}')
        print(f'  [SANITY] GT    dists (10 primeras, m): '
              f'{[round(d,1) for d in gt_dists[:10]]}')
        print(f'  [SANITY] PRED  dists (10 primeras, m): '
              f'{[round(d,1) for d in pr_dists[:10]]}')
        print(f'  [SANITY] GT    nombres: '
              f'{sorted(set(g["name"] for g in gt))}')
        # Mostrar posición de un coche GT y del pred más cercano a él
        cars = [g for g in gt if g['name'] == 'car']
        if cars and pred_dbg:
            c = cars[0]
            best = min(pred_dbg,
                       key=lambda p: float(np.linalg.norm(p['center']-c['center'])))
            d = float(np.linalg.norm(best['center']-c['center']))
            print(f'  [SANITY] coche GT center={c["center"].round(1)} '
                  f'size={c["size"].round(1)}')
            print(f'  [SANITY] pred más cercano center={best["center"].round(1)} '
                  f'size={best["size"].round(1)}  dist={d:.1f}m')
        break

    n_done = 0
    t0 = time.time()

    for fid in frames:
        try:
            pts = seq.get_scan(fid)
        except FileNotFoundError:
            continue

        gt_obbs_all = seq.get_bboxes_velo(fid)
        # Filtrar por distancia: tu pipeline clusteriza hasta max_range
        gt_obbs = [g for g in gt_obbs_all
                   if np.linalg.norm(g['center'][:2]) <= args.max_range]
        if not gt_obbs:
            n_done += 1
            continue

        _, pred_obbs = pipe.stage4_complete(pts)

        for cls in cls_list:
            gt_cls = [g for g in gt_obbs if g['name'] == cls]
            if not gt_cls:
                continue
            # Greedy estándar @ 0.25 y @ 0.5
            for thr in iou_thresholds:
                res = match_obbs(pred_obbs, gt_cls,
                                  iou_threshold=thr, exact=True)
                stats[thr][cls]['tp'] += res['tp']
                stats[thr][cls]['fn'] += res['fn']
            # Multi-match @ 0.25 (perdona under-segmentation)
            tp_m = match_multi(pred_obbs, gt_cls, 0.25)
            stats_multi[cls]['tp'] += tp_m
            stats_multi[cls]['fn'] += len(gt_cls) - tp_m
            # Center-in-OBB (sin IoU)
            tp_c = match_center_in_obb(pred_obbs, gt_cls, margin=0.5)
            stats_center[cls]['tp'] += tp_c
            stats_center[cls]['fn'] += len(gt_cls) - tp_c

        n_done += 1
        if n_done % 50 == 0:
            print(f'  {n_done}/{len(frames)}...')

    print(f'\nFrames: {n_done} | Tiempo: {time.time()-t0:.0f}s')

    def rec_pct(s):
        gt = s['tp'] + s['fn']
        return (gt, s['tp'], (s['tp'] / gt * 100) if gt else 0.0)

    def print_combined_table(title, classes):
        print()
        print('=' * 88)
        print(f'{title}')
        print('=' * 88)
        print(f'  {"Clase":<16} {"GT":>7} '
              f'{"R@0.25 greedy":>15} {"R@0.5 greedy":>15} '
              f'{"R@0.25 multi":>15} {"R center":>11}')
        print('  ' + '-' * 84)
        totals = {'gt': 0, 'tp25': 0, 'tp5': 0, 'tpM': 0, 'tpC': 0}
        for cls in classes:
            gt25, tp25, r25 = rec_pct(stats[0.25][cls])
            _,   tp5,  r5  = rec_pct(stats[0.5][cls])
            _,   tpM,  rM  = rec_pct(stats_multi[cls])
            _,   tpC,  rC  = rec_pct(stats_center[cls])
            if gt25 == 0:
                continue
            print(f'  {cls:<16} {gt25:>7} '
                  f'{r25:>13.1f}% {r5:>13.1f}% '
                  f'{rM:>13.1f}% {rC:>9.1f}%')
            totals['gt']  += gt25
            totals['tp25'] += tp25
            totals['tp5']  += tp5
            totals['tpM']  += tpM
            totals['tpC']  += tpC
        gt = totals['gt']
        if gt:
            print('  ' + '-' * 84)
            print(f'  {"SUB-TOTAL":<16} {gt:>7} '
                  f'{totals["tp25"]/gt*100:>13.1f}% '
                  f'{totals["tp5"]/gt*100:>13.1f}% '
                  f'{totals["tpM"]/gt*100:>13.1f}% '
                  f'{totals["tpC"]/gt*100:>9.1f}%')
        return totals

    dyn = sorted(c for c in cls_list if c in DYNAMIC_CLASSES)
    sta = sorted(c for c in cls_list if c not in DYNAMIC_CLASSES)
    t_dyn = print_combined_table('DINÁMICOS (vehículos + peatones)', dyn)
    t_sta = print_combined_table('ESTÁTICOS (infraestructura)', sta)

    # Total global combinado
    gt_all = t_dyn['gt'] + t_sta['gt']
    if gt_all:
        print()
        print('=' * 88)
        print('TOTAL GLOBAL')
        print('=' * 88)
        print(f'  {"":<16} {gt_all:>7} '
              f'{(t_dyn["tp25"]+t_sta["tp25"])/gt_all*100:>13.1f}% '
              f'{(t_dyn["tp5"] +t_sta["tp5"] )/gt_all*100:>13.1f}% '
              f'{(t_dyn["tpM"] +t_sta["tpM"] )/gt_all*100:>13.1f}% '
              f'{(t_dyn["tpC"] +t_sta["tpC"] )/gt_all*100:>9.1f}%')

    print()
    print('Leyenda:')
    print('  R@0.25 greedy : IoU >= 0.25 con matching exclusivo 1-a-1 (estándar)')
    print('  R@0.5  greedy : IoU >= 0.5  con matching exclusivo 1-a-1')
    print('  R@0.25 multi  : IoU >= 0.25 con multi-match (un pred puede')
    print('                  cubrir N GT — perdona under-segmentation)')
    print('  R center      : centro del GT dentro de algún pred OBB (+0.5m)')


if __name__ == '__main__':
    main()
