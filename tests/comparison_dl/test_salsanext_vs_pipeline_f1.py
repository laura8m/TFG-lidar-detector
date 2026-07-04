#!/usr/bin/env python3
"""
Compara la segmentacion binaria obstaculo/suelo de SalsaNext (pesos KITTI
oficiales, sin fine-tuning) frente al pipeline geometrico sobre la secuencia de
validacion de SemanticKITTI, calculando Precision, Recall, F1 e IoU point-wise.

Las predicciones de SalsaNext se cargan como .label en formato SemanticKITTI
estandar (uint32 por punto, clase en los 16 bits bajos) y se aplica el mismo
mapeo OBSTACLE_LABELS / IGNORE_LABELS que usa el pipeline para convertir las
clases semanticas en una mascara binaria obstaculo/suelo. El protocolo de
evaluacion (TP/FP/FN point-wise) es identico para ambos sistemas, garantizando
una comparacion directa.

Estructura esperada de predicciones SalsaNext:
    {PRED_ROOT}/sequences/08/predictions/{scan_id:06d}.label

Uso:
    # Evaluar solo SalsaNext (pipeline ejecutado por separado)
    python3 tests/comparison_dl/test_salsanext_vs_pipeline_f1.py \\
        --pred_root /ruta/a/predictions \\
        --stride 1 --skip_pipeline

    # Evaluar ambos sistemas en una sola pasada
    python3 tests/comparison_dl/test_salsanext_vs_pipeline_f1.py \\
        --pred_root /ruta/a/predictions \\
        --stride 1
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **kwargs):
        return it

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from data_paths import (IGNORE_LABELS, OBSTACLE_LABELS, get_label_file,
                        get_scan_file, get_velodyne_dir, get_labels_dir)


KITTI_VAL_SEQ = '08'


def discover_scan_ids(seq, stride, use_curb=True):
    """Frames disponibles (con .bin + .label). use_curb=True usa GT 3D-Curb (curb=3)."""
    vel_dir = get_velodyne_dir(seq)
    lab_dir = get_labels_dir(seq, use_curb=use_curb)
    if not vel_dir.exists() or not lab_dir.exists():
        return []
    vel_ids = {int(f.stem) for f in vel_dir.glob('*.bin')}
    lab_ids = {int(f.stem) for f in lab_dir.glob('*.label')}
    return sorted(vel_ids & lab_ids)[::stride]


def salsanext_pred_path(pred_root, seq, scan_id):
    return Path(pred_root) / 'sequences' / seq / 'predictions' / f'{scan_id:06d}.label'


def load_label_uint16(path):
    """Carga un .label de SemanticKITTI: uint32, clase en los 16 bits bajos."""
    return np.fromfile(str(path), dtype=np.uint32) & 0xFFFF


def accumulate_pr(obs_pred, gt_obs, valid):
    p = obs_pred & valid
    g = gt_obs & valid
    tp = int(np.sum(g & p))
    fp = int(np.sum(~g & p))
    fn = int(np.sum(g & ~p))
    return tp, fp, fn


def metrics_from_counts(tp, fp, fn):
    prec = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    iou = tp / (tp + fp + fn) * 100 if (tp + fp + fn) > 0 else 0.0
    return prec, rec, f1, iou


def evaluate_salsanext(frames, pred_root, seq):
    """Evalua predicciones SalsaNext contra GT obs/suelo."""
    tp = fp = fn = 0
    missing = 0
    n_pts_total = 0
    for sid, lbl_path in tqdm(frames, desc='SalsaNext', unit='fr'):
        pred_path = salsanext_pred_path(pred_root, seq, sid)
        if not pred_path.exists():
            missing += 1
            continue
        lbl = load_label_uint16(lbl_path)
        pred = load_label_uint16(pred_path)
        if pred.shape[0] != lbl.shape[0]:
            print(f"  WARN scan {sid:06d}: pred {pred.shape[0]} pts vs GT {lbl.shape[0]} pts — saltando")
            missing += 1
            continue
        gt_obs = np.isin(lbl, OBSTACLE_LABELS)
        valid = ~np.isin(lbl, IGNORE_LABELS)
        obs_pred = np.isin(pred, OBSTACLE_LABELS)
        a, b, c = accumulate_pr(obs_pred, gt_obs, valid)
        tp += a; fp += b; fn += c
        n_pts_total += lbl.shape[0]
    return tp, fp, fn, missing, n_pts_total


def evaluate_pipeline(frames, seq):
    """Evalua el pipeline geometrico con el mismo protocolo point-wise."""
    from lidar_pipeline_suite import LidarPipelineSuite
    from pipeline_params import get_kitti_config

    cfg = get_kitti_config(curb=True)
    pipe = LidarPipelineSuite(cfg)

    tp = fp = fn = 0
    timings = []
    for sid, lbl_path in tqdm(frames, desc='Pipeline', unit='fr'):
        bf = str(get_scan_file(seq, sid))
        pts = np.fromfile(bf, dtype=np.float32).reshape(-1, 4)[:, :3]
        lbl = load_label_uint16(lbl_path)
        gt_obs = np.isin(lbl, OBSTACLE_LABELS)
        valid = ~np.isin(lbl, IGNORE_LABELS)
        t0 = time.time()
        r = pipe.stage3_complete(pts)
        timings.append((time.time() - t0) * 1000)
        a, b, c = accumulate_pr(r['obs_mask'], gt_obs, valid)
        tp += a; fp += b; fn += c
    return tp, fp, fn, float(np.mean(timings)) if timings else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pred_root', required=True,
                        help='Carpeta raiz con predicciones SalsaNext '
                             '(estructura: <pred_root>/sequences/08/predictions/*.label)')
    parser.add_argument('--seq', default=KITTI_VAL_SEQ,
                        help='Secuencia KITTI (default: 08, val SemanticKITTI)')
    parser.add_argument('--stride', type=int, default=1,
                        help='Procesa cada N-esimo frame (default: 1 = todos)')
    parser.add_argument('--skip_pipeline', action='store_true',
                        help='No ejecutar pipeline geometrico (solo evaluar SalsaNext)')
    parser.add_argument('--use_original_labels', action='store_true',
                        help='Usar labels SemanticKITTI vanilla (sin remapeo curb=3 de 3D-Curb). '
                             'Protocolo B del TFG: comparacion sin privilegiar la deteccion de curbs.')
    parser.add_argument('--out', default=None,
                        help='Ruta opcional para guardar resultado en texto')
    args = parser.parse_args()

    seq = args.seq
    use_curb = not args.use_original_labels
    scan_ids = discover_scan_ids(seq, args.stride, use_curb=use_curb)
    if not scan_ids:
        print(f"ERROR: no se encontraron frames en seq {seq}")
        sys.exit(1)

    # (scan_id, path al .label de GT) para no recalcular
    frames = [(sid, str(get_label_file(seq, sid, use_curb=use_curb))) for sid in scan_ids]

    protocol = 'B (vanilla SemanticKITTI)' if args.use_original_labels else 'A (3D-Curb labels, curb=3 en OBSTACLE_LABELS)'
    print('=' * 100)
    print(f'BLOQUE A — F1 obs/suelo: SalsaNext vs Pipeline geometrico (KITTI val seq {seq})')
    print(f'Protocolo: {protocol}')
    print('=' * 100)
    print(f'Frames: {len(frames)} (stride={args.stride})')
    print(f'Pred root: {args.pred_root}')

    # SalsaNext
    print('\n[1/2] Evaluando SalsaNext...')
    sn_tp, sn_fp, sn_fn, sn_miss, n_pts = evaluate_salsanext(frames, args.pred_root, seq)
    sn_p, sn_r, sn_f1, sn_iou = metrics_from_counts(sn_tp, sn_fp, sn_fn)
    print(f'  Frames faltantes / mismatched: {sn_miss}')
    print(f'  Puntos evaluados: {n_pts:,}')

    # Pipeline
    if not args.skip_pipeline:
        print('\n[2/2] Evaluando Pipeline geometrico...')
        pg_tp, pg_fp, pg_fn, pg_lat = evaluate_pipeline(frames, seq)
        pg_p, pg_r, pg_f1, pg_iou = metrics_from_counts(pg_tp, pg_fp, pg_fn)
    else:
        pg_p = pg_r = pg_f1 = pg_iou = pg_lat = None

    # Reporte
    lines = []
    lines.append('')
    lines.append('-' * 100)
    lines.append(f'Resultado (seq {seq}, {len(frames) - sn_miss} frames validos)')
    lines.append('-' * 100)
    lines.append(f"  {'Sistema':40s} | {'P':>7s} {'R':>7s} {'F1':>7s} {'IoU':>7s} | {'Lat(ms)':>9s} | {'HW':>8s}")
    lines.append(f"  {'-' * 95}")
    lines.append(f"  {'SalsaNext (KITTI weights)':40s} | {sn_p:7.2f} {sn_r:7.2f} {sn_f1:7.2f} {sn_iou:7.2f} | {'-':>9s} | {'GPU':>8s}")
    if pg_f1 is not None:
        lines.append(f"  {'Pipeline geometrico (este TFG)':40s} | {pg_p:7.2f} {pg_r:7.2f} {pg_f1:7.2f} {pg_iou:7.2f} | {pg_lat:9.1f} | {'CPU x4':>8s}")
    lines.append('')
    lines.append(f"  Conteos point-wise SalsaNext: TP={sn_tp:,}  FP={sn_fp:,}  FN={sn_fn:,}")
    if pg_f1 is not None:
        lines.append(f"  Conteos point-wise Pipeline:  TP={pg_tp:,}  FP={pg_fp:,}  FN={pg_fn:,}")
    lines.append('-' * 100)

    text = '\n'.join(lines)
    print(text)

    if args.out:
        Path(args.out).write_text(text)
        print(f'\nGuardado en: {args.out}')


if __name__ == '__main__':
    main()
