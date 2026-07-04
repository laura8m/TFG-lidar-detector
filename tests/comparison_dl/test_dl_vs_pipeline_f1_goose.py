#!/usr/bin/env python3
"""
Evalua el efecto del cambio de dominio (domain shift) obstaculo/suelo: compara
un modelo de aprendizaje profundo entrenado en SemanticKITTI y evaluado sobre
GOOSE off-road sin fine-tuning, frente al pipeline geometrico.

Es agnostico al modelo: sirve para cualquier red que emita la ontologia de
SemanticKITTI (p. ej. SalsaNext o Cylinder3D). Basta con apuntar ``--pred_root``
a la carpeta de predicciones del modelo y fijar ``--model_name`` para etiquetar
la salida.

Mapeo entre ontologias:
  - Predicciones en ontologia SemanticKITTI (las clases que aprendio la red);
    se mapean a obstaculo/suelo con OBSTACLE_LABELS / IGNORE_LABELS.
  - Ground truth en ontologia GOOSE; se mapea a obstaculo/suelo con
    GOOSE_OBSTACLE_LABELS / GOOSE_IGNORE_LABELS.

Asume que el modelo se ha ejecutado sobre el arbol con estructura KITTI generado
por build_goose_as_kitti.py. Las predicciones se localizan en
<pred_root>/sequences/<seq>/predictions/{idx:06d}.label y el manifest.json del
generador reasocia cada prediccion con su escenario y archivo GOOSE original.

Uso:
    python3 tests/comparison_dl/test_dl_vs_pipeline_f1_goose.py \\
        --pred_root /ruta/<modelo>/predictions_goose \\
        --manifest /ruta/goose_as_kitti/manifest.json \\
        --model_name SalsaNext \\
        --seq 99 \\
        --stride 1 \\
        --out tests/comparison_dl/RESULTADO_DL_GOOSE.txt
"""

import argparse
import json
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

from data_paths import (GOOSE_IGNORE_LABELS, GOOSE_OBSTACLE_LABELS,
                        IGNORE_LABELS, OBSTACLE_LABELS)


def load_label_uint16(path):
    return np.fromfile(str(path), dtype=np.uint32) & 0xFFFF


def accumulate_pr(obs_pred, gt_obs, valid):
    p = obs_pred & valid; g = gt_obs & valid
    tp = int(np.sum(g & p))
    fp = int(np.sum(~g & p))
    fn = int(np.sum(g & ~p))
    return tp, fp, fn


def metrics(tp, fp, fn):
    prec = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    iou = tp / (tp + fp + fn) * 100 if (tp + fp + fn) > 0 else 0.0
    return prec, rec, f1, iou


def evaluate_dl_goose(frames, pred_root, seq, model_name='DL'):
    """frames: lista de dicts del manifest. pred_root/sequences/<seq>/predictions/<kitti_name>.label"""
    tp = fp = fn = 0; missing = 0; n_pts = 0
    for f in tqdm(frames, desc=f'{model_name}-GOOSE', unit='fr'):
        pred_path = Path(pred_root) / 'sequences' / seq / 'predictions' / f"{f['kitti_name']}.label"
        gt_path = Path(f['label'])
        if not pred_path.exists() or not gt_path.exists():
            missing += 1; continue
        pred = load_label_uint16(pred_path)        # ontologia KITTI
        gt = load_label_uint16(gt_path)            # ontologia GOOSE
        if pred.shape[0] != gt.shape[0]:
            print(f"  WARN {f['kitti_name']}: pred {pred.shape[0]} vs GT {gt.shape[0]} — skip")
            missing += 1; continue
        gt_obs = np.isin(gt, GOOSE_OBSTACLE_LABELS)
        valid = ~np.isin(gt, GOOSE_IGNORE_LABELS)
        obs_pred = np.isin(pred, OBSTACLE_LABELS)  # KITTI ontology
        a, b, c = accumulate_pr(obs_pred, gt_obs, valid)
        tp += a; fp += b; fn += c
        n_pts += gt.shape[0]
    return tp, fp, fn, missing, n_pts


def evaluate_pipeline_goose(frames):
    """Pipeline geometrico sobre las nubes GOOSE referenciadas en el manifest."""
    from lidar_pipeline_suite import LidarPipelineSuite
    from pipeline_params import get_goose_config
    cfg = get_goose_config(curb=True)
    pipe = LidarPipelineSuite(cfg)
    tp = fp = fn = 0; timings = []
    for f in tqdm(frames, desc='Pipeline-GOOSE', unit='fr'):
        bf = f['bin']; lf = f['label']
        pts = np.fromfile(bf, dtype=np.float32).reshape(-1, 4)[:, :3]
        gt = load_label_uint16(lf)
        gt_obs = np.isin(gt, GOOSE_OBSTACLE_LABELS)
        valid = ~np.isin(gt, GOOSE_IGNORE_LABELS)
        t0 = time.time()
        r = pipe.stage3_complete(pts)
        timings.append((time.time() - t0) * 1000)
        a, b, c = accumulate_pr(r['obs_mask'], gt_obs, valid)
        tp += a; fp += b; fn += c
    return tp, fp, fn, float(np.mean(timings)) if timings else 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pred_root', required=True)
    p.add_argument('--manifest', required=True, type=Path,
                   help='manifest.json producido por build_goose_as_kitti.py')
    p.add_argument('--model_name', default='DL model',
                   help='Nombre del modelo para etiquetar la salida (p. ej. SalsaNext, Cylinder3D)')
    p.add_argument('--seq', default='99')
    p.add_argument('--stride', type=int, default=1)
    p.add_argument('--scenario_filter', default=None,
                   help='Restringe a un escenario GOOSE concreto')
    p.add_argument('--skip_pipeline', action='store_true')
    p.add_argument('--out', default=None)
    args = p.parse_args()

    manifest = json.loads(args.manifest.read_text())
    frames = manifest['frames']
    if args.scenario_filter:
        frames = [f for f in frames if f['goose_scenario'] == args.scenario_filter]
    frames = frames[::args.stride]
    if not frames:
        print('ERROR: 0 frames tras filtros'); sys.exit(1)

    scenarios = sorted({f['goose_scenario'] for f in frames})
    print('=' * 100)
    print(f'Domain shift obs/suelo: {args.model_name} (KITTI weights) -> GOOSE val')
    print('=' * 100)
    print(f'Frames: {len(frames)} (stride={args.stride})')
    print(f'Escenarios GOOSE: {scenarios}')
    print(f'Pred root: {args.pred_root}')

    print(f'\n[1/2] Evaluando {args.model_name} (cross-domain)...')
    sn_tp, sn_fp, sn_fn, sn_miss, n_pts = evaluate_dl_goose(frames, args.pred_root, args.seq, args.model_name)
    sn_p, sn_r, sn_f1, sn_iou = metrics(sn_tp, sn_fp, sn_fn)
    print(f'  Frames faltantes / mismatched: {sn_miss}')
    print(f'  Puntos evaluados: {n_pts:,}')

    if not args.skip_pipeline:
        print('\n[2/2] Evaluando Pipeline geometrico (mismo escenario GOOSE)...')
        pg_tp, pg_fp, pg_fn, pg_lat = evaluate_pipeline_goose(frames)
        pg_p, pg_r, pg_f1, pg_iou = metrics(pg_tp, pg_fp, pg_fn)
    else:
        pg_p = pg_r = pg_f1 = pg_iou = pg_lat = None

    lines = ['', '-' * 100,
             f'Resultado (escenarios GOOSE val, {len(frames) - sn_miss} frames validos)',
             '-' * 100,
             f"  {'Sistema':40s} | {'P':>7s} {'R':>7s} {'F1':>7s} {'IoU':>7s} | {'Lat(ms)':>9s} | {'HW':>8s}",
             f"  {'-' * 95}",
             f"  {f'{args.model_name} (KITTI weights) on GOOSE':40s} | {sn_p:7.2f} {sn_r:7.2f} {sn_f1:7.2f} {sn_iou:7.2f} | {'-':>9s} | {'GPU':>8s}"]
    if pg_f1 is not None:
        lines.append(f"  {'Pipeline geometrico (este TFG)':40s} | {pg_p:7.2f} {pg_r:7.2f} {pg_f1:7.2f} {pg_iou:7.2f} | {pg_lat:9.1f} | {'CPU x4':>8s}")
    lines.append('')
    lines.append(f"  Conteos point-wise {args.model_name}: TP={sn_tp:,}  FP={sn_fp:,}  FN={sn_fn:,}")
    if pg_f1 is not None:
        lines.append(f"  Conteos point-wise Pipeline:  TP={pg_tp:,}  FP={pg_fp:,}  FN={pg_fn:,}")
    lines.append('-' * 100)
    text = '\n'.join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text); print(f'\nGuardado en: {args.out}')


if __name__ == '__main__':
    main()
