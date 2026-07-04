#!/usr/bin/env python3
"""
Estudio de ablacion por etapa sobre el recall por instancia en SemanticKITTI.

Ejecuta cuatro variantes del pipeline y, para cada una, mide el recall a nivel
de objeto:
  (A) Segmentacion de suelo Patchwork++ sin mejoras
  (B) + Rechazo de paredes
  (C) + Deteccion de bordillos
  (D) Pipeline completo (añade clustering DBSCAN y extracción de OBBs)

Reporta dos criterios de recall por instancia: E1 (cobertura de puntos del
objeto >= 50%) y E3 (centro del objeto contenido en algun OBB predicho).
Permite analizar la contribucion incremental de cada etapa al recall por
objeto, mas alla del F1 por punto.

Uso:
    python3 tests/evaluation/test_kitti_ablation_stages_instance.py --seq 08 --stride 5
"""

import argparse, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from lidar_pipeline_suite import LidarPipelineSuite
from pipeline_params import get_kitti_config
from data_paths import get_scan_file, get_labels_dir

INSTANCE_CLASSES = {
    10: 'car', 11: 'bicycle', 13: 'bus', 15: 'motorcycle', 18: 'truck',
    20: 'other-veh', 30: 'person', 31: 'bicyclist', 32: 'motorcyclist',
    252: 'mov-car', 253: 'mov-bicyclist', 254: 'mov-person',
    255: 'mov-motorcyclist', 257: 'mov-bus', 258: 'mov-truck', 259: 'mov-other-veh',
}

VARIANTS = [
    ('A_PW',       dict(wr=False, curb=False, stage4=False)),
    ('B_PW+WR',    dict(wr=True,  curb=False, stage4=False)),
    ('C_PW+WR+Curb', dict(wr=True, curb=True,  stage4=False)),
    ('D_Full',     dict(wr=True,  curb=True,  stage4=True)),
]


def make_pipe(wr, curb):
    cfg = get_kitti_config(curb=curb)
    cfg.verbose = False
    cfg.enable_hybrid_wall_rejection = wr
    cfg.enable_curb_detection = curb
    return LidarPipelineSuite(cfg)


def eval_e1_e3(pts, sem, inst, obs_mask, pred_obbs):
    tp1 = fn1 = tp3 = fn3 = 0
    for cls in INSTANCE_CLASSES:
        cm = sem == cls
        if not cm.any():
            continue
        for iid in np.unique(inst[cm]):
            m = cm & (inst == iid)
            nt = int(m.sum())
            if nt < 5:
                continue
            # E1
            if int((m & obs_mask).sum()) / nt >= 0.5:
                tp1 += 1
            else:
                fn1 += 1
            # E3
            if pred_obbs:
                c = pts[m].mean(axis=0)
                det = False
                for o in pred_obbs:
                    p = c - o['center']
                    cy, sy = np.cos(-o['yaw']), np.sin(-o['yaw'])
                    px, py = p[0]*cy - p[1]*sy, p[0]*sy + p[1]*cy
                    dx, dy, dz = o['size']
                    if abs(px)<=dx/2+0.5 and abs(py)<=dy/2+0.5 and abs(p[2])<=dz/2+0.5:
                        det = True; break
                if det: tp3 += 1
                else: fn3 += 1
            else:
                fn3 += 1
    return tp1, fn1, tp3, fn3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', type=str, default='08')
    ap.add_argument('--stride', type=int, default=5)
    args = ap.parse_args()

    label_files = sorted(get_labels_dir(args.seq, use_curb=True).glob('*.label'))[::args.stride]
    print(f'ABLATION STAGES — KITTI val seq {args.seq} | {len(label_files)} frames\n')

    results = {}
    for name, params in VARIANTS:
        pipe = make_pipe(params['wr'], params['curb'])
        use_s4 = params['stage4']
        tp1 = fn1 = tp3 = fn3 = 0
        t0 = time.time()
        for i, lf in enumerate(label_files):
            bf = get_scan_file(args.seq, int(lf.stem))
            if not bf.exists():
                continue
            pts = np.fromfile(str(bf), dtype=np.float32).reshape(-1, 4)[:, :3]
            raw = np.fromfile(str(lf), dtype=np.uint32)
            sem, inst = raw & 0xFFFF, raw >> 16
            n = min(len(pts), len(sem))
            pts, sem, inst = pts[:n], sem[:n], inst[:n]

            if use_s4:
                res, obbs = pipe.stage4_complete(pts)
            else:
                # Solo hasta la etapa de mascara de obstaculos (sin DBSCAN ni OBBs)
                res = pipe.stage2_complete(pts)
                obbs = []
            a, b, c, d = eval_e1_e3(pts, sem, inst, res['obs_mask'], obbs)
            tp1 += a; fn1 += b; tp3 += c; fn3 += d

        elapsed = time.time() - t0
        r1 = tp1 / (tp1+fn1) * 100 if (tp1+fn1) else 0
        r3 = tp3 / (tp3+fn3) * 100 if (tp3+fn3) else 0
        results[name] = (r1, r3, elapsed)
        print(f'  {name:<18} E1={r1:5.1f}%  E3={r3:5.1f}%  ({elapsed:.0f}s)')

    print()
    print(f'{"Variante":<18} {"E1 Cov":>10} {"E3 OBB":>10}')
    print('-' * 42)
    for name, (r1, r3, _) in results.items():
        print(f'{name:<18} {r1:>9.1f}% {r3:>9.1f}%')


if __name__ == '__main__':
    main()
