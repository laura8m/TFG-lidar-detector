#!/usr/bin/env python3
"""
Comparacion contextual point-wise de la deteccion de bordillo (clase curb)
entre el pipeline geometrico y CurbNet.

Calcula Precision / Recall / F1 point-wise sobre la clase curb del pipeline en
las secuencias de validacion oficiales de CurbNet, y los yuxtapone con los
valores publicados por CurbNet (no re-ejecutados; pesos no disponibles).

Caveat metodologico:
  - CurbNet es un segmentador semantico supervisado denso, entrenado
    especificamente con la clase curb y evaluado a rango completo.
  - El pipeline detecta la linea de bordillo (discontinuidad inter-ring) hasta
    un rango maximo, sin entrenamiento. Su metrica natural es el recall a nivel
    de instancia (ver test_kitti_curb_physical_set).
  - El F1 point-wise no es la metrica natural del pipeline; se reporta solo para
    disponer de una comparacion en la misma unidad que CurbNet, advirtiendo de
    que son paradigmas distintos.
  - La opcion --max_range restringe la evaluacion al rango operativo del
    pipeline para una comparacion mas justa, ademas del rango completo.

Uso:
    python3 tests/comparison_dl/test_curbnet_pointwise_vs_pipeline.py \\
        --seqs 02 03 07 --stride 3 \\
        --out tests/comparison_dl/RESULTADO_BLOQUE_B_POINTWISE.txt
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

from lidar_pipeline_suite import LidarPipelineSuite
from pipeline_params import get_kitti_config
from data_paths import get_velodyne_dir, get_labels_dir, CURB_LABEL

# Numeros PUBLICADOS por CurbNet (no re-ejecutados) — Tabla III, arXiv 2403.16794
CURBNET_PUBLISHED = {
    'CurbNet (publicado)':       (0.8293, 0.8569, 0.8429),
    'CurbNet-post (publicado)':  (0.8744, 0.8648, 0.8696),
    'Cylinder3D (publicado)':    (0.8049, 0.8038, 0.7942),
}


def discover_ids(seq, stride):
    vel = get_velodyne_dir(seq)
    lab = get_labels_dir(seq, use_curb=True)
    if not vel.exists() or not lab.exists():
        return []
    vids = {int(f.stem) for f in vel.glob('*.bin')}
    lids = {int(f.stem) for f in lab.glob('*.label')}
    return sorted(vids & lids)[::stride]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seqs', nargs='+', default=['02', '03', '07'])
    ap.add_argument('--stride', type=int, default=3)
    ap.add_argument('--max_range', type=float, default=None,
                    help='Restringe la evaluacion point-wise a puntos con '
                         'rango XY <= max_range (m). Default: sin limite (rango completo).')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    cfg = get_kitti_config(curb=True)
    cfg.verbose = False
    pipe = LidarPipelineSuite(cfg)

    tp = fp = fn = 0
    n_frames = 0
    per_seq = {}

    for seq in args.seqs:
        ids = discover_ids(seq, args.stride)
        if not ids:
            print(f'  WARN seq {seq}: sin frames'); continue
        vel = get_velodyne_dir(seq)
        lab = get_labels_dir(seq, use_curb=True)
        s_tp = s_fp = s_fn = 0
        for sid in tqdm(ids, desc=f'seq {seq}', unit='fr'):
            bf = vel / f'{sid:06d}.bin'
            lf = lab / f'{sid:06d}.label'
            if not bf.exists():
                continue
            pts = np.fromfile(str(bf), dtype=np.float32).reshape(-1, 4)[:, :3]
            lbl = np.fromfile(str(lf), dtype=np.uint32) & 0xFFFF
            r = pipe.stage3_complete(pts)
            pred_curb = r['curb_mask']
            gt_curb = (lbl == int(CURB_LABEL))

            if args.max_range is not None:
                rng = np.sqrt(pts[:, 0]**2 + pts[:, 1]**2)
                valid = rng <= args.max_range
                pred_curb = pred_curb & valid
                gt_curb = gt_curb & valid

            s_tp += int(np.sum(pred_curb & gt_curb))
            s_fp += int(np.sum(pred_curb & ~gt_curb))
            s_fn += int(np.sum(~pred_curb & gt_curb))
            n_frames += 1
        per_seq[seq] = (s_tp, s_fp, s_fn)
        tp += s_tp; fp += s_fp; fn += s_fn

    def prf(a, b, c):
        p = a / (a + b) if (a + b) else 0.0
        r = a / (a + c) if (a + c) else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        return p, r, f

    rng_tag = f'rango<= {args.max_range}m' if args.max_range else 'rango completo'

    lines = []
    lines.append('=' * 92)
    lines.append(f'BLOQUE B — Curb F1 POINT-WISE (seqs {"/".join(args.seqs)}, {n_frames} frames, {rng_tag})')
    lines.append('=' * 92)
    lines.append('')
    lines.append('  *** COMPARACION CONTEXTUAL — NO controlada ***')
    lines.append('  Pipeline: MEDIDO (este TFG, sin entrenamiento, CPU, single-frame).')
    lines.append('  CurbNet/Cylinder3D: PUBLICADO en paper (no re-ejecutado; pesos CurbNet no disponibles).')
    lines.append('  Paradigmas distintos: CurbNet = segmentador denso supervisado; Pipeline = detector')
    lines.append('  geometrico de la linea de bordillo. El F1 point-wise NO es la metrica natural del')
    lines.append('  pipeline (ver Physical Set Recall instance-level).')
    lines.append('')
    lines.append(f"  {'Sistema':32s} | {'Precision':>9s} {'Recall':>9s} {'F1':>9s} | {'Fuente':>12s}")
    lines.append(f"  {'-'*80}")

    p, r, f = prf(tp, fp, fn)
    lines.append(f"  {'Pipeline geometrico (este TFG)':32s} | {p*100:8.2f}% {r*100:8.2f}% {f*100:8.2f}% | {'MEDIDO':>12s}")
    for name, (pp, rr, ff) in CURBNET_PUBLISHED.items():
        lines.append(f"  {name:32s} | {pp*100:8.2f}% {rr*100:8.2f}% {ff*100:8.2f}% | {'publicado':>12s}")
    lines.append('')
    lines.append('  Conteos point-wise pipeline:')
    lines.append(f"    Global: TP={tp:,}  FP={fp:,}  FN={fn:,}")
    for seq, (a, b, c) in per_seq.items():
        pp, rr, ff = prf(a, b, c)
        lines.append(f"    seq {seq}: P={pp*100:5.2f}%  R={rr*100:5.2f}%  F1={ff*100:5.2f}%  (TP={a:,} FP={b:,} FN={c:,})")
    lines.append('=' * 92)

    text = '\n'.join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text)
        print(f'\nGuardado en: {args.out}')


if __name__ == '__main__':
    main()
