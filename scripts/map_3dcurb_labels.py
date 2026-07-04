#!/usr/bin/env python3
"""
Mapea labels curb=3 de 3D-Curb al point cloud completo de SemanticKITTI.

Genera nuevos archivos .label con las 28 clases originales + curb=3.

Uso:
    # Usa rutas de data_paths.py (env vars o config/data_paths.yaml)
    python3 scripts/map_3dcurb_labels.py

    # Rutas explícitas
    python3 scripts/map_3dcurb_labels.py \
        --data_root /ruta/a/datos \
        --curb3d_dir /ruta/a/3d_curb_labels
"""

import numpy as np
from scipy.spatial import cKDTree
from pathlib import Path
import sys
import time
import argparse

sys.path.insert(0, str(Path(__file__).parent.parent))

from data_paths import KITTI_DATA_ROOT, VELODYNE_ROOT, LABELS_ROOT, CURB_LABELS_ROOT

SEQUENCES = [f"{i:02d}" for i in range(11)]  # 00-10
TOLERANCE = 0.01  # 1cm — match exacto
CURB_LABEL = 3


def map_frame(velodyne_bin, semantickitti_label, curb3d_bin, curb3d_label):
    """
    Transfiere labels curb=3 de 3D-Curb al point cloud completo de SemanticKITTI.

    Returns:
        new_labels: array uint32 con labels actualizadas
        n_curb_mapped: número de puntos curb mapeados
        n_curb_total: número total de puntos curb en 3D-Curb
    """
    full_pts = np.fromfile(velodyne_bin, dtype=np.float32).reshape(-1, 4)[:, :3]
    full_labels = np.fromfile(semantickitti_label, dtype=np.uint32).copy()

    curb_pts = np.fromfile(curb3d_bin, dtype=np.float32).reshape(-1, 4)[:, :3]
    curb_labels = np.fromfile(curb3d_label, dtype=np.uint32)

    curb_semantic = curb_labels & 0xFFFF
    curb_mask = curb_semantic == CURB_LABEL
    n_curb_total = curb_mask.sum()

    if n_curb_total == 0:
        return full_labels, 0, 0

    curb_points = curb_pts[curb_mask]

    tree = cKDTree(full_pts)
    dist, idx = tree.query(curb_points, k=1)

    valid = dist < TOLERANCE
    n_curb_mapped = valid.sum()
    full_labels[idx[valid]] = (full_labels[idx[valid]] & 0xFFFF0000) | CURB_LABEL

    return full_labels, n_curb_mapped, n_curb_total


def process_sequence(seq, velodyne_dir, labels_dir, curb3d_dir, output_dir):
    """Procesa todos los frames de una secuencia."""
    vel_dir = velodyne_dir / seq / "velodyne"
    lab_dir = labels_dir / seq / "labels"
    curb_vel_dir = curb3d_dir / seq / "velodyne"
    curb_lab_dir = curb3d_dir / seq / "labels"
    out_dir = output_dir / seq / "labels"

    if not curb_vel_dir.exists():
        print(f"  [SKIP] Seq {seq}: no existe {curb_vel_dir}")
        return 0, 0, 0
    if not vel_dir.exists():
        print(f"  [SKIP] Seq {seq}: no existe {vel_dir}")
        return 0, 0, 0
    if not lab_dir.exists():
        print(f"  [SKIP] Seq {seq}: no existe {lab_dir}")
        return 0, 0, 0

    out_dir.mkdir(parents=True, exist_ok=True)

    curb_bins = sorted(curb_vel_dir.glob("*.bin"))
    curb_frame_ids = {b.stem for b in curb_bins}
    total_curb = 0
    total_mapped = 0
    n_frames = 0

    # Paso 1: frames CON anotación 3D-Curb → fusionar curb=3
    for curb_bin in curb_bins:
        frame_id = curb_bin.stem

        vel_file = vel_dir / f"{frame_id}.bin"
        lab_file = lab_dir / f"{frame_id}.label"
        curb_lab_file = curb_lab_dir / f"{frame_id}.label"
        out_file = out_dir / f"{frame_id}.label"

        if not vel_file.exists() or not lab_file.exists():
            continue

        new_labels, n_mapped, n_total = map_frame(vel_file, lab_file, curb_bin, curb_lab_file)
        new_labels.tofile(str(out_file))

        total_curb += n_total
        total_mapped += n_mapped
        n_frames += 1

    # Paso 2: frames SIN anotación 3D-Curb → copiar label original tal cual
    n_copied = 0
    for lab_file in sorted(lab_dir.glob("*.label")):
        frame_id = lab_file.stem
        if frame_id in curb_frame_ids:
            continue  # ya procesado en paso 1
        out_file = out_dir / f"{frame_id}.label"
        if not out_file.exists():
            import shutil
            shutil.copy2(str(lab_file), str(out_file))
            n_copied += 1

    if n_copied > 0:
        print(f"  + {n_copied} frames sin curb copiados del original")

    return n_frames, total_mapped, total_curb


def main():
    parser = argparse.ArgumentParser(description='Mapear labels 3D-Curb a SemanticKITTI completo')
    parser.add_argument('--data_root', type=str, default=None,
                        help='Directorio raíz de datos KITTI (default: usa data_paths.py)')
    parser.add_argument('--curb3d_dir', type=str, default=None,
                        help='Directorio de 3D-Curb (default: {data_root}/3d_curb_labels)')
    args = parser.parse_args()

    # Resolver rutas
    data_root = Path(args.data_root) if args.data_root else KITTI_DATA_ROOT
    velodyne_dir = data_root / "data_odometry_velodyne" / "dataset" / "sequences"
    labels_dir = data_root / "data_odometry_labels" / "dataset" / "sequences"
    curb3d_dir = Path(args.curb3d_dir) if args.curb3d_dir else data_root / "3d_curb_labels"
    output_dir = data_root / "data_curb_mapped_labels" / "dataset" / "sequences"

    print("=" * 60)
    print("Mapeo de labels 3D-Curb → SemanticKITTI completo")
    print("=" * 60)
    print(f"Velodyne:  {velodyne_dir}")
    print(f"Labels:    {labels_dir}")
    print(f"3D-Curb:   {curb3d_dir}")
    print(f"Output:    {output_dir}")
    print()

    t0 = time.time()
    grand_frames = 0
    grand_mapped = 0
    grand_curb = 0

    for seq in SEQUENCES:
        print(f"Procesando seq {seq}...")
        n_frames, n_mapped, n_curb = process_sequence(
            seq, velodyne_dir, labels_dir, curb3d_dir, output_dir)
        grand_frames += n_frames
        grand_mapped += n_mapped
        grand_curb += n_curb

        if n_frames > 0:
            pct = n_mapped / n_curb * 100 if n_curb > 0 else 0
            print(f"  {n_frames} frames | {n_curb} curb pts | {n_mapped} mapeados ({pct:.1f}%)")

    elapsed = time.time() - t0
    print()
    print("=" * 60)
    print(f"TOTAL: {grand_frames} frames | {grand_curb} curb pts | {grand_mapped} mapeados")
    print(f"Tiempo: {elapsed:.1f}s")
    print(f"Output: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
