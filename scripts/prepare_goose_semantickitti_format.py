#!/usr/bin/env python3
"""
Convierte el dataset GOOSE al formato estructurado de SemanticKITTI (secuencias
numeradas con velodyne/ y labels/), apto para entrenamiento y fine-tuning de
redes de segmentacion semantica como Cylinder3D.

Remapea las clases de GOOSE a 3 etiquetas:
  0: ignore (sky, ego, etc.)
  1: ground (asphalt, soil, grass, etc.)
  2: obstacle (vehicles, structures, vegetation, etc.)

Estructura generada:
  {output_dir}/sequences/{seq_id}/velodyne/*.bin   (symlinks a los .bin de GOOSE)
  {output_dir}/sequences/{seq_id}/labels/*.label   (etiquetas remapeadas)

Uso:
    python3 scripts/prepare_goose_semantickitti_format.py \\
        --goose_root /ruta/a/GOOSE [--output_dir /ruta/salida] [--max_scenarios N]
"""

import argparse
import numpy as np
import os
import sys
import shutil
from pathlib import Path
from tqdm import tqdm

# Labels de GOOSE (basado en detector/data_paths.py)
GOOSE_OBSTACLE_LABELS = [
    1, 4, 6, 10, 12, 13, 14, 15, 16, 17, 19, 20, 22,
    25, 27, 28, 32, 33, 34, 35, 36, 37, 38, 39, 40,
    41, 42, 45, 46, 47, 48, 49, 51, 52, 57, 58, 59, 60, 61, 62,
]
GOOSE_GROUND_LABELS = [3, 7, 9, 11, 21, 23, 24, 26, 31, 50]
GOOSE_IGNORE_LABELS = [0, 2, 5, 8, 18, 29, 30, 43, 44, 53, 54, 55, 56]

def create_mapping():
    """Crea array de búsqueda rápida para remapeo (0-255)."""
    mapping = np.zeros(256, dtype=np.uint32)
    for l in GOOSE_IGNORE_LABELS: mapping[l] = 0
    for l in GOOSE_GROUND_LABELS: mapping[l] = 1
    for l in GOOSE_OBSTACLE_LABELS: mapping[l] = 2
    return mapping

def process_split(goose_root, output_dir, split, mapping, start_seq_id=0, max_scenarios=None):
    """Procesa un split (train/val) y crea secuencias numeradas."""
    goose_root = Path(goose_root)
    
    # GOOSE tiene carpetas separadas: goose_3d_train y goose_3d_val
    split_root = goose_root / f"goose_3d_{split}"
    if not split_root.exists():
        print(f"WARN: Carpeta {split_root} no encontrada. Saltando split '{split}'.")
        return start_seq_id

    # Intentar encontrar lidar/ o velodyne/ dentro del split
    lidar_base = None
    for name in ['lidar', 'velodyne']:
        path = split_root / name / split
        if path.exists():
            lidar_base = path
            break
    
    label_base = split_root / 'labels' / split
    
    if not lidar_base or not label_base.exists():
        print(f"WARN: Estructura interna para split '{split}' en {split_root} no encontrada.")
        return start_seq_id

    scenarios = sorted([d.name for d in lidar_base.iterdir() if d.is_dir()])
    if max_scenarios:
        scenarios = scenarios[:max_scenarios]
        
    print(f"Procesando split '{split}': {len(scenarios)} escenarios...")

    seq_id = start_seq_id
    for sc in scenarios:
        sc_lidar_dir = lidar_base / sc
        sc_label_dir = label_base / sc
        
        # Emparejar archivos por timestamp
        bins = sorted(list(sc_lidar_dir.glob('*.bin')))
        labels = {f.stem.split('_goose')[0]: f for f in sc_label_dir.glob('*.label')}
        
        # Directorios de salida
        seq_path = Path(output_dir) / 'sequences' / f"{seq_id:02d}"
        vel_out = seq_path / 'velodyne'
        lab_out = seq_path / 'labels'
        vel_out.mkdir(parents=True, exist_ok=True)
        lab_out.mkdir(parents=True, exist_ok=True)

        count = 0
        for bfile in bins:
            key = bfile.stem.split('_vls128')[0]
            if key not in labels: continue
            
            lfile = labels[key]
            
            # 1. Symlink al binario
            target_bin = vel_out / f"{count:06d}.bin"
            if target_bin.exists(): target_bin.unlink()
            os.symlink(os.path.abspath(bfile), target_bin)
            
            # 2. Remapear y guardar label
            target_lab = lab_out / f"{count:06d}.label"
            raw_labels = np.fromfile(str(lfile), dtype=np.uint32)
            sem_labels = raw_labels & 0xFFFF
            inst_labels = raw_labels >> 16
            
            remapped_sem = mapping[sem_labels % 256].astype(np.uint32)
            final_labels = (inst_labels << 16) | remapped_sem
            final_labels.tofile(str(target_lab))
            
            count += 1
            
        print(f"  Seq {seq_id:02d} ({sc}): {count} frames")
        seq_id += 1
        
    return seq_id

def main():
    parser = argparse.ArgumentParser(description="Convertir GOOSE a formato SemanticKITTI")
    parser.add_argument('--goose_root', required=True, help="Ruta al dataset GOOSE")
    parser.add_argument('--output_dir', default="/tmp/goose_sk_format", help="Ruta de salida")
    parser.add_argument('--max_scenarios', type=int, default=None, help="Máximo de escenarios por split (para prueba rápida)")
    args = parser.parse_args()

    mapping = create_mapping()
    
    # Limpiar o avisar
    if os.path.exists(args.output_dir):
        print(f"AVISO: {args.output_dir} ya existe. Se sobrescribirá.")
    
    next_id = process_split(args.goose_root, args.output_dir, 'train', mapping, 0, args.max_scenarios)
    process_split(args.goose_root, args.output_dir, 'val', mapping, next_id, args.max_scenarios)

    print("\nCompletado. Estructura creada en", args.output_dir)
    print("Mapeo binario: 0=ignore, 1=ground, 2=obstacle")

if __name__ == "__main__":
    main()
