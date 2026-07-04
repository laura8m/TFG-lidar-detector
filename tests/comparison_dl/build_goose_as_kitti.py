#!/usr/bin/env python3
"""
Construye un arbol con la estructura de SemanticKITTI
(sequences/SS/velodyne/*.bin + labels) usando symlinks a frames de GOOSE, para
poder lanzar modelos de deep learning entrenados en SemanticKITTI (SalsaNext,
Cylinder3D, etc.) sobre nubes de GOOSE sin modificar el codigo de inferencia.

Estructura GOOSE de entrada esperada:
    <GOOSE_ROOT>/(lidar|velodyne)/val/<scenario>/*.bin
    <GOOSE_ROOT>/labels/val/<scenario>/*.label

Estructura de salida (formato KITTI):
    <OUT_ROOT>/dataset/sequences/<seq>/velodyne/{idx:06d}.bin    (symlink)
    <OUT_ROOT>/dataset/sequences/<seq>/labels/{idx:06d}.label    (symlink)
    <OUT_ROOT>/manifest.json   (mapeo idx -> (escenario, archivo original))

Tras ejecutar el script, configurar el split de validacion del modelo para que
apunte a la secuencia generada y crear, si es necesario, secuencias dummy para
las que el parser del modelo espere encontrar.

Uso:
    python3 tests/comparison_dl/build_goose_as_kitti.py \\
        --goose_root /ruta/a/goose_3d_val \\
        --scenario 2023-05-17_neubiberg_sunny \\
        --out_root /ruta/a/goose_as_kitti \\
        --seq 99

    # Todos los escenarios fusionados en una sola "secuencia":
    python3 tests/comparison_dl/build_goose_as_kitti.py \\
        --goose_root /ruta/a/goose_3d_val \\
        --out_root /ruta/a/goose_as_kitti --seq 99
"""

import argparse
import json
from pathlib import Path
import sys


def find_velodyne_base(goose_root: Path):
    """Devuelve la base de bins; soporta tanto 'lidar' como 'velodyne'."""
    for name in ('lidar', 'velodyne'):
        candidate = goose_root / name / 'val'
        if candidate.exists():
            return candidate, name
    raise FileNotFoundError(
        f"No se encontro 'lidar/val' ni 'velodyne/val' bajo {goose_root}")


def list_scenarios(vel_base: Path):
    return sorted(d.name for d in vel_base.iterdir() if d.is_dir())


def collect_frames(vel_dir: Path, lab_dir: Path):
    """Empareja .bin con .label por key (stem sin sufijos vls128/goose)."""
    bins = {f.stem.split('_vls128')[0]: f for f in sorted(vel_dir.glob('*.bin'))}
    labels = {f.stem.split('_goose')[0]: f for f in sorted(lab_dir.glob('*.label'))}
    common_keys = sorted(set(bins.keys()) & set(labels.keys()))
    return [(key, bins[key], labels[key]) for key in common_keys]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--goose_root', required=True, type=Path,
                   help='Raiz GOOSE: la que contiene lidar/ (o velodyne/) y labels/')
    p.add_argument('--out_root', required=True, type=Path,
                   help='Raiz del arbol fake KITTI a crear')
    p.add_argument('--seq', default='99',
                   help='String de 2 caracteres para la secuencia fake (default: "99")')
    p.add_argument('--scenario', default=None,
                   help='Limitar a un solo escenario (default: todos los val)')
    p.add_argument('--dry_run', action='store_true',
                   help='Solo listar lo que se haria, sin crear symlinks')
    args = p.parse_args()

    vel_base, name = find_velodyne_base(args.goose_root)
    lab_base = args.goose_root / 'labels' / 'val'
    if not lab_base.exists():
        print(f'ERROR: no existe {lab_base}'); sys.exit(1)
    print(f'Base bins   : {vel_base} ({name}/)')
    print(f'Base labels : {lab_base}')

    scenarios = [args.scenario] if args.scenario else list_scenarios(vel_base)
    print(f'Escenarios  : {len(scenarios)} -> {scenarios[:3]}{"..." if len(scenarios) > 3 else ""}')

    # Colectar (escenario, key, bin, label) globalmente, ordenados deterministicamente
    all_frames = []
    for sc in scenarios:
        vel_dir = vel_base / sc
        lab_dir = lab_base / sc
        if not vel_dir.exists():
            print(f'  WARN: escenario {sc} no tiene bins en {vel_dir}'); continue
        frames = collect_frames(vel_dir, lab_dir)
        print(f'  {sc:50s} -> {len(frames)} frames')
        for key, b, l in frames:
            all_frames.append((sc, key, b, l))

    if not all_frames:
        print('ERROR: no se encontraron frames'); sys.exit(1)
    print(f'\nTotal frames: {len(all_frames)}')

    if args.dry_run:
        print('\n(dry_run: no se crean symlinks)'); return

    # Crear arbol fake KITTI
    seq_dir = args.out_root / 'dataset' / 'sequences' / args.seq
    vel_out = seq_dir / 'velodyne'
    lab_out = seq_dir / 'labels'
    vel_out.mkdir(parents=True, exist_ok=True)
    lab_out.mkdir(parents=True, exist_ok=True)

    manifest = {'seq': args.seq, 'frames': []}
    for idx, (sc, key, bin_path, lab_path) in enumerate(all_frames):
        kitti_name = f'{idx:06d}'
        (vel_out / f'{kitti_name}.bin').unlink(missing_ok=True)
        (lab_out / f'{kitti_name}.label').unlink(missing_ok=True)
        (vel_out / f'{kitti_name}.bin').symlink_to(bin_path.resolve())
        (lab_out / f'{kitti_name}.label').symlink_to(lab_path.resolve())
        manifest['frames'].append({
            'idx': idx,
            'kitti_name': kitti_name,
            'goose_scenario': sc,
            'goose_key': key,
            'bin': str(bin_path),
            'label': str(lab_path),
        })

    manifest_path = args.out_root / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2))

    print(f'\nCreado arbol fake KITTI en: {args.out_root}/dataset/sequences/{args.seq}/')
    print(f'  velodyne/: {len(all_frames)} symlinks')
    print(f'  labels/:   {len(all_frames)} symlinks')
    print(f'  manifest:  {manifest_path}')
    print('\nSiguiente paso: crear secuencias dummy 00-21 (salvo la generada) para que el parser no falle.')


if __name__ == '__main__':
    main()
