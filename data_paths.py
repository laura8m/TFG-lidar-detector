#!/usr/bin/env python3
"""
data_paths.py
=============
Módulo centralizado para rutas de datos y etiquetas semánticas.

Reúne en un único lugar la resolución de rutas a los archivos de nube de puntos
(.bin) y etiquetas (.label) de cada dataset, junto con la definición de qué
etiquetas semánticas corresponden a obstáculos, suelo, clases a ignorar y clases
instanciables. De esta forma el resto del código no depende de la disposición
concreta de los directorios ni duplica los mapeos de etiquetas.

Soporta SemanticKITTI, 3D-Curb y GOOSE. Las rutas se configuran mediante
variables de entorno o el archivo config/data_paths.yaml.

Estructura esperada (SemanticKITTI):
    {DATA_ROOT}/data_odometry_velodyne/dataset/sequences/{seq}/velodyne/{scan_id:06d}.bin
    {DATA_ROOT}/data_odometry_labels/dataset/sequences/{seq}/labels/{scan_id:06d}.label
    {DATA_ROOT}/data_curb_mapped_labels/dataset/sequences/{seq}/labels/{scan_id:06d}.label

Estructura esperada (GOOSE):
    {GOOSE_ROOT}/goose_3d_val/lidar/val/{scenario}/*.bin
    {GOOSE_ROOT}/goose_3d_val/labels/val/{scenario}/*.label

Configuración de rutas (por orden de prioridad):
    1. Variable de entorno: KITTI_DATA_ROOT, GOOSE_DATA_ROOT
    2. Archivo config/data_paths.yaml
    3. Ruta por defecto: ../  (directorio padre del detector)

Uso:
    from data_paths import (get_scan_file, get_label_file, get_sequence_info,
                            OBSTACLE_LABELS, GROUND_LABELS, IGNORE_LABELS)
"""

import os
import numpy as np
from pathlib import Path

# ================================================================================
# RUTAS (configurables)
# ================================================================================

_CONFIG_DIR = Path(__file__).parent / "config"
_DEFAULT_DATA_ROOT = Path(__file__).parent.parent.resolve()


def _load_data_roots():
    """Carga rutas de datos desde env vars o config/data_paths.yaml."""
    kitti_root = os.environ.get('KITTI_DATA_ROOT')
    goose_root = os.environ.get('GOOSE_DATA_ROOT')

    # Intentar cargar de YAML si no hay env vars
    yaml_path = _CONFIG_DIR / "data_paths.yaml"
    if yaml_path.exists() and (kitti_root is None or goose_root is None):
        try:
            import yaml
            with open(yaml_path) as f:
                paths = yaml.safe_load(f) or {}
            if kitti_root is None:
                kitti_root = paths.get('kitti_data_root')
            if goose_root is None:
                goose_root = paths.get('goose_data_root')
        except ImportError:
            pass  # yaml no instalado, usar defaults

    kitti_root = Path(kitti_root) if kitti_root else _DEFAULT_DATA_ROOT
    goose_root = Path(goose_root) if goose_root else None

    return kitti_root, goose_root


KITTI_DATA_ROOT, GOOSE_DATA_ROOT = _load_data_roots()

# Rutas SemanticKITTI
VELODYNE_ROOT = KITTI_DATA_ROOT / "data_odometry_velodyne" / "dataset" / "sequences"
LABELS_ROOT = KITTI_DATA_ROOT / "data_odometry_labels" / "dataset" / "sequences"
CURB_LABELS_ROOT = KITTI_DATA_ROOT / "data_curb_mapped_labels" / "dataset" / "sequences"


# ================================================================================
# ETIQUETAS SEMANTICKITTI
# ================================================================================

OBSTACLE_LABELS = np.array([
    3,                                      # curb (3D-Curb dataset)
    10, 11, 13, 15, 16, 18, 20,            # vehículos
    30, 31, 32,                             # personas
    50, 51,                                 # estructuras (building, fence)
    70, 71,                                 # vegetación
    80, 81,                                 # postes
    252, 253, 254, 255, 256, 257, 258, 259  # objetos móviles
], dtype=np.uint32)

GROUND_LABELS = np.array([40, 44, 48, 49, 60, 72], dtype=np.uint32)

IGNORE_LABELS = np.array([0, 1, 52, 99], dtype=np.uint32)

CURB_LABEL = np.uint32(3)


# ================================================================================
# ETIQUETAS GOOSE
# ================================================================================

GOOSE_OBSTACLE_LABELS = np.array([
    1, 4, 6, 10, 12, 13, 14, 15, 16, 17, 19, 20, 22,
    25, 27, 28, 32, 33, 34, 35, 36, 37, 38, 39, 40,
    41, 42, 45, 46, 47, 48, 49, 51, 52, 57, 58, 59, 60, 61, 62,
    63,  # military_vehicle (has_instance=1 en CSV oficial; no presente en val
         # pero incluido por coherencia con GOOSE_INSTANCE_CLASSES)
], dtype=np.uint32)

GOOSE_GROUND_LABELS = np.array([3, 7, 9, 11, 21, 23, 24, 26, 31, 50], dtype=np.uint32)

GOOSE_IGNORE_LABELS = np.array([0, 2, 5, 8, 18, 29, 30, 43, 44, 53, 54, 55, 56], dtype=np.uint32)

GOOSE_CURB_LABEL = np.uint32(22)


# ================================================================================
# CLASES INSTANCIABLES (panoptic) — fuente única de verdad
# ================================================================================
# IMPORTANTE: estos diccionarios definen las clases con has_instance=1 en cada
# dataset. Cualquier evaluación a nivel de instancia (recall/precision/F1) debe
# importar de aquí para garantizar coherencia metodológica.
# No redefinir localmente.

# KITTI: clases dinámicas con identificadores de instancia panóptica en
# SemanticKITTI. Ontología base (10-32) + variantes en movimiento (252-259,
# las mismas clases pero marcadas como móviles).
KITTI_INSTANCE_CLASSES = {
    10:  'car',
    11:  'bicycle',
    13:  'bus',
    15:  'motorcycle',
    16:  'on-rails',
    18:  'truck',
    20:  'other-veh',
    30:  'person',
    31:  'bicyclist',
    32:  'motorcyclist',
    252: 'mov-car',
    253: 'mov-bicyclist',
    254: 'mov-person',
    255: 'mov-motorcyclist',
    256: 'mov-on-rails',
    257: 'mov-bus',
    258: 'mov-truck',
    259: 'mov-other-veh',
}

# GOOSE: clases con has_instance=1 según goose_3d_val/goose_label_mapping.csv.
# Verificado contra el mapeo oficial del dataset. Usar un conjunto distinto
# supondría trabajar con datos inconsistentes respecto a su documentación.
GOOSE_INSTANCE_CLASSES = {
    1:  'traffic_cone',
    6:  'street_light',
    10: 'road_block',
    12: 'car',
    13: 'bicycle',
    14: 'person',
    15: 'bus',
    19: 'traffic_light',
    20: 'motorcycle',
    25: 'boom_barrier',
    28: 'tree_trunk',
    32: 'rider',
    33: 'animal',
    34: 'truck',
    35: 'on_rails',
    36: 'caravan',
    37: 'trailer',
    40: 'rock',
    45: 'pole',
    46: 'traffic_sign',
    47: 'misc_sign',
    49: 'kick_scooter',
    57: 'heavy_machinery',
    58: 'container',
    60: 'barrel',
    63: 'military_vehicle',
}


# ================================================================================
# FUNCIONES DE RUTAS KITTI
# ================================================================================

def get_velodyne_dir(seq: str) -> Path:
    return VELODYNE_ROOT / seq / "velodyne"


def get_labels_dir(seq: str, use_curb: bool = True) -> Path:
    if use_curb:
        curb_dir = CURB_LABELS_ROOT / seq / "labels"
        if curb_dir.exists():
            return curb_dir
    return LABELS_ROOT / seq / "labels"


def get_poses_file(seq: str) -> Path:
    return LABELS_ROOT / seq / "poses.txt"


def get_scan_file(seq: str, scan_id: int) -> Path:
    return get_velodyne_dir(seq) / f"{scan_id:06d}.bin"


def get_label_file(seq: str, scan_id: int, use_curb: bool = True) -> Path:
    if use_curb:
        curb_file = CURB_LABELS_ROOT / seq / "labels" / f"{scan_id:06d}.label"
        if curb_file.exists():
            return curb_file
    return LABELS_ROOT / seq / "labels" / f"{scan_id:06d}.label"


def get_sequence_info(seq: str, use_curb: bool = True) -> dict:
    return {
        'data_dir': VELODYNE_ROOT / seq,
        'label_dir': get_labels_dir(seq, use_curb=use_curb),
        'poses_file': str(get_poses_file(seq)),
    }


# ================================================================================
# FUNCIONES DE RUTAS GOOSE
# ================================================================================

def _get_goose_base(split='val'):
    """Resuelve la ruta base de GOOSE (soporta velodyne/ y lidar/)."""
    if GOOSE_DATA_ROOT is None:
        return None, None
    base = GOOSE_DATA_ROOT
    for vel_name in ['velodyne', 'lidar']:
        vel_base = base / vel_name / split
        lab_base = base / 'labels' / split
        if vel_base.exists():
            return vel_base, lab_base
    return None, None


def get_goose_scenarios(split='val'):
    """Lista escenarios disponibles en GOOSE."""
    vel_base, _ = _get_goose_base(split)
    if vel_base is None:
        return []
    return sorted([d.name for d in vel_base.iterdir() if d.is_dir()])


def get_goose_frames(scenario: str, split='val'):
    """
    Descubre frames emparejados (.bin + .label) de un escenario GOOSE.

    Returns:
        Lista de dicts con 'key', 'bin', 'label' por cada frame
    """
    vel_base, lab_base = _get_goose_base(split)
    if vel_base is None:
        return []

    vel_dir = vel_base / scenario
    lab_dir = lab_base / scenario
    if not vel_dir.exists():
        return []

    bins = {f.stem.split('_vls128')[0]: f for f in sorted(vel_dir.glob('*.bin'))}
    labels = {f.stem.split('_goose')[0]: f for f in sorted(lab_dir.glob('*.label'))} if lab_dir.exists() else {}
    common = sorted(set(bins.keys()) & set(labels.keys())) if labels else sorted(bins.keys())

    frames = []
    for key in common:
        frame = {'key': key, 'bin': bins[key]}
        if key in labels:
            frame['label'] = labels[key]
        frames.append(frame)
    return frames


def load_goose_frame(scenario: str, scan_idx: int = 0, split='val'):
    """
    Carga un frame GOOSE (equivalente a get_scan_file + get_label_file de KITTI).

    Args:
        scenario: nombre del escenario (ej. '2023-05-17_neubiberg_sunny')
        scan_idx: indice del frame dentro del escenario
        split: 'val', 'train' o 'test'

    Returns:
        points: (N, 3) float32
        labels: (N,) uint16 o None si no hay labels
    """
    import numpy as np
    frames = get_goose_frames(scenario, split)
    if not frames:
        raise FileNotFoundError(f"No se encontraron frames GOOSE: scenario={scenario}, split={split}")

    idx = min(scan_idx, len(frames) - 1)
    frame = frames[idx]

    pts = np.fromfile(str(frame['bin']), dtype=np.float32).reshape(-1, 4)[:, :3]
    lbl = None
    if 'label' in frame:
        lbl = np.fromfile(str(frame['label']), dtype=np.uint32) & 0xFFFF
        N = min(len(pts), len(lbl))
        pts, lbl = pts[:N], lbl[:N]

    return pts, lbl
