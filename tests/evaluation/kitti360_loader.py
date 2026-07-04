#!/usr/bin/env python3
"""
kitti360_loader.py
==================
Loader minimalista para KITTI-360 en el formato que usa el pipeline.

Carga:
  - Scans Velodyne raw por frame (x, y, z)
  - Bboxes 3D GT (estáticas y dinámicas) transformadas al frame del velodyne
  - Poses del vehículo (cam0 -> world)
  - Calibración cam0 <-> velodyne

Requiere `kitti360Scripts` instalado o en PYTHONPATH:
    git clone https://github.com/autonomousvision/kitti360Scripts.git
    export PYTHONPATH=$PYTHONPATH:/ruta/a/kitti360Scripts

================================================================================
CONVENCIÓN DE FRAMES (según kitti360scripts/viewer/kitti360Viewer3DRaw.py)
================================================================================
  - poses.txt contiene pose[N] = T_world_pose (transformación pose -> world,
    donde "pose" es un frame ego abstracto, no cam0)
  - calib_cam_to_pose.txt contiene T_pose_cam0['image_00'] (cam0 -> pose)
  - calib_cam_to_velo.txt contiene T_velo_cam0 (cam0 -> velo)
  - Bboxes del XML vienen en world frame

  Cadena de la transformación (siguiendo el viewer oficial):
      T_velo_pose  = T_velo_cam0 @ inv(T_pose_cam0)          (estática)
      T_velo_world(N) = T_velo_pose @ inv(pose[N])
      vertices_velo   = T_velo_world(N) @ vertices_world
"""

import os
import numpy as np
from pathlib import Path

# Shim: kitti360Scripts usa np.int deprecado en NumPy >= 1.20
if not hasattr(np, 'int'):
    np.int = int

# Dataset root (permitir override por env var)
KITTI360_ROOT = Path(os.environ.get(
    'KITTI360_DATASET',
    'path/to/KITTI-360'
)).expanduser()

# kitti360Scripts debe estar disponible
from kitti360scripts.helpers.annotation import Annotation3D
from kitti360scripts.devkits.commons.loadCalibration import (
    loadCalibrationRigid,
    loadCalibrationCameraToPose,
)


# Todas las clases de KITTI-360 con hasInstances=True — tu pipeline es
# class-agnostic y genera OBBs tanto para objetos dinámicos como para
# infraestructura estática (postes, edificios, árboles, señales...).
INSTANCE_LABELS = {
    # Vehículos (8)
    'car', 'truck', 'bus', 'caravan', 'trailer', 'train',
    'motorcycle', 'bicycle',
    # Humanos (2)
    'person', 'rider',
    # Construcción con instancia (3)
    'building', 'garage', 'stop',
    # Objetos estáticos con instancia (8)
    'pole', 'smallpole', 'lamp',
    'traffic light', 'traffic sign',
    'trash bin', 'vending machine', 'box',
}


def load_poses_txt(path: Path) -> dict:
    """
    Lee poses.txt: cada línea es "frame_id m00 m01 ... m23" (3x4 row-major).
    Devuelve dict {frame_id: 4x4 T_world_cam0}.
    """
    poses = {}
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 13:
                continue
            fid = int(parts[0])
            M = np.array(parts[1:13], dtype=np.float64).reshape(3, 4)
            T = np.eye(4)
            T[:3, :] = M
            poses[fid] = T
    return poses


def obb_from_vertices(verts: np.ndarray, name: str) -> dict:
    """
    Construye un OBB en el formato del pipeline a partir de 8 vértices ya en
    el frame del velodyne. Extrae yaw del lado largo de la cara inferior,
    y regenera las 8 esquinas con la misma convención que el pipeline
    (`_compute_obb_corners`) para que `iou_3d_obb_exact` sea consistente.
    """
    # Importación tardía para evitar ciclos
    from lidar_pipeline_suite import LidarPipelineSuite

    center = verts.mean(axis=0)

    # Separar cara inferior (4 puntos con Z más baja)
    order = np.argsort(verts[:, 2])
    bottom = verts[order[:4]]
    top = verts[order[4:]]
    dz = float(top[:, 2].mean() - bottom[:, 2].mean())

    # Ordenar los 4 del fondo en sentido antihorario alrededor del centro XY
    c_xy = bottom[:, :2].mean(axis=0)
    angs = np.arctan2(bottom[:, 1] - c_xy[1], bottom[:, 0] - c_xy[0])
    bottom = bottom[np.argsort(angs)]

    # Aristas consecutivas = dx, dy; yaw = ángulo de la primera
    e1 = bottom[1, :2] - bottom[0, :2]
    e2 = bottom[2, :2] - bottom[1, :2]
    dx = float(np.linalg.norm(e1))
    dy = float(np.linalg.norm(e2))
    yaw = float(np.arctan2(e1[1], e1[0]))

    size = np.array([dx, dy, dz], dtype=np.float64)

    # Regenerar esquinas con la convención del pipeline:
    #   corners[0..3] = cara superior, corners[4..7] = cara inferior
    corners = LidarPipelineSuite._compute_obb_corners(
        center.astype(np.float64), size, yaw
    ).astype(np.float64)

    return {
        'center': center.astype(np.float64),
        'size': size,
        'yaw': yaw,
        'corners': corners,
        'name': name,
    }


class KITTI360Sequence:
    """
    Acceso a una secuencia de KITTI-360: scans, bboxes GT, poses.

    Uso:
        seq = KITTI360Sequence('2013_05_28_drive_0000_sync')
        for fid in seq.available_frames()[::10]:
            pts = seq.get_scan(fid)                  # (N, 3) en velo frame
            gt_bboxes = seq.get_bboxes_velo(fid)     # list[dict]
    """

    def __init__(self, sequence: str = '2013_05_28_drive_0000_sync',
                 root: Path = KITTI360_ROOT):
        self.sequence = sequence
        self.root = Path(root)

        # Velodyne directory
        self.velo_dir = (self.root / 'data_3d_raw' / sequence
                         / 'velodyne_points' / 'data')
        if not self.velo_dir.exists():
            raise FileNotFoundError(f'Velodyne dir no existe: {self.velo_dir}')

        # Poses (pose -> world) — la "pose" es un frame ego abstracto
        poses_path = self.root / 'data_poses' / sequence / 'poses.txt'
        if not poses_path.exists():
            poses_path = self.root / sequence / 'poses.txt'
        self.poses = load_poses_txt(poses_path)

        # Calibración — dos archivos:
        #   calib_cam_to_velo.txt  -> T_velo_cam0 (cam0 -> velo)
        #   calib_cam_to_pose.txt  -> T_pose_cam0['image_00'] (cam0 -> pose)
        calib_dir = self.root / 'calibration'
        self.T_velo_cam0 = loadCalibrationRigid(
            str(calib_dir / 'calib_cam_to_velo.txt'))
        T_pose_cam_dict = loadCalibrationCameraToPose(
            str(calib_dir / 'calib_cam_to_pose.txt'))
        self.T_pose_cam0 = T_pose_cam_dict['image_00']

        # Transformación estática velo <- pose
        self.T_velo_pose = self.T_velo_cam0 @ np.linalg.inv(self.T_pose_cam0)

        # Anotaciones 3D — usar solo train/ (no train_full/, que incluye "stuff"
        # sin semanticId y rompe el parser). Bypass del __init__ con glob.
        xml_path = self.root / 'data_3d_bboxes' / 'train' / f'{sequence}.xml'
        if not xml_path.exists():
            raise FileNotFoundError(f'XML de bboxes no existe: {xml_path}')
        self.ann = Annotation3D.__new__(Annotation3D)
        self.ann.init_instance(str(xml_path))

        # Indexar bboxes: separar estáticas (ts=-1) y dinámicas (ts=frame)
        self.static_bboxes = []     # list of (start, end, bbox)
        self.dynamic_bboxes = {}    # frame_id -> list of bbox
        for globalId, ts_dict in self.ann.objects.items():
            for ts, bb in ts_dict.items():
                if bb.name not in INSTANCE_LABELS:
                    continue
                if ts == -1:
                    self.static_bboxes.append((bb.start_frame, bb.end_frame, bb))
                else:
                    self.dynamic_bboxes.setdefault(ts, []).append(bb)

        print(f'[KITTI360] seq={sequence}  '
              f'static={len(self.static_bboxes)}  '
              f'dynamic_frames={len(self.dynamic_bboxes)}  '
              f'poses={len(self.poses)}')

    # ------------------------------------------------------------------
    # API
    # ------------------------------------------------------------------

    def available_frames(self) -> list:
        """Lista ordenada de frame IDs con scan Velodyne disponible."""
        return sorted(int(p.stem) for p in self.velo_dir.glob('*.bin'))

    def get_scan(self, frame_id: int) -> np.ndarray:
        """Carga el scan Velodyne raw (N, 3) en el frame del velodyne."""
        p = self.velo_dir / f'{frame_id:010d}.bin'
        return np.fromfile(str(p), dtype=np.float32).reshape(-1, 4)[:, :3]

    def get_T_velo_world(self, frame_id: int):
        """
        Devuelve la 4x4 T_velo_world para el frame dado, o None si no hay pose.
        Convención: point_velo = T_velo_world @ point_world.
        Cadena: T_velo_world = T_velo_pose @ inv(pose[N])
        """
        if frame_id not in self.poses:
            return None
        T_world_pose = self.poses[frame_id]
        T_pose_world = np.linalg.inv(T_world_pose)
        return self.T_velo_pose @ T_pose_world

    def get_bboxes_velo(self, frame_id: int) -> list:
        """
        Devuelve lista de OBBs (en formato pipeline) visibles en ese frame,
        ya transformadas al frame del velodyne.
        """
        T_velo_world = self.get_T_velo_world(frame_id)
        if T_velo_world is None:
            return []

        bbs = list(self.dynamic_bboxes.get(frame_id, []))
        for start, end, bb in self.static_bboxes:
            if start <= frame_id <= end:
                bbs.append(bb)

        out = []
        for bb in bbs:
            v_world = np.asarray(bb.vertices)
            if v_world.shape != (8, 3):
                continue
            v_h = np.hstack([v_world, np.ones((8, 1))])
            v_velo = (T_velo_world @ v_h.T).T[:, :3]
            out.append(obb_from_vertices(v_velo, bb.name))
        return out
