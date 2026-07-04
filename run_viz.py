#!/usr/bin/env python3
"""
Visualizador unificado del pipeline LiDAR en RViz.

Soporta KITTI, GOOSE y bordillos sintéticos según la configuración.

Topics publicados:
  /pipeline_cloud   — Pipeline completo (verde=ground, rojo=obstáculo, cyan=curb, colores=clusters)
  /gt_cloud         — Ground truth por clase (colores SemanticKITTI)
  /curb_gt_cloud    — Bordillos GT: cyan=detectado, magenta=perdido

Colores:
  Verde:    suelo (ground)
  Rojo:     obstáculo
  Amarillo: pared rechazada (Stage 1)
  Cyan:     bordillo detectado (Stage 2)
  Colores:  clusters DBSCAN (Stage 3)
  Gris:     ruido DBSCAN

Uso:
  # KITTI
  python3 run_viz.py --config config/kitti.yaml --seq 00 --scan 0
  python3 run_viz.py --config config/kitti.yaml --seq 00 --scan 0 --curb

  # GOOSE
  python3 run_viz.py --config config/goose.yaml --goose_dir goose_sample --curb

  # Bordillos sintéticos
  python3 run_viz.py --config config/kitti.yaml --seq 00 --scan 0 --curb --synthetic_height 0.20
"""

import numpy as np
import argparse
import sys
import os
import struct
import subprocess
from pathlib import Path

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point as RosPoint

from lidar_pipeline_suite import LidarPipelineSuite
# Las OBBs se generan con pipe.stage4_extract_obbs() del pipeline
from pipeline_params import load_config


# ========================================
# FILTROS POST-STAGE 2 (opcionales)
# ========================================

def filter_curb_min_range(pts: np.ndarray, curb_mask: np.ndarray,
                          min_range: float = 3.0) -> np.ndarray:
    """
    Descarta candidatos curb a distancia XY < min_range del sensor.
    Elimina los arcos espurios del campo cercano causados por la resolución angular
    fina de los anillos sobre suelo y por la indeterminación de ring_id en clouds
    motion-compensated (KITTI).
    """
    if curb_mask.sum() == 0:
        return curb_mask.copy()
    r_xy = np.sqrt(pts[:, 0] ** 2 + pts[:, 1] ** 2)
    out = curb_mask.copy()
    out[r_xy < min_range] = False
    return out


# ========================================
# COLORES
# ========================================

def rgb_to_float(r, g, b):
    return struct.unpack('f', struct.pack('I', (int(r) << 16) | (int(g) << 8) | int(b)))[0]

COLOR_GROUND    = rgb_to_float(150, 150, 150)
COLOR_OBSTACLE  = rgb_to_float(230, 50, 50)
COLOR_WALL      = rgb_to_float(230, 200, 50)
COLOR_CURB      = rgb_to_float(0, 230, 230)
COLOR_CURB_MISS = rgb_to_float(230, 0, 230)
COLOR_CURB_TP   = rgb_to_float(0, 255, 0)
COLOR_SYNTH_GT  = rgb_to_float(255, 255, 0)
COLOR_UNCERTAIN = rgb_to_float(150, 150, 150)

# Factor de oscurecido del palette de clusters (0-1): mas bajo = mas oscuro,
# para que los clusters resalten sobre fondo blanco en las capturas.
_CLUSTER_DARKEN = 0.55
CLUSTER_COLORS = [
    rgb_to_float(int(r * _CLUSTER_DARKEN), int(g * _CLUSTER_DARKEN), int(b * _CLUSTER_DARKEN))
    for (r, g, b) in [
        (230, 25, 75),  (60, 180, 75),  (255, 225, 25),
        (0, 130, 200),  (245, 130, 48), (145, 30, 180),
        (70, 240, 240), (240, 50, 230), (210, 245, 60),
        (250, 190, 212),(0, 128, 128),  (220, 190, 255),
    ]
]

# === Colores GT por clase semántica ===
# SemanticKITTI (incluye 3 = curb)
GT_COLORS_KITTI = {
    # Vehículos — azules
    10: rgb_to_float(0, 0, 230),     # car
    11: rgb_to_float(0, 100, 230),   # bicycle
    13: rgb_to_float(0, 130, 200),   # bus
    15: rgb_to_float(0, 60, 180),    # motorcycle
    16: rgb_to_float(0, 80, 100),    # on-rails
    18: rgb_to_float(0, 0, 150),     # truck
    20: rgb_to_float(0, 30, 100),    # other-vehicle
    # Personas — rojos/naranjas
    30: rgb_to_float(255, 30, 30),   # person
    31: rgb_to_float(255, 120, 0),   # bicyclist
    32: rgb_to_float(255, 80, 40),   # motorcyclist
    # Ground — magenta/rosa
    40: rgb_to_float(255, 0, 255),   # road
    44: rgb_to_float(230, 100, 230), # parking
    48: rgb_to_float(180, 50, 180),  # sidewalk
    49: rgb_to_float(160, 30, 160),  # other-ground
    60: rgb_to_float(150, 50, 200),  # lane-marking
    72: rgb_to_float(170, 100, 100), # terrain
    # Estructuras — amarillos/marrones
    50: rgb_to_float(255, 255, 50),  # building
    51: rgb_to_float(220, 200, 100), # fence
    # Vegetación — verdes
    70: rgb_to_float(0, 175, 0),     # vegetation
    71: rgb_to_float(135, 100, 50),  # trunk
    # Postes — cyan
    80: rgb_to_float(0, 255, 200),   # pole
    81: rgb_to_float(0, 200, 255),   # traffic-sign
    # Curb (3D-Curb dataset)
    3:  rgb_to_float(0, 255, 255),   # curb (cyan brillante)
    # Moving — más saturados
    252: rgb_to_float(0, 0, 255),    # moving-car
    253: rgb_to_float(255, 0, 100),  # moving-bicyclist
    254: rgb_to_float(255, 0, 0),    # moving-person
    255: rgb_to_float(255, 50, 100), # moving-motorcyclist
    256: rgb_to_float(0, 50, 200),   # moving-on-rails
    257: rgb_to_float(0, 100, 255),  # moving-bus
    258: rgb_to_float(0, 0, 100),    # moving-truck
    259: rgb_to_float(0, 30, 80),    # moving-other-veh
}

# GOOSE (64 clases) — colores aproximados por categoría
GT_COLORS_GOOSE = {
    # Vegetación — verdes
    16: rgb_to_float(0, 100, 0),     # forest
    17: rgb_to_float(50, 150, 50),   # bush
    18: rgb_to_float(80, 130, 80),   # moss
    27: rgb_to_float(0, 175, 0),     # tree_crown
    28: rgb_to_float(135, 100, 50),  # tree_trunk
    30: rgb_to_float(100, 200, 100), # crops
    50: rgb_to_float(180, 230, 100), # low_grass
    51: rgb_to_float(150, 200, 80),  # high_grass
    52: rgb_to_float(100, 180, 100), # scenery_vegetation
    59: rgb_to_float(60, 140, 60),   # hedge
    62: rgb_to_float(120, 80, 40),   # tree_root
    # Terreno — marrones/grises
    2:  rgb_to_float(255, 255, 255), # snow
    3:  rgb_to_float(120, 120, 120), # cobble
    23: rgb_to_float(80, 80, 80),    # asphalt
    24: rgb_to_float(160, 140, 100), # gravel
    31: rgb_to_float(140, 90, 40),   # soil
    # Estructuras — amarillos
    11: rgb_to_float(255, 220, 50),  # building
    38: rgb_to_float(220, 180, 50),  # building (variant?)
    39: rgb_to_float(200, 160, 80),  # wall
    41: rgb_to_float(255, 200, 100), # fence
    42: rgb_to_float(200, 200, 100), # guard_rail
    43: rgb_to_float(180, 180, 100), # bridge
    44: rgb_to_float(150, 150, 150), # tunnel
    # Vehículos — azules
    12: rgb_to_float(0, 100, 230),   # bus
    14: rgb_to_float(0, 80, 200),    # caravan
    15: rgb_to_float(0, 60, 200),    # bus (variant)
    20: rgb_to_float(0, 130, 255),   # motorcycle
    32: rgb_to_float(50, 130, 200),  # rider
    34: rgb_to_float(0, 0, 200),     # truck
    35: rgb_to_float(0, 50, 150),    # on_rails
    36: rgb_to_float(20, 50, 100),   # caravan
    37: rgb_to_float(40, 80, 120),   # trailer
    63: rgb_to_float(60, 60, 60),    # military_vehicle
    # Postes / señales — cyan/violeta
    1:  rgb_to_float(255, 255, 0),   # traffic_cone
    6:  rgb_to_float(0, 255, 200),   # street_light
    19: rgb_to_float(0, 200, 255),   # traffic_light
    25: rgb_to_float(150, 100, 200), # boom_barrier
    45: rgb_to_float(0, 230, 230),   # pole
    46: rgb_to_float(180, 230, 50),  # traffic_sign
    47: rgb_to_float(200, 230, 80),  # misc_sign
    48: rgb_to_float(255, 100, 100), # barrier_tape
    # Personas — rojos
    8:  rgb_to_float(0, 0, 0),       # ego_vehicle
    33: rgb_to_float(255, 0, 100),   # animal
    # Bordillos — magenta
    21: rgb_to_float(180, 50, 180),  # sidewalk
    22: rgb_to_float(255, 0, 255),   # curb
    # Otros
    4:  rgb_to_float(255, 50, 50),   # obstacle
    40: rgb_to_float(120, 80, 40),   # rock
    57: rgb_to_float(100, 100, 100), # heavy_machinery
    58: rgb_to_float(80, 80, 100),   # container
    60: rgb_to_float(200, 100, 50),  # barrel
}


# ========================================
# CARGA DE DATOS
# ========================================

def load_kitti(seq, scan_id):
    """Carga un frame KITTI (.bin + .label)."""
    from data_paths import get_scan_file, get_label_file
    pts = np.fromfile(str(get_scan_file(seq, scan_id)), dtype=np.float32).reshape(-1, 4)[:, :3]
    lf = get_label_file(seq, scan_id, use_curb=True)
    lbl = np.fromfile(str(lf), dtype=np.uint32) & 0xFFFF if lf.exists() else None
    return pts, lbl


def load_goose(scenario=None, scan_idx=0, split='val'):
    """Carga un frame GOOSE usando data_paths (mismo sistema que KITTI)."""
    from data_paths import load_goose_frame, get_goose_scenarios
    if scenario is None:
        scenarios = get_goose_scenarios(split)
        if not scenarios:
            raise FileNotFoundError("No se encontraron escenarios GOOSE. Configura GOOSE_DATA_ROOT.")
        scenario = scenarios[0]
    return load_goose_frame(scenario, scan_idx, split)


# ========================================
# NODO ROS 2
# ========================================

class VizNode(Node):
    def __init__(self, args):
        super().__init__('pipeline_viz')
        self.args = args

        # Topics (activar/desactivar ground independientemente en RViz)
        self.pub_ground = self.create_publisher(PointCloud2, '/ground_cloud', 10)    # suelo (verde)
        self.pub_stage1 = self.create_publisher(PointCloud2, '/stage1_cloud', 10)    # obs + walls (rojo/amarillo)
        self.pub_stage2 = self.create_publisher(PointCloud2, '/stage2_cloud', 10)    # obs + walls + curb (+ cyan)
        self.pub_pipeline = self.create_publisher(PointCloud2, '/pipeline_cloud', 10) # clusters DBSCAN
        self.pub_curb_gt = self.create_publisher(PointCloud2, '/curb_gt_cloud', 10)  # GT bordillos
        self.pub_gt = self.create_publisher(PointCloud2, '/gt_cloud', 10)            # GT por clase
        self.pub_obb = self.create_publisher(MarkerArray, '/obb_markers', 10)         # OBBs de clusters

        # Topics nuevos: vistas separadas por etapa (1 vista = 1 topic)
        # Recomendados para capturas individuales en RViz, cada uno se activa/desactiva por separado.
        self.pub_raw_patchwork = self.create_publisher(PointCloud2, '/raw_patchwork_cloud', 10)  # ground verde + nonground rojo ANTES de WR
        self.pub_wr_recovered = self.create_publisher(PointCloud2, '/wr_recovered_cloud', 10)    # solo paredes rescatadas (amarillo)
        self.pub_curb_only = self.create_publisher(PointCloud2, '/curb_only_cloud', 10)          # solo bordillos (cyan)
        self.pub_clusters_only = self.create_publisher(PointCloud2, '/clusters_only_cloud', 10)  # solo clusters (cada uno un color)

        self.timer = self.create_timer(1.0, self.run)
        self.done = False
        self._msgs = {}

    def make_cloud(self, points, rgb):
        N = len(points)
        msg = PointCloud2()
        msg.header.frame_id = 'map'
        msg.header.stamp.sec = 0
        msg.header.stamp.nanosec = 0
        msg.height = 1
        msg.width = N
        msg.fields = [
            PointField(name='x', offset=0, datatype=7, count=1),
            PointField(name='y', offset=4, datatype=7, count=1),
            PointField(name='z', offset=8, datatype=7, count=1),
            PointField(name='rgb', offset=12, datatype=7, count=1),
        ]
        msg.is_bigendian = False
        msg.point_step = 16
        msg.row_step = 16 * N
        msg.is_dense = True
        data = np.zeros(N, dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('rgb', '<f4')])
        data['x'] = points[:, 0]
        data['y'] = points[:, 1]
        data['z'] = points[:, 2]
        data['rgb'] = rgb
        msg.data = data.tobytes()
        return msg

    def colorize_pipeline(self, pts, result):
        """Colorea según resultado del pipeline completo."""
        N = len(pts)
        rgb = np.full(N, COLOR_GROUND, dtype=np.float32)

        # Clusters (si DBSCAN activo)
        cluster_labels = result.get('cluster_labels', np.full(N, -1))
        obs_mask = result['obs_mask']

        # Obstáculos sin cluster → gris
        noise = obs_mask & (cluster_labels == -1)
        rgb[noise] = COLOR_UNCERTAIN

        # Clusters con colores
        valid = cluster_labels[cluster_labels >= 0]
        if len(valid) > 0:
            for cid in np.unique(valid):
                rgb[cluster_labels == cid] = CLUSTER_COLORS[int(cid) % len(CLUSTER_COLORS)]

        # Paredes en amarillo (sobre los clusters)
        walls = result.get('rejected_walls', np.array([]))
        if len(walls) > 0:
            wall_valid = walls[walls < N]
            rgb[wall_valid] = COLOR_WALL

        # Bordillos en cyan (sobre todo)
        curb = result.get('curb_mask', np.zeros(N, dtype=bool))
        if np.any(curb):
            rgb[curb] = COLOR_CURB

        return rgb

    def colorize_curb_gt(self, pts, lbl, obs_mask, curb_label_id):
        """Colorea bordillos GT: cyan=detectado, magenta=perdido."""
        gt_curb = lbl == curb_label_id
        if not np.any(gt_curb):
            return None, None

        curb_pts = pts[gt_curb]
        detected = obs_mask[gt_curb]
        rgb = np.full(len(curb_pts), COLOR_CURB_MISS, dtype=np.float32)
        rgb[detected] = COLOR_CURB

        n_det = int(detected.sum())
        n_tot = len(curb_pts)
        return curb_pts, rgb, n_det, n_tot

    def run(self):
        if self.done:
            return
        self.done = True
        self.timer.cancel()

        args = self.args

        # --- Cargar datos (detecta GOOSE/KITTI por nombre del config) ---
        is_goose = 'goose' in args.config.lower()
        if is_goose:
            self.get_logger().info(f'Cargando GOOSE: scenario={args.scenario} split={args.split} scan={args.scan}')
            pts, lbl = load_goose(args.scenario, args.scan, args.split)
            curb_label_id = 22
        else:
            self.get_logger().info(f'Cargando KITTI: seq {args.seq}, scan {args.scan}')
            pts, lbl = load_kitti(args.seq, args.scan)
            curb_label_id = 3

        # --- Bordillos sintéticos ---
        if args.synthetic_height > 0 and lbl is not None:
            curb_zone = lbl == curb_label_id
            pts = pts.copy()
            pts[curb_zone, 2] += args.synthetic_height
            self.get_logger().info(f'  Bordillo sintético: +{args.synthetic_height*100:.0f}cm en {curb_zone.sum()} puntos')

        N = len(pts)
        self.get_logger().info(f'  {N} puntos')

        # --- Cargar config y ejecutar pipeline ---
        cfg = load_config(args.config, curb=args.curb, verbose=False)
        pipe = LidarPipelineSuite(cfg)
        result = pipe.stage3_complete(pts)
        result_s2 = pipe.last_stage2_result

        # --- Filtro opcional post-Stage 2 ---
        if args.filter_curb_near and 'curb_mask' in result_s2:
            curb_original = result_s2['curb_mask'].copy()
            curb_mask = curb_original.copy()

            n0 = int(curb_mask.sum())
            curb_mask = filter_curb_min_range(pts, curb_mask, min_range=args.curb_min_range)
            n1 = int(curb_mask.sum())
            self.get_logger().info(
                f'  [filter near r<{args.curb_min_range}m] '
                f'curb: {n0} → {n1} pts  ({n0 - n1} descartados, '
                f'{100.0 * (n0 - n1) / max(1, n0):.1f}%)')

            result_s2['curb_mask'] = curb_mask
            if 'curb_mask' in result:
                result['curb_mask'] = curb_mask

            # Propagar la limpieza a la vista de clusters: los puntos que originalmente eran
            # candidatos curb pero los filtros han descartado son FPs estructurales (arcos del
            # campo cercano, vegetación), no obstáculos reales. Los marcamos como ruido para
            # que NO aparezcan en /clusters_only_cloud.
            dropped = curb_original & ~curb_mask
            n_dropped = int(dropped.sum())
            if n_dropped > 0 and 'cluster_labels' in result:
                cl = result['cluster_labels'].copy()
                cl[dropped] = -1
                result['cluster_labels'] = cl
                self.get_logger().info(
                    f'  [viz cleanup] {n_dropped} puntos descartados también '
                    f'eliminados de cluster_labels (no aparecerán en /clusters_only_cloud)')

        # --- Ground: suelo en verde (topic separado, activar/desactivar en RViz) ---
        ground_idx = result_s2['ground_indices']
        rgb_ground = np.full(len(ground_idx), COLOR_GROUND, dtype=np.float32)
        self._msgs['ground'] = self.make_cloud(pts[ground_idx], rgb_ground)

        # =====================================================================
        # VISTAS SEPARADAS POR ETAPA (1 vista = 1 topic, para capturas RViz)
        # =====================================================================
        nonground = result_s2['nonground_indices']
        rejected_walls = result_s2.get('rejected_walls', np.array([], dtype=int))

        # Vista 1 — Patchwork RAW (antes de WR): verde suelo + rojo no-suelo
        # Reconstruimos invirtiendo el WR: las paredes rescatadas estaban en ground original.
        ground_raw = np.zeros(N, dtype=bool)
        ground_raw[ground_idx] = True
        if len(rejected_walls) > 0:
            ground_raw[rejected_walls] = True   # paredes estaban en ground antes de WR
        nonground_raw = np.zeros(N, dtype=bool)
        nonground_raw[nonground] = True
        if len(rejected_walls) > 0:
            nonground_raw[rejected_walls] = False  # paredes NO estaban en nonground antes de WR
        rgb_raw = np.full(N, COLOR_GROUND, dtype=np.float32)
        rgb_raw[nonground_raw] = COLOR_OBSTACLE
        all_raw = ground_raw | nonground_raw
        self._msgs['raw_patchwork'] = self.make_cloud(pts[all_raw], rgb_raw[all_raw])

        # Vista 2 — WR recovered: solo puntos rescatados por WR (amarillo, overlay)
        if len(rejected_walls) > 0:
            rgb_wr = np.full(len(rejected_walls), COLOR_WALL, dtype=np.float32)
            self._msgs['wr_recovered'] = self.make_cloud(pts[rejected_walls], rgb_wr)

        # Vista 3 — Curb only: solo bordillos detectados (cyan)
        curb_mask = result_s2.get('curb_mask', np.zeros(N, dtype=bool))
        if np.any(curb_mask):
            rgb_curb = np.full(int(curb_mask.sum()), COLOR_CURB, dtype=np.float32)
            self._msgs['curb_only'] = self.make_cloud(pts[curb_mask], rgb_curb)

        # --- Stage 1: solo obstáculos + paredes (sin ground) ---
        nonground = result_s2['nonground_indices']
        rgb_s1 = np.full(N, COLOR_OBSTACLE, dtype=np.float32)
        walls = result_s2.get('rejected_walls', np.array([]))
        if len(walls) > 0:
            rgb_s1[walls[walls < N]] = COLOR_WALL
        obs_s1 = np.zeros(N, dtype=bool)
        obs_s1[nonground] = True
        self._msgs['stage1'] = self.make_cloud(pts[obs_s1], rgb_s1[obs_s1])

        # --- Stage 2: obstáculos + paredes + bordillos (sin ground) ---
        rgb_s2 = rgb_s1.copy()
        curb = result_s2.get('curb_mask', np.zeros(N, dtype=bool))
        if np.any(curb):
            rgb_s2[curb] = COLOR_CURB
        obs_s2 = obs_s1 | curb
        self._msgs['stage2'] = self.make_cloud(pts[obs_s2], rgb_s2[obs_s2])

        # --- Stage 3 (pipeline): clusters coloreados (sin ground) ---
        rgb_pipeline = self.colorize_pipeline(pts, result)
        obs_s3 = result['obs_mask']
        self._msgs['pipeline'] = self.make_cloud(pts[obs_s3], rgb_pipeline[obs_s3])

        # Vista 4 — Clusters only: solo puntos en clusters, cada uno color distinto
        # (sin ground, sin walls, sin curb). Para captura limpia de Stage 3.
        cl_labels = result.get('cluster_labels', np.full(N, -1))
        in_cluster = cl_labels >= 0
        if np.any(in_cluster):
            cluster_pts = pts[in_cluster]
            cluster_ids = cl_labels[in_cluster]
            rgb_clusters = np.array([CLUSTER_COLORS[int(cid) % len(CLUSTER_COLORS)]
                                     for cid in cluster_ids], dtype=np.float32)
            self._msgs['clusters_only'] = self.make_cloud(cluster_pts, rgb_clusters)

        # --- Stage 4: OBBs de clusters (MarkerArray) ---
        cluster_labels = result.get('cluster_labels')
        if cluster_labels is not None:
            obbs = pipe.stage4_extract_obbs(pts, result)
            self._msgs['obb'] = self._build_obb_markers(obbs)
            self.get_logger().info(f'  OBBs generados: {len(obbs)}')

        # Métricas
        n_obs = int(result['obs_mask'].sum())
        n_curb = int(result.get('curb_mask', np.zeros(N, dtype=bool)).sum())
        n_clusters = result.get('n_clusters', 0)
        self.get_logger().info(f'  Obstáculos: {n_obs} | Curb det: {n_curb} | Clusters: {n_clusters}')

        # Curb GT
        if lbl is not None:
            curb_result = self.colorize_curb_gt(pts, lbl, result['obs_mask'], curb_label_id)
            if curb_result and curb_result[0] is not None:
                curb_pts, curb_rgb, n_det, n_tot = curb_result
                self._msgs['curb_gt'] = self.make_cloud(curb_pts, curb_rgb)
                self.get_logger().info(f'  Curb GT: {n_det}/{n_tot} detectados ({100*n_det/n_tot:.1f}%)')

        # GT por clase semántica (todos los puntos coloreados)
        if lbl is not None:
            is_goose = 'goose' in args.config.lower()
            gt_colors = GT_COLORS_GOOSE if is_goose else GT_COLORS_KITTI
            gt_pts, gt_rgb = self._colorize_gt(pts, lbl, gt_colors)
            if len(gt_pts) > 0:
                self._msgs['gt'] = self.make_cloud(gt_pts, gt_rgb)
                self.get_logger().info(f'  GT cloud: {len(gt_pts)} puntos coloreados')

        self.get_logger().info(
            'Publicando. Topics nuevos (1 vista por etapa): /raw_patchwork_cloud, '
            '/wr_recovered_cloud, /curb_only_cloud, /clusters_only_cloud, /obb_markers')

        # Publicar y re-publicar periódicamente
        self._publish_all()
        self.republish_timer = self.create_timer(2.0, self._publish_all)

    def _publish_all(self):
        if 'ground' in self._msgs:
            self.pub_ground.publish(self._msgs['ground'])
        if 'stage1' in self._msgs:
            self.pub_stage1.publish(self._msgs['stage1'])
        if 'stage2' in self._msgs:
            self.pub_stage2.publish(self._msgs['stage2'])
        if 'pipeline' in self._msgs:
            self.pub_pipeline.publish(self._msgs['pipeline'])
        if 'curb_gt' in self._msgs:
            self.pub_curb_gt.publish(self._msgs['curb_gt'])
        if 'gt' in self._msgs:
            self.pub_gt.publish(self._msgs['gt'])
        if 'obb' in self._msgs:
            self.pub_obb.publish(self._msgs['obb'])
        # Vistas separadas por etapa
        if 'raw_patchwork' in self._msgs:
            self.pub_raw_patchwork.publish(self._msgs['raw_patchwork'])
        if 'wr_recovered' in self._msgs:
            self.pub_wr_recovered.publish(self._msgs['wr_recovered'])
        if 'curb_only' in self._msgs:
            self.pub_curb_only.publish(self._msgs['curb_only'])
        if 'clusters_only' in self._msgs:
            self.pub_clusters_only.publish(self._msgs['clusters_only'])

    def _colorize_gt(self, points, labels, color_map):
        """
        Colorea los puntos según su etiqueta semántica.
        Solo devuelve puntos cuya etiqueta está en color_map.
        """
        N = min(len(points), len(labels))
        rgb = np.full(N, COLOR_UNCERTAIN, dtype=np.float32)
        valid = np.zeros(N, dtype=bool)
        for label_id, color in color_map.items():
            mask = labels[:N] == label_id
            rgb[mask] = color
            valid |= mask
        return points[:N][valid], rgb[valid]

    def _classify_obb(self, obb):
        """
        Clasifica un OBB en una categoría visual según su geometría.

        Returns:
            (categoria, color_rgba, line_width)
        """
        dx, dy, dz = obb['size']
        volume = dx * dy * dz
        max_dim = max(dx, dy, dz)
        min_dim = min(dx, dy, dz)
        max_xy = max(dx, dy)

        # Pared / edificio: muy grande en alguna dimensión XY
        if max_xy >= 8.0 or volume >= 60.0:
            return ('wall', ColorRGBA(r=0.6, g=0.6, b=0.6, a=0.6), 0.04)

        # Vegetación grande: alta y volumétrica (no plana)
        if dz >= 3.0 and volume >= 8.0:
            return ('vegetation', ColorRGBA(r=0.2, g=0.6, b=0.2, a=0.7), 0.05)

        # Vehículo: dimensiones típicas de coche/camión
        if (3.0 <= max_xy <= 7.0 and 1.0 <= dz <= 4.0
                and 4.0 <= volume <= 50.0):
            return ('vehicle', ColorRGBA(r=0.2, g=0.5, b=1.0, a=0.95), 0.06)

        # Persona / poste: alto y delgado
        if dz >= 1.0 and max(dx, dy) <= 1.0 and volume <= 3.0:
            return ('person_pole', ColorRGBA(r=1.0, g=0.9, b=0.0, a=0.95), 0.05)

        # Pequeño (señales, objetos menores)
        if volume <= 0.5 and max_dim <= 1.5:
            return ('small', ColorRGBA(r=1.0, g=0.5, b=0.0, a=0.9), 0.04)

        # Mediano (no clasificado)
        return ('other', ColorRGBA(r=1.0, g=1.0, b=1.0, a=0.7), 0.04)

    def _build_obb_markers(self, obbs):
        """Construye un MarkerArray con los OBBs coloreados por categoría."""
        marker_array = MarkerArray()

        # Marker DELETEALL para limpiar los anteriores
        clear = Marker()
        clear.header.frame_id = 'map'
        clear.header.stamp = self.get_clock().now().to_msg()
        clear.action = Marker.DELETEALL
        marker_array.markers.append(clear)

        # ---- Esfera marcando la posicion del LiDAR/vehiculo ----
        # El origen del frame es el centro del sensor; los puntos del cloud
        # estan en este frame.
        sensor = Marker()
        sensor.header.frame_id = 'map'
        sensor.header.stamp = self.get_clock().now().to_msg()
        sensor.ns = 'sensor_position'
        sensor.id = 0
        sensor.type = Marker.SPHERE
        sensor.action = Marker.ADD
        sensor.pose.position.x = 0.0
        sensor.pose.position.y = 0.0
        sensor.pose.position.z = 0.0
        sensor.pose.orientation.w = 1.0
        sensor.scale.x = 0.8  # diametro en m
        sensor.scale.y = 0.8
        sensor.scale.z = 0.8
        sensor.color = ColorRGBA(r=0.1, g=0.3, b=1.0, a=0.9)  # azul intenso
        marker_array.markers.append(sensor)

        # ---- Zona muerta del sensor (r < curb_min_range) ----
        # Disco plano semitransparente que marca la region donde el
        # detector inter-anillo exhibe falsos positivos por geometria
        # oblicua del primer ring y residuales de motion compensation.
        DEAD_ZONE_RADIUS = 5.0  # m (curb_min_range)
        deadzone = Marker()
        deadzone.header.frame_id = 'map'
        deadzone.header.stamp = self.get_clock().now().to_msg()
        deadzone.ns = 'dead_zone'
        deadzone.id = 0
        deadzone.type = Marker.CYLINDER
        deadzone.action = Marker.ADD
        deadzone.pose.position.x = 0.0
        deadzone.pose.position.y = 0.0
        # Apenas sobre el suelo (z=-1.5 m aprox, ajustable segun altura sensor)
        deadzone.pose.position.z = -1.5
        deadzone.pose.orientation.w = 1.0
        deadzone.scale.x = 2.0 * DEAD_ZONE_RADIUS  # diametro
        deadzone.scale.y = 2.0 * DEAD_ZONE_RADIUS
        deadzone.scale.z = 0.05  # plano (5 cm de grosor)
        deadzone.color = ColorRGBA(r=1.0, g=0.5, b=0.0, a=0.20)  # naranja transparente
        marker_array.markers.append(deadzone)

        # ---- Borde del disco (linea naranja mas opaca) ----
        # Da contorno visible al disco para que destaque
        deadzone_edge = Marker()
        deadzone_edge.header.frame_id = 'map'
        deadzone_edge.header.stamp = self.get_clock().now().to_msg()
        deadzone_edge.ns = 'dead_zone'
        deadzone_edge.id = 1
        deadzone_edge.type = Marker.LINE_STRIP
        deadzone_edge.action = Marker.ADD
        deadzone_edge.pose.orientation.w = 1.0
        deadzone_edge.scale.x = 0.10  # grosor linea
        deadzone_edge.color = ColorRGBA(r=1.0, g=0.5, b=0.0, a=0.85)
        # Genera el contorno como poligono de 64 segmentos
        import math
        edge_z = -1.45
        for k in range(65):  # 64 segmentos + cierre
            ang = 2.0 * math.pi * k / 64
            p = RosPoint()
            p.x = DEAD_ZONE_RADIUS * math.cos(ang)
            p.y = DEAD_ZONE_RADIUS * math.sin(ang)
            p.z = edge_z
            deadzone_edge.points.append(p)
        marker_array.markers.append(deadzone_edge)

        # Aristas del cubo (8 esquinas → 12 aristas)
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),  # cara superior
            (4, 5), (5, 6), (6, 7), (7, 4),  # cara inferior
            (0, 4), (1, 5), (2, 6), (3, 7),  # verticales
        ]

        # Conteo por categoría para el log
        counts = {}

        for i, obb in enumerate(obbs):
            dx, dy, dz = obb['size']
            volume = dx * dy * dz
            # Descartar solo ruido extremo
            if volume < 0.01:
                continue

            category, color, line_width = self._classify_obb(obb)
            counts[category] = counts.get(category, 0) + 1

            corners = obb['corners']

            m = Marker()
            m.header.frame_id = 'map'
            m.header.stamp = self.get_clock().now().to_msg()
            m.ns = category
            m.id = i
            m.type = Marker.LINE_LIST
            m.action = Marker.ADD
            m.scale.x = line_width
            m.color = ColorRGBA(r=1.0, g=0.0, b=0.0, a=0.95)  # todas las OBB en rojo
            m.pose.orientation.w = 1.0

            for a, b in edges:
                pa = RosPoint(
                    x=float(corners[a, 0]),
                    y=float(corners[a, 1]),
                    z=float(corners[a, 2])
                )
                pb = RosPoint(
                    x=float(corners[b, 0]),
                    y=float(corners[b, 1]),
                    z=float(corners[b, 2])
                )
                m.points.append(pa)
                m.points.append(pb)

            marker_array.markers.append(m)

        # Log del desglose
        if counts:
            summary = ', '.join(f'{k}={v}' for k, v in sorted(counts.items()))
            self.get_logger().info(f'  OBB por categoría: {summary}')

        return marker_array


def main():
    parser = argparse.ArgumentParser(description='Visualizador unificado del pipeline LiDAR')

    # Config
    parser.add_argument('--config', type=str, required=True, help='Ruta al YAML de configuración')

    # Datos KITTI
    parser.add_argument('--seq', type=str, default='00', help='Secuencia KITTI')
    parser.add_argument('--scan', type=int, default=0, help='Frame a visualizar')

    # Datos GOOSE (se detecta automaticamente si --config contiene 'goose')
    parser.add_argument('--scenario', type=str, default=None,
                        help='Escenario GOOSE (ej. 2023-05-17_neubiberg_sunny). Default: primero')
    parser.add_argument('--split', type=str, default='val', choices=['val', 'train', 'test'],
                        help='Split de GOOSE (default: val)')

    # Pipeline
    parser.add_argument('--curb', action='store_true', help='Activar detección de bordillos')

    # Bordillos sintéticos
    parser.add_argument('--synthetic_height', type=float, default=0.0,
                        help='Altura de bordillo sintético a inyectar (m), ej. 0.20')

    # Filtro opcional aplicado tras Stage 2
    parser.add_argument('--filter_curb_near', action='store_true',
                        help='Descartar candidatos curb a distancia < curb_min_range del sensor. '
                             'Elimina los arcos espurios del campo cercano por motion-compensation.')
    parser.add_argument('--curb_min_range', type=float, default=3.0,
                        help='Radio XY mínimo para aceptar candidatos curb (default 3.0m)')


    # RViz
    parser.add_argument('--no_rviz', action='store_true', help='No lanzar RViz automáticamente')

    rclpy.init()
    clean_args = [a for a in sys.argv[1:] if not a.startswith('--ros-args')]
    args = parser.parse_args(clean_args)

    # Lanzar RViz
    rviz_proc = None
    if not args.no_rviz:
        rviz_file = Path(os.path.dirname(os.path.abspath(__file__))) / 'viz.rviz'
        if rviz_file.exists():
            rviz_proc = subprocess.Popen(['rviz2', '-d', str(rviz_file)],
                                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    node = VizNode(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        try:
            rclpy.shutdown()
        except:
            pass
        if rviz_proc:
            rviz_proc.terminate()


if __name__ == '__main__':
    main()
