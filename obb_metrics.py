#!/usr/bin/env python3
"""
obb_metrics.py
==============
Métricas de evaluación para Oriented Bounding Boxes (OBB).

Este módulo proporciona las herramientas de análisis para comparar las cajas
detectadas (predicciones) contra el ground truth: cálculo de solapamiento
(IoU) en sus distintas variantes, comprobación de contención de puntos y
emparejamiento (matching) predicción ↔ ground truth para derivar TP/FP/FN.

El módulo NO calcula los OBBs (eso lo hace la etapa de extracción de cajas del
pipeline en `lidar_pipeline_suite.py`); solo los evalúa.

================================================================================
CONTENIDO
================================================================================

  1. MÉTRICAS DE IoU
       iou_2d_aabb           IoU 2D entre dos AABB en XY
       iou_3d_obb            IoU 3D aproximada (AABB envolvente × overlap Z)
       iou_3d_obb_exact      IoU 3D exacta con shapely (más precisa, más lenta)
       iou_bev_obb           IoU 2D en vista cenital (BEV) — ignora la dimensión Z.
                             Recomendada cuando el LiDAR solo ve la cara visible
                             del objeto (el benchmark KITTI la usa por este motivo).

  2. CONTAINMENT (punto en caja)
       point_in_obb          Comprueba si un punto 3D está dentro de un OBB

  3. MATCHING PRED ↔ GT
       match_obbs            Matching greedy por IoU 3D
       match_obbs_by_center  Matching por "centro del GT dentro del pred"

================================================================================
CONVENCIÓN DE OBB
================================================================================

Se asume que cada OBB es un dict con la siguiente estructura (la misma que
genera la etapa de extracción de cajas del pipeline):

    center  : (3,)    posición del centro [x, y, z]
    size    : (3,)    dimensiones [dx, dy, dz]
    yaw     : float   rotación alrededor del eje Z (radianes)
    corners : (8, 3)  las 8 esquinas del cubo en coordenadas globales
"""

import numpy as np
from typing import List, Dict


# ================================================================================
# 1. MÉTRICAS DE IoU
# ================================================================================

def iou_2d_aabb(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """
    Calcula la IoU 2D entre dos AABB (Axis-Aligned Bounding Boxes) en XY.

    Args:
        box_a: (4,) [xmin, ymin, xmax, ymax]
        box_b: (4,) [xmin, ymin, xmax, ymax]

    Returns:
        IoU en [0, 1]. 0 si no hay solapamiento.
    """
    x_min = max(box_a[0], box_b[0])
    y_min = max(box_a[1], box_b[1])
    x_max = min(box_a[2], box_b[2])
    y_max = min(box_a[3], box_b[3])

    # Si no hay solapamiento, IoU = 0
    if x_max < x_min or y_max < y_min:
        return 0.0

    inter = (x_max - x_min) * (y_max - y_min)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def iou_3d_obb(obb_a: Dict, obb_b: Dict) -> float:
    """
    IoU 3D aproximada entre dos OBBs.

    Aproxima la intersección 3D como:
        IoU_2D(AABB_xy_a, AABB_xy_b) * (overlap_Z / union_Z)

    Esta aproximación es válida cuando los yaws son similares o cuando se
    usan los AABB envolventes. Para OBBs muy rotados, usa `iou_3d_obb_exact`.

    Args:
        obb_a, obb_b: dicts con 'corners' (8, 3)

    Returns:
        IoU 3D en [0, 1]
    """
    corners_a = obb_a['corners']
    corners_b = obb_b['corners']

    # AABB envolvente en XY
    aabb_a_xy = np.array([
        corners_a[:, 0].min(), corners_a[:, 1].min(),
        corners_a[:, 0].max(), corners_a[:, 1].max(),
    ])
    aabb_b_xy = np.array([
        corners_b[:, 0].min(), corners_b[:, 1].min(),
        corners_b[:, 0].max(), corners_b[:, 1].max(),
    ])

    # IoU 2D en XY
    iou_xy = iou_2d_aabb(aabb_a_xy, aabb_b_xy)
    if iou_xy == 0:
        return 0.0

    # Overlap en Z (intersección / unión)
    z_min_a, z_max_a = corners_a[:, 2].min(), corners_a[:, 2].max()
    z_min_b, z_max_b = corners_b[:, 2].min(), corners_b[:, 2].max()
    z_overlap = max(0.0, min(z_max_a, z_max_b) - max(z_min_a, z_min_b))
    z_union = max(z_max_a, z_max_b) - min(z_min_a, z_min_b)
    iou_z = z_overlap / z_union if z_union > 0 else 0.0

    # Aproximación combinada
    return float(iou_xy * iou_z)


def iou_3d_obb_exact(obb_a: Dict, obb_b: Dict) -> float:
    """
    IoU 3D exacta usando intersección de polígonos rotados en XY × overlap en Z.

    Más precisa que `iou_3d_obb` para OBBs con yaws diferentes, pero requiere
    la librería shapely. Si shapely no está instalado, hace fallback a la
    versión aproximada.

    Args:
        obb_a, obb_b: dicts con 'corners' (8, 3), 'center' (3,) y 'size' (3,)

    Returns:
        IoU 3D en [0, 1]
    """
    try:
        from shapely.geometry import Polygon
    except ImportError:
        return iou_3d_obb(obb_a, obb_b)

    # Polígonos 2D: proyección XY de las 4 esquinas superiores (cara top)
    corners_a = obb_a['corners'][:4, :2]
    corners_b = obb_b['corners'][:4, :2]

    poly_a = Polygon(corners_a)
    poly_b = Polygon(corners_b)
    if not poly_a.is_valid or not poly_b.is_valid:
        return 0.0

    intersection_xy = poly_a.intersection(poly_b).area
    if intersection_xy == 0:
        return 0.0

    # Overlap en Z (intervalos verticales)
    z_min_a = obb_a['center'][2] - obb_a['size'][2] / 2
    z_max_a = obb_a['center'][2] + obb_a['size'][2] / 2
    z_min_b = obb_b['center'][2] - obb_b['size'][2] / 2
    z_max_b = obb_b['center'][2] + obb_b['size'][2] / 2
    z_overlap = max(0.0, min(z_max_a, z_max_b) - max(z_min_a, z_min_b))
    if z_overlap == 0:
        return 0.0

    # Volúmenes y unión
    intersection_3d = intersection_xy * z_overlap
    vol_a = poly_a.area * obb_a['size'][2]
    vol_b = poly_b.area * obb_b['size'][2]
    union_3d = vol_a + vol_b - intersection_3d
    return float(intersection_3d / union_3d) if union_3d > 0 else 0.0


def iou_bev_obb(obb_a: Dict, obb_b: Dict) -> float:
    """
    IoU 2D en Bird-Eye View (BEV) entre dos OBBs.

    Proyecta los OBBs sobre el plano XY (vista cenital) y calcula IoU 2D
    exacta entre los polígonos rotados resultantes. La dimensión Z se ignora.

    Métrica recomendada cuando el sensor LiDAR montado en vehículo solo observa
    la cara visible del objeto: en ese caso el cluster cubre apenas una fracción
    del volumen del GT y la IoU 3D queda estructuralmente acotada, lo que penaliza
    detecciones que en realidad son correctas. Por este motivo el benchmark de
    detección 3D de KITTI reporta AP en BEV.

    Args:
        obb_a, obb_b: dicts con 'corners' (8, 3). Se usan las 4 esquinas
            superiores (mismas que en `iou_3d_obb_exact`).

    Returns:
        IoU 2D BEV en [0, 1]
    """
    try:
        from shapely.geometry import Polygon
    except ImportError:
        # Fallback: IoU sobre AABB envolvente en XY (sobreestimación)
        corners_a = obb_a['corners']
        corners_b = obb_b['corners']
        aabb_a = np.array([corners_a[:, 0].min(), corners_a[:, 1].min(),
                            corners_a[:, 0].max(), corners_a[:, 1].max()])
        aabb_b = np.array([corners_b[:, 0].min(), corners_b[:, 1].min(),
                            corners_b[:, 0].max(), corners_b[:, 1].max()])
        return iou_2d_aabb(aabb_a, aabb_b)

    corners_a = obb_a['corners'][:4, :2]
    corners_b = obb_b['corners'][:4, :2]
    poly_a = Polygon(corners_a)
    poly_b = Polygon(corners_b)
    if not poly_a.is_valid or not poly_b.is_valid:
        return 0.0

    inter = poly_a.intersection(poly_b).area
    if inter == 0:
        return 0.0
    union = poly_a.area + poly_b.area - inter
    return float(inter / union) if union > 0 else 0.0


# ================================================================================
# 2. CONTAINMENT (punto en caja)
# ================================================================================

def point_in_obb(point: np.ndarray, obb: Dict) -> bool:
    """
    Comprueba si un punto 3D está dentro de un OBB.

    Args:
        point: (3,) coordenadas del punto en el marco global
        obb:   dict con 'center', 'size', 'yaw'

    Returns:
        True si el punto está dentro del OBB.
    """
    # 1. Trasladar el punto al marco local del OBB (centro en el origen)
    p = point - obb['center']

    # 2. Rotar -yaw para alinear los ejes locales con los globales
    yaw = obb['yaw']
    cos_y = np.cos(-yaw)
    sin_y = np.sin(-yaw)
    px = p[0] * cos_y - p[1] * sin_y
    py = p[0] * sin_y + p[1] * cos_y
    pz = p[2]

    # 3. Comparar con los extremos del cubo
    dx, dy, dz = obb['size']
    return (abs(px) <= dx / 2 and abs(py) <= dy / 2 and abs(pz) <= dz / 2)


# ================================================================================
# 3. MATCHING PRED ↔ GT
# ================================================================================

def match_obbs_by_center(pred_obbs: List[Dict],
                          gt_obbs: List[Dict],
                          margin: float = 0.5) -> Dict:
    """
    Match pred ↔ GT comprobando si el centro del GT está dentro del pred OBB.

    Es la métrica más laxa: basta con que el centro del objeto GT caiga dentro
    de algún cluster pred (con un margen opcional). Útil cuando los pred OBBs
    son grandes (under-segmented) y los GT son pequeños (postes, troncos).

    Args:
        pred_obbs: lista de OBBs predichos por el pipeline
        gt_obbs:   lista de OBBs ground truth
        margin:    expansión del pred OBB en metros (más permisivo)

    Returns:
        Dict con:
          - tp:      número de GT con match
          - fp:      pred sin match
          - fn:      GT sin match
          - matches: lista de tuplas (pred_idx, gt_idx, iou)
    """
    if len(pred_obbs) == 0:
        return {'tp': 0, 'fp': 0, 'fn': len(gt_obbs), 'matches': []}
    if len(gt_obbs) == 0:
        return {'tp': 0, 'fp': len(pred_obbs), 'fn': 0, 'matches': []}

    matches = []
    pred_used = set()

    # Para cada GT, buscar el primer pred que contenga su centro (greedy)
    for j, gt in enumerate(gt_obbs):
        gt_center = gt['center']
        for i, pred in enumerate(pred_obbs):
            if i in pred_used:
                continue
            # Crear pred OBB expandido con margen
            pred_expanded = {
                'center': pred['center'],
                'size': pred['size'] + 2 * margin,
                'yaw': pred['yaw'],
            }
            if point_in_obb(gt_center, pred_expanded):
                matches.append((i, j, 1.0))
                pred_used.add(i)
                break

    tp = len(matches)
    fn = len(gt_obbs) - tp
    fp = len(pred_obbs) - tp
    return {'tp': tp, 'fp': fp, 'fn': fn, 'matches': matches}


def match_obbs(pred_obbs: List[Dict],
                gt_obbs: List[Dict],
                iou_threshold: float = 0.5,
                exact: bool = False,
                metric: str = '3d') -> Dict:
    """
    Match pred ↔ GT por IoU >= threshold (matching greedy).

    Calcula la matriz de IoU entre todos los pares pred×GT, ordena los pares
    por IoU descendente, y asigna greedily los que superan el umbral. Cada
    pred y cada GT solo pueden emparejarse una vez.

    Args:
        pred_obbs:     lista de OBBs predichos
        gt_obbs:       lista de OBBs ground truth
        iou_threshold: IoU mínima para considerar match (típico: 0.25-0.5)
        exact:         usar `iou_3d_obb_exact` (shapely) en vez de aproximada.
                       Solo aplica si metric='3d'.
        metric:        '3d'  → IoU 3D (volumétrica, penaliza la cara oculta).
                       'bev' → IoU 2D en vista cenital (estilo benchmark KITTI).

    Returns:
        Dict con:
          - tp:      número de GT con match
          - fp:      pred sin match
          - fn:      GT sin match
          - matches: lista de tuplas (pred_idx, gt_idx, iou)
    """
    if metric == 'bev':
        iou_fn = iou_bev_obb
    else:
        iou_fn = iou_3d_obb_exact if exact else iou_3d_obb

    if len(pred_obbs) == 0:
        return {'tp': 0, 'fp': 0, 'fn': len(gt_obbs), 'matches': []}
    if len(gt_obbs) == 0:
        return {'tp': 0, 'fp': len(pred_obbs), 'fn': 0, 'matches': []}

    # 1. Matriz de IoU entre todos los pares
    iou_matrix = np.zeros((len(pred_obbs), len(gt_obbs)), dtype=np.float32)
    for i, pred in enumerate(pred_obbs):
        for j, gt in enumerate(gt_obbs):
            iou_matrix[i, j] = iou_fn(pred, gt)

    # 2. Ordenar pares candidatos por IoU descendente
    pairs = []
    for i in range(len(pred_obbs)):
        for j in range(len(gt_obbs)):
            if iou_matrix[i, j] >= iou_threshold:
                pairs.append((iou_matrix[i, j], i, j))
    pairs.sort(reverse=True)

    # 3. Asignación greedy (cada pred/GT solo se asigna una vez)
    matches = []
    pred_assigned = np.zeros(len(pred_obbs), dtype=bool)
    gt_assigned = np.zeros(len(gt_obbs), dtype=bool)
    for iou, i, j in pairs:
        if not pred_assigned[i] and not gt_assigned[j]:
            pred_assigned[i] = True
            gt_assigned[j] = True
            matches.append((i, j, float(iou)))

    tp = len(matches)
    fp = int((~pred_assigned).sum())
    fn = int((~gt_assigned).sum())
    return {'tp': tp, 'fp': fp, 'fn': fn, 'matches': matches}
