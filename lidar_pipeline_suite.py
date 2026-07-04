#!/usr/bin/env python3
"""
Pipeline modular de detección de obstáculos LiDAR en 4 etapas.

================================================================================
ARQUITECTURA DEL PIPELINE
================================================================================

  Stage 1 — Segmentación de suelo + rechazo híbrido de paredes
            * Patchwork++: ajusta planos por bins CZM (Concentric Zone Model)
              para separar puntos ground vs nonground.
            * Rechazo híbrido de paredes: corrige bases de paredes mal
              clasificadas como suelo, en dos pasadas:
                - Filtro por bins: los bins con normal poco vertical se marcan
                  como sospechosos.
                - Refinamiento punto a punto: voxel grid 2D con percentiles
                  P95-P5; los puntos con un escalón vertical local por encima
                  del umbral se reclasifican como pared.

  Stage 2 — Detección de bordillos (Inter-Ring Height Discontinuity)
            Detecta bordillos como discontinuidades de altura entre anillos
            consecutivos del LiDAR.
            * Compara la altura Z entre puntos ground de rings consecutivos.
            * Filtra candidatos por normales locales (PCA) y distancia.
            * Configurable según el clearance del vehículo.

  Stage 3 — Filtrado por clustering DBSCAN
            * Agrupa puntos non-ground por densidad.
            * Elimina clusters dispersos (<min_pts puntos) como ruido.
            * Voxel grid 2D acelera el clustering (C++ opcional).

  Stage 4 — Generación de Oriented Bounding Boxes (OBB)
            * Calcula un OBB por cada cluster válido del Stage 3.
            * PCA en XY para estimar orientación + min/max Z para altura.
            * Salida: lista de cajas con center, size, yaw y 8 esquinas.
            * Útil como entrada para tracking, planificación o visualización.

================================================================================
CONFIGURACIÓN
================================================================================

Cada etapa puede activarse/desactivarse independientemente mediante
PipelineConfig (banderas booleanas) para facilitar pruebas por separado.

Sensor de referencia: Velodyne HDL-64E (64 rings, FOV -24.33 a +2.0 deg).
Datos: KITTI .bin (x, y, z, intensity como float32).

================================================================================
ACELERACIÓN
================================================================================

Aceleración C++ opcional para:
  - curb_detection_cpp  → Stage 2 (detección de bordillos)
  - voxel_cluster_cpp   → Stage 3 (clustering)
  - obb_extraction_cpp  → Stage 4 (extracción de OBBs)

Si los módulos C++ no están instalados, el pipeline usa una implementación
equivalente en Python puro.
"""

import sys
import warnings
import numpy as np
from sklearn.cluster import DBSCAN
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
from dataclasses import dataclass, field
from typing import Dict, Tuple, List, Optional, Union
import time


# ================================================================================
# AUTO-CALIBRACIÓN DEL REPARTO ANGULAR (LUT empírica de elevaciones por anillo)
# ================================================================================

def discover_beam_elevations(points: Union[np.ndarray, List[np.ndarray]],
                              expected_rings: Optional[int] = None,
                              n_bins: int = 4000,
                              smooth_sigma: float = 0.5,
                              min_r_xy: float = 0.5) -> np.ndarray:
    """
    Recupera empíricamente la LUT de elevaciones de cada anillo del sensor a
    partir de la nube de puntos, sin depender del datasheet del fabricante.

    Cada haz de un LiDAR rotativo genera un pico nítido en el histograma de
    elevación, porque todos sus puntos comparten el mismo ángulo vertical
    (modulo ruido sensorial). Detectar esos picos da la distribución angular
    real de la unidad — incluida la calibración de fábrica.

    Args:
        points: array (N, 3+) de un frame, o lista de varios frames a fusionar.
        expected_rings: si se conoce el nº de canales nominal, sanity check.
        n_bins: resolución del histograma (default 4000 → ~0.01° por bin).
        smooth_sigma: gaussian filter sigma para fundir picos partidos.
        min_r_xy: descarta puntos con r_xy < min_r_xy (arctan inestable).

    Returns:
        beam_elevations_deg: (K,) array ordenado ascendente en grados.
                             K se descubre automáticamente.
    """
    if not isinstance(points, list):
        points = [points]

    elev_list = []
    for pts in points:
        r_xy = np.sqrt(pts[:, 0] ** 2 + pts[:, 1] ** 2)
        mask = r_xy > min_r_xy
        if mask.sum() == 0:
            continue
        elev_list.append(np.degrees(np.arctan2(pts[mask, 2], r_xy[mask])))

    if not elev_list:
        raise ValueError("No hay puntos válidos para calibrar el LUT de elevaciones.")

    elev = np.concatenate(elev_list)
    # Margen de 1 grado a cada lado: los picos de los rings extremos necesitan
    # bins vacíos por fuera para que find_peaks confirme el descenso a ambos
    # lados. Sin este padding, los rings del borde del FOV se pierden.
    lo = float(np.floor(elev.min())) - 1.0
    hi = float(np.ceil(elev.max())) + 1.0
    hist, edges = np.histogram(elev, bins=n_bins, range=(lo, hi))
    smoothed = gaussian_filter1d(hist.astype(float), sigma=smooth_sigma)

    # Detección robusta de picos:
    #   - height: filtra el ruido de fondo (bins entre rings)
    #   - prominence: detecta picos legítimos aunque su altura absoluta sea baja,
    #     lo que rescata los rings extremos del FOV donde caen menos puntos
    #     (cielo arriba, suelo lejano abajo).
    min_height = max(5.0, smoothed.mean())
    min_prominence = max(3.0, smoothed.max() * 0.01)
    peaks, _ = find_peaks(smoothed, height=min_height,
                           prominence=min_prominence, distance=2)
    centers = (edges[peaks] + edges[peaks + 1]) / 2.0
    centers = np.sort(centers)

    if expected_rings is not None and len(centers) != expected_rings:
        warnings.warn(
            f"discover_beam_elevations: descubiertos {len(centers)} rings, "
            f"esperados {expected_rings}. Posibles haces muertos o cobertura "
            f"angular insuficiente en este frame."
        )
    return centers

# ROS 2 (opcional, solo para publicación en RViz)
try:
    import rclpy
    from sensor_msgs.msg import PointCloud2, PointField
    from visualization_msgs.msg import Marker
    ROS_AVAILABLE = True
except ImportError:
    ROS_AVAILABLE = False

# Aceleración C++ (opcional): curb_detection_cpp (Stage 2) y voxel_cluster_cpp (Stage 3)
try:
    import curb_detection_cpp
    import voxel_cluster_cpp
    HAS_CPP = True
except ImportError:
    HAS_CPP = False

# Aceleración C++ opcional para la extracción de OBBs (Stage 4)
try:
    import obb_extraction_cpp
    HAS_OBB_CPP = True
except ImportError:
    HAS_OBB_CPP = False


# ================================================================================
# CONFIGURACIÓN DEL PIPELINE
# ================================================================================

@dataclass
class PipelineConfig:
    """
    Configuración unificada del pipeline de detección de obstáculos LiDAR.

    Contiene todos los parámetros organizados por etapa del pipeline, con
    valores por defecto optimizados para Velodyne HDL-64E y dataset KITTI.

    Cada etapa puede activarse/desactivarse mediante banderas `enable_*`
    para facilitar el ajuste según el caso de uso.

    Etapas configurables:
      - Stage 1: Segmentación de suelo (Patchwork++) + rechazo de paredes
      - Stage 2: Detección de bordillos (inter-ring height discontinuity)
      - Stage 3: Filtrado por clustering DBSCAN
      - Stage 4: Generación de Oriented Bounding Boxes (OBB)
    """

    # ============================================================
    # STAGE 1 — Segmentación de suelo + rechazo de paredes
    # ============================================================

    # --- Patchwork++ (segmentación base ground/nonground) ---
    sensor_height: float = 1.73                          # Altura del sensor sobre el suelo (m)
    min_range: float = 2.7                               # Distancia mínima (filtra ego-vehículo) (m)
    max_range: float = 80.0                              # Distancia máxima efectiva (m)
    num_zones: int = 4                                   # Zonas concéntricas (CZM)
    num_rings_each_zone: List[int] = field(default_factory=lambda: [2, 4, 4, 4])
    num_sectors_each_zone: List[int] = field(default_factory=lambda: [16, 32, 54, 32])
    num_iter: int = 3                                    # Iteraciones de refinamiento del plano
    num_lpr: int = 20                                    # Lowest Point Representative
    num_min_pts: int = 10                                # Puntos mínimos por bin
    th_dist: float = 0.125                               # Umbral inliers (m) — default paper PW++
    uprightness_thr: float = 0.707                       # Umbral de verticalidad (cos(45°))

    # --- Rechazo híbrido de paredes (filtro por bins + refinamiento por punto) ---
    enable_hybrid_wall_rejection: bool = True            # Bandera para activar/desactivar la etapa

    wall_rejection_slope: float = 1.0                    # nz mínimo del plano (1.0 → todo bin sospechoso)
    # Si abs(n[2]) < wall_rejection_slope → plano inclinado → sospecha de pared

    wall_height_diff_threshold: float = 0.15             # Escalón vertical local mínimo (m)
    # Si la variación de altura en la vecindad supera este umbral → confirmada como pared

    wall_kdtree_radius: float = 0.2                      # Radio de vecindad local (m)
    wall_min_neighbors: int = 5                          # Vecinos mínimos para validar la estadística local

    # ============================================================
    # STAGE 2 — Detección de bordillos (Inter-Ring Height Discontinuity)
    # ============================================================

    enable_curb_detection: bool = False                  # Bandera para activar/desactivar la etapa
    curb_height_min: float = 0.03                        # Δz mínimo (m) — incluye vados peatonales
    curb_height_max: float = 0.15                        # Δz máximo (m) — bordillos urbanos estándar (DIN 482)
    curb_min_consecutive: int = 2                        # Puntos mínimos para confirmar bordillo
    curb_ring_gap: int = 3                               # Salto entre rings (≥1 anillos)
    curb_max_range: float = 30.0                         # Distancia máxima de búsqueda (m)
    curb_normal_angle_max: float = 65.0                  # Ángulo máximo normal vs Z (grados)
    curb_normal_k: int = 10                              # Vecinos para PCA local
    # ============================================================
    # ZONA MUERTA DEL SENSOR — filtro de rango mínimo (opt-in)
    # ------------------------------------------------------------
    # El primer anillo del LiDAR (elevación más baja θ_min) impacta el suelo a
    # un radio derivado de la geometría del sensor:
    #     r_1 = sensor_height / tan(|fov_down_deg|)
    #
    # Para HDL-64E (h=1.73, fov_down=-24.33°):  r_1 ≈ 3.83 m
    # Para VLS-128 (h=2.09, fov_down=-25.00°):  r_1 ≈ 4.48 m
    #
    # En la franja [r_1, r_1 + ~1m] el espaciado radial entre anillos
    # consecutivos es muy pequeño (Δr ≈ 9 cm en HDL-64E) y el detector
    # inter-anillo amplifica residuales de motion compensation, generando
    # falsos positivos sistemáticos. El filtro `curb_min_range` descarta
    # las predicciones de bordillo dentro de esa zona muerta.
    #
    # Valor recomendado (margen del 10% para residuales):
    #     curb_min_range = 1.1 * sensor_height / tan(|fov_down_deg|)
    #
    # Convención de uso:
    #     curb_min_range = 0.0           → DESACTIVADO (default, evaluación base)
    #     curb_min_range = -1.0          → AUTO-CALCULADO desde sensor_height + fov_down_deg
    #     curb_min_range = X (positivo)  → Umbral fijo de X metros
    #
    # Default 0.0: el detector base no aplica filtro de zona muerta, de modo
    # que la evaluación no queda sesgada por este post-procesamiento. Para
    # despliegue o visualización, fijar a -1.0 (auto) o a un valor positivo
    # explícito.
    # ============================================================
    curb_min_range: float = 0.0                          # 0=off, -1=auto, >0=valor fijo
    n_rings: int = 64                                    # Número de rings del sensor
    fov_up_deg: float = 2.0                              # FOV superior (grados)
    fov_down_deg: float = -24.33                         # FOV inferior (grados)
    sensor_height: float = 1.73                          # Altura del sensor sobre el suelo (m) — para curb_min_range derivado

    # LUT empírica de elevaciones: si True, descubre el reparto angular real
    # del sensor desde el primer frame y lo usa para asignar ring_id por
    # proximidad (correcto en sensores no uniformes como VLS-128).
    # Si False, usa discretización lineal del FOV (solo correcta en sensores
    # con reparto uniforme tipo HDL-64E).
    use_empirical_ring_lut: bool = True

    # ============================================================
    # STAGE 3 — Filtrado por clustering DBSCAN
    # ============================================================

    enable_cluster_filtering: bool = True                # Bandera para activar/desactivar la etapa
    cluster_voxel_size: float = 0.45                     # Tamaño del vóxel para el clustering por componentes conexas (m)
    # Un vóxel demasiado grande fusiona instancias densas y cercanas (coches en
    # parking, peatones próximos); demasiado pequeño fragmenta los objetos. El
    # valor por defecto equilibra calidad de las cajas y latencia.
    cluster_eps: float = 0.78                            # DBSCAN epsilon (implementación Python). ≈ sqrt(3)·cluster_voxel_size
    # Mantener la relación cluster_eps ≈ sqrt(3) · cluster_voxel_size para que el
    # DBSCAN en Python produzca agrupaciones equivalentes a las componentes
    # conexas voxelizadas del C++. Si se cambia cluster_voxel_size, actualizar
    # este valor en consecuencia.
    cluster_min_samples: int = 8                         # DBSCAN min_samples (Python): densidad para core point
    cluster_min_pts: int = 10                            # Puntos mínimos por cluster válido
    cluster_max_range: float = 50.0                      # Rango máximo para clustering (m)
    # Puntos a >cluster_max_range no entran al clustering. Justificación física:
    # a >50m la resolución angular del HDL-64E (~9cm) supera el espaciado típico
    # entre puntos del mismo objeto, fragmentando los clusters.

    # ============================================================
    # STAGE 4 — Oriented Bounding Boxes (OBB)
    # ============================================================

    enable_obb_extraction: bool = True                   # Bandera para activar/desactivar la etapa
    obb_min_points: int = 10                             # Puntos mínimos del cluster para generar OBB
    # Filtros de plausibilidad geométrica de las cajas. Justificación física:
    #   max_dim=30m   — bus articulado 18m, camión+remolque 22m, edificio fragmentado
    #   min_volume=0.1m³ — poste ~0.27m³, persona estática ~0.3m³, descarta ruido microscópico
    #   max_volume=500m³ — árbol grande ~96m³, edificio fragmentado ~200-400m³
    obb_filter_max_dim: float = 30.0                     # Dimensión máxima admisible de la caja (m)
    obb_filter_min_volume: float = 0.10                  # Volumen mínimo admisible de la caja (m³)
    obb_filter_max_volume: float = 500.0                 # Volumen máximo admisible de la caja (m³)

    # --- Symmetry completion (mitiga observabilidad parcial del LiDAR) ---
    # Asumiendo simetría axial vehicular: el LiDAR ve solo la cara visible (1 lado)
    # de un coche; la cara oculta puede aproximarse reflejando los puntos respecto
    # a la línea de visión y desplazándolos al ancho típico del vehículo.
    # Solo aplica a clusters que parecen vehículos (filtros de elegibilidad).
    enable_symmetry_completion: bool = False             # Bandera para activar/desactivar la etapa
    sym_assumed_vehicle_width: float = 1.8               # Ancho típico vehicular (m, media en KITTI)
    sym_min_length: float = 2.5                          # Longitudinal mínimo (m) — descarta peatones
    sym_max_width: float = 1.2                           # Lateral máximo permitido (m) — debe ser slab
    sym_min_aspect_ratio: float = 1.8                    # length/width — descarta clusters cuadrados
    sym_min_height: float = 0.5                          # Altura mínima Z (m) — descarta postes finos
    sym_max_height: float = 2.5                          # Altura máxima Z (m) — descarta edificios

    # ============================================================
    # GENERAL
    # ============================================================

    verbose: bool = True                                 # Imprimir logs informativos

    # Cálculo de planos locales per-point (n_per_point, d_per_point).
    # Por defecto OFF: ninguna etapa del pipeline principal los consume.
    # Disponible como utilidad genérica para módulos externos que requieran
    # acceso al modelo geométrico por punto. Coste cuando se activa: ~+11 ms
    # por frame (lookup vectorizado del plano local de cada punto).
    compute_per_point_planes: bool = False


# ================================================================================
# CLASE PRINCIPAL DEL PIPELINE
# ================================================================================

class LidarPipelineSuite:
    """
    Suite modular de procesamiento LiDAR 3D para detección de obstáculos.

    Implementa un pipeline secuencial de 3 etapas:
      1. Segmentación de suelo (Patchwork++ + rechazo de paredes)
      2. Detección de bordillos (inter-ring height discontinuity)
      3. Filtrado por clustering DBSCAN (elimina ruido disperso)

    Cada etapa puede activarse/desactivarse mediante PipelineConfig para
    facilitar pruebas por separado.
    """

    def __init__(self, config: PipelineConfig):
        """
        Inicializa el pipeline con la configuración dada.

        Args:
            config: Configuración del pipeline (parámetros por etapa)
        """
        self.config = config

        # === LUT empírica de elevaciones (calibración perezosa en primer frame) ===
        self._beam_elevations_deg: Optional[np.ndarray] = None

        # === INICIALIZAR SUBMÓDULOS ===
        self._init_patchwork()
        self.initialize_czm_params()

        if config.verbose:
            print("[INFO] LidarPipelineSuite inicializado")
            print(f"  - Rechazo de paredes: {'SI' if config.enable_hybrid_wall_rejection else 'NO'}")
            print(f"  - Filtrado por clustering: {'SI' if config.enable_cluster_filtering else 'NO'}")
            print(f"  - LUT empírica ring_id: {'SI' if config.use_empirical_ring_lut else 'NO (discretización lineal)'}")

    def _ensure_ring_lut(self, points: np.ndarray) -> Optional[np.ndarray]:
        """
        Garantiza que la LUT de elevaciones está calibrada y la devuelve.

        Calibración perezosa: se calcula una sola vez con el primer frame
        que entra al pipeline y se reutiliza en todos los frames siguientes.
        No introduce dependencia temporal en el procesamiento.

        Guard automático contra datos motion-compensated:
        Si el histograma de elevación produce muchos más picos que el número
        nominal de canales del sensor (>1.5x), significa que cada haz físico
        está smeared por una corrección de egomotion previa (caso típico de
        KITTI/SemanticKITTI). La LUT empírica no es físicamente significativa
        en ese régimen, así que se descarta y el detector debe caer a
        discretización lineal del FOV — comportamiento estándar para datos
        motion-compensated.

        Returns:
            beam_elevations_deg: (K,) array ascendente en grados, o
            None si los datos están motion-compensated (el llamador debe
            usar la discretización lineal en su lugar).
        """
        if self._beam_elevations_deg is None:
            try:
                with warnings.catch_warnings():
                    # Silenciamos el warning de count mismatch; lo manejamos aquí.
                    warnings.simplefilter("ignore")
                    discovered = discover_beam_elevations(
                        points, expected_rings=self.config.n_rings
                    )
            except ValueError:
                # No hay puntos válidos para calibrar — fallback a lineal.
                self._beam_elevations_deg = np.array([])  # sentinel: no calibrable
                return None

            n_disc = len(discovered)
            n_expected = self.config.n_rings

            # Guard: si encontramos muchos más picos de los esperados, los
            # datos están reproyectados (motion-compensated). La LUT no es
            # aplicable y el llamador caerá a discretización lineal.
            if n_disc > 1.5 * n_expected:
                warnings.warn(
                    f"[LUT empírica] Se detectaron {n_disc} picos cuando se "
                    f"esperaban {n_expected} rings. La nube parece estar "
                    f"motion-compensated (la corrección de egomotion smearea "
                    f"cada anillo físico en una banda continua de elevación). "
                    f"Fallback automático a discretización lineal del FOV, "
                    f"comportamiento estándar de la literatura para este "
                    f"tipo de datos."
                )
                self._beam_elevations_deg = np.array([])  # sentinel
                return None

            self._beam_elevations_deg = discovered
            if self.config.verbose:
                lut = discovered
                gaps = np.diff(lut)
                print(f"[Calibración LUT] {len(lut)} rings descubiertos | "
                      f"FOV=[{lut[0]:.2f}, {lut[-1]:.2f}]° | "
                      f"Δα={gaps.mean():.3f}° ± {gaps.std():.3f}° "
                      f"(min {gaps.min():.3f}, max {gaps.max():.3f})")

        if len(self._beam_elevations_deg) == 0:
            return None
        return self._beam_elevations_deg

    # ========================================
    # INICIALIZACIÓN DE SUBMÓDULOS
    # ========================================

    def _init_patchwork(self):
        """
        Inicializa Patchwork++ con los parámetros del config.

        Configura el segmentador de suelo con los umbrales CZM, distancia
        de inliers, verticalidad y demás parámetros de Patchwork++.
        """
        try:
            import pypatchworkpp
            self.params = pypatchworkpp.Parameters()
            self.params.verbose = False
            self.params.sensor_height = self.config.sensor_height
            self.params.min_range = self.config.min_range
            self.params.max_range = self.config.max_range
            self.params.num_iter = self.config.num_iter
            self.params.num_lpr = self.config.num_lpr
            self.params.num_min_pts = self.config.num_min_pts
            self.params.th_dist = self.config.th_dist
            self.params.uprightness_thr = self.config.uprightness_thr
            self.params.adaptive_seed_selection_margin = -1.2
            self.params.enable_RNR = False

            # Parámetros CZM
            self.params.num_zones = self.config.num_zones
            self.params.num_rings_each_zone = self.config.num_rings_each_zone
            self.params.num_sectors_each_zone = self.config.num_sectors_each_zone

            self.patchwork = pypatchworkpp.patchworkpp(self.params)

            if self.config.verbose:
                print("[INFO] Patchwork++ inicializado")
        except ImportError:
            print("[ERROR] pypatchworkpp no encontrado")
            print("  Instalar desde: https://github.com/url-kaist/patchwork-plusplus")
            sys.exit(1)

    def initialize_czm_params(self):
        """
        Inicializa parámetros del modelo de zonas concéntricas (CZM).

        CZM divide el espacio polar en 4 zonas radiales con diferente
        resolución (anillas x sectores). Calcula los límites de cada zona,
        el tamaño de anilla (m/ring) y el tamaño de sector (rad/sector)
        necesarios para asignar cada punto a su bin correspondiente.
        """
        min_r = self.config.min_range
        max_r = self.config.max_range

        # Límites de zonas (fórmula de Patchwork++)
        self.min_ranges = [
            min_r,
            (7 * min_r + max_r) / 8.0,
            (3 * min_r + max_r) / 4.0,
            (min_r + max_r) / 2.0
        ]

        # Tamaños de anillos (m/ring)
        self.ring_sizes = []
        for i in range(4):
            end_r = self.min_ranges[i+1] if i < 3 else max_r
            self.ring_sizes.append(
                (end_r - self.min_ranges[i]) / self.config.num_rings_each_zone[i]
            )

        # Tamaños de sectores (radianes/sector)
        self.sector_sizes = [
            2 * np.pi / n for n in self.config.num_sectors_each_zone
        ]

        if self.config.verbose:
            print(f"[INFO] CZM inicializado: {sum(self.config.num_rings_each_zone)} rings, "
                  f"{sum([r*s for r, s in zip(self.config.num_rings_each_zone, self.config.num_sectors_each_zone)])} bins totales")

    # ========================================
    # CZM: CÁLCULO DE BIN (zona, anilla, sector)
    # ========================================

    def get_czm_bin(self, x, y):
        """
        Calcula bin CZM (zona, anilla, sector) para cada punto (vectorizado).

        Asigna cada punto a su bin correspondiente en el modelo de zonas
        concéntricas usando coordenadas polares. Puntos fuera del rango
        válido reciben índice -1.

        Args:
            x: (N,) coordenadas X
            y: (N,) coordenadas Y

        Returns:
            zone_idx: (N,) índices de zona [0-3] (-1 si inválido)
            ring_idx: (N,) índices de anilla [0-3] (-1 si inválido)
            sector_idx: (N,) índices de sector [0-53] (-1 si inválido)
        """
        r = np.sqrt(x**2 + y**2)
        theta = np.arctan2(y, x)
        theta = np.where(theta < 0, theta + 2 * np.pi, theta)

        N = len(r)
        zone_idx = np.full(N, -1, dtype=np.int32)
        ring_idx = np.full(N, -1, dtype=np.int32)
        sector_idx = np.full(N, -1, dtype=np.int32)

        # Usar digitize para asignar zonas de golpe
        zone_bounds = [self.min_ranges[0], self.min_ranges[1], self.min_ranges[2], self.min_ranges[3], self.config.max_range + 0.01]
        zone_raw = np.digitize(r, zone_bounds) - 1  # 0-3 para válidos
        valid = (zone_raw >= 0) & (zone_raw <= 3)

        if np.any(valid):
            vi = np.where(valid)[0]
            z_v = zone_raw[vi]
            zone_idx[vi] = z_v

            # Arrays de parámetros por zona para lookup vectorizado
            min_ranges_arr = np.array(self.min_ranges, dtype=np.float64)
            ring_sizes_arr = np.array(self.ring_sizes, dtype=np.float64)
            sector_sizes_arr = np.array(self.sector_sizes, dtype=np.float64)
            max_rings_arr = np.array(self.config.num_rings_each_zone, dtype=np.int32)
            max_sectors_arr = np.array(self.config.num_sectors_each_zone, dtype=np.int32)

            # Vectorizado: ring y sector para todos los puntos válidos a la vez
            r_base = min_ranges_arr[z_v]
            r_size = ring_sizes_arr[z_v]
            s_size = sector_sizes_arr[z_v]

            ring_idx[vi] = np.clip(((r[vi] - r_base) / r_size).astype(np.int32), 0, max_rings_arr[z_v] - 1)
            sector_idx[vi] = np.clip((theta[vi] / s_size).astype(np.int32), 0, max_sectors_arr[z_v] - 1)

        return zone_idx, ring_idx, sector_idx

    # ========================================
    # STAGE 1: SEGMENTACIÓN DE SUELO + RECHAZO DE PAREDES
    # ========================================

    @staticmethod
    def _validate_and_reject_walls_pointwise(points, ground_indices,
                                              delta_z_threshold=0.3,
                                              use_percentiles=True,
                                              kdtree_radius=0.5,
                                              min_neighbors=5):
        """
        Rechazo híbrido de paredes: filtro rápido por bins + refinamiento punto a punto.

        Patchwork++ clasifica como suelo la base de paredes y objetos verticales.
        Este método detecta y rechaza esos puntos mal clasificados en dos pasadas:

        Filtro por bins (rápido):
            Agrupa puntos ground en bins CZM (zona/anilla/sector) y marca como
            sospechosos aquellos bins con variación vertical delta-Z > umbral.

        Refinamiento punto a punto (solo en bins sospechosos):
            Para cada punto sospechoso, analiza la vecindad local. Solo rechaza
            puntos individuales con delta-Z local > umbral, evitando rechazar
            bins completos (reduce falsos positivos).

        Args:
            points: Nube completa (N, 3)
            ground_indices: Índices de puntos clasificados como suelo
            delta_z_threshold: Umbral de variación vertical (m)
            use_percentiles: Usar percentiles 95/5 en vez de rango completo
            kdtree_radius: Radio de búsqueda local (m)
            min_neighbors: Mínimo de vecinos para validar estadística

        Returns:
            Índices de puntos rechazados (paredes detectadas)
        """
        if len(ground_indices) == 0:
            return np.array([], dtype=np.int32)

        ground_pts = points[ground_indices]

        # --- Agrupar puntos ground por bins CZM ---
        x = ground_pts[:, 0]
        y = ground_pts[:, 1]
        z = ground_pts[:, 2]

        r = np.sqrt(x**2 + y**2)
        theta = np.arctan2(y, x)
        theta = np.where(theta < 0, theta + 2 * np.pi, theta)

        # Bins CZM: 3 zonas anulares (radios 2.7, 30, 50, 80 m) divididas en 4 anillas y 32 sectores.
        # El indice de zona 3 (r>=80 m) es un bin de desbordamiento degenerado, vacio dentro del rango operativo.
        zone_boundaries = [2.7, 30.0, 50.0, 80.0]
        zone_idx = np.digitize(r, zone_boundaries) - 1
        zone_idx = np.clip(zone_idx, 0, 3)

        # Anilla y sector por zona (simplificado: 32 sectores uniformes)
        n_sectors = 32
        sector_idx = (theta / (2 * np.pi) * n_sectors).astype(np.int32)
        sector_idx = np.clip(sector_idx, 0, n_sectors - 1)

        # Anilla basada en distancia radial dentro de cada zona
        ring_idx = np.zeros(len(ground_pts), dtype=np.int32)
        for zone_id in range(4):
            mask = zone_idx == zone_id
            if np.any(mask):
                r_zone = r[mask]
                r_min = zone_boundaries[zone_id]
                r_max = zone_boundaries[zone_id+1] if zone_id < 3 else 80.0
                # 4 anillas por zona
                ring_idx[mask] = ((r_zone - r_min) / (r_max - r_min) * 4).astype(np.int32)
                ring_idx[mask] = np.clip(ring_idx[mask], 0, 3)

        # Crear bin_id único: (zone * 128) + (ring * 32) + sector
        bin_id = zone_idx * 128 + ring_idx * 32 + sector_idx

        # --- Identificar bins con delta-Z sospechoso (vectorizado) ---

        # Agrupar por bin_id y ordenar Z dentro de cada grupo en una sola pasada
        # con lexsort (clave primaria: bin_id, secundaria: z), en O(N log N)
        # global y sin bucle por bin.
        sort_bin = np.lexsort((z, bin_id))
        sorted_bins = bin_id[sort_bin]
        sorted_z_for_pct = z[sort_bin]
        sorted_z_bins = sorted_z_for_pct  # ya está ordenado por bin (y por z dentro)

        unique_bins, bin_starts = np.unique(sorted_bins, return_index=True)
        bin_ends = np.append(bin_starts[1:], len(sorted_bins))
        bin_counts = bin_ends - bin_starts

        # P5/P95 por bin (vectorizado)
        enough_mask = bin_counts >= min_neighbors
        if use_percentiles:
            p5_idx = np.clip((0.05 * (bin_counts - 1)).astype(np.int32), 0, bin_counts - 1)
            p95_idx = np.clip((0.95 * (bin_counts - 1)).astype(np.int32), 0, bin_counts - 1)
            bin_p5 = sorted_z_for_pct[bin_starts + p5_idx]
            bin_p95 = sorted_z_for_pct[bin_starts + p95_idx]
            bin_delta_z = bin_p95 - bin_p5
        else:
            # np.minimum.reduceat/maximum.reduceat
            bin_z_max = np.maximum.reduceat(sorted_z_bins, bin_starts)
            bin_z_min = np.minimum.reduceat(sorted_z_bins, bin_starts)
            bin_delta_z = bin_z_max - bin_z_min

        suspect_mask_bins = enough_mask & (bin_delta_z > delta_z_threshold)

        # Recoger puntos sospechosos (vectorizado)
        suspect_indices_list = []
        suspect_bin_indices = np.where(suspect_mask_bins)[0]
        for bi in suspect_bin_indices:
            s, e = bin_starts[bi], bin_ends[bi]
            suspect_indices_list.append(sort_bin[s:e])

        # --- Refinamiento punto a punto con voxel grid (O(N)) ---

        rejected_mask = np.zeros(len(ground_pts), dtype=bool)

        if len(suspect_indices_list) > 0:
            suspect_indices = np.concatenate(suspect_indices_list)

            if len(suspect_indices) > 0:
                # Voxel grid 2D (XY): celdas de 1.0m (= diámetro del radio KDTree)
                # Cada celda tiene ~20-40 puntos → percentiles robustos sin vecinos
                cell_size = kdtree_radius * 2.0
                vox_x = np.floor(ground_pts[:, 0] / cell_size).astype(np.int64)
                vox_y = np.floor(ground_pts[:, 1] / cell_size).astype(np.int64)
                gz = ground_pts[:, 2]

                # Hash espacial → clave única por celda
                voxel_key = vox_x * 100003 + vox_y

                # Ordenar por (voxel_key, z) para obtener z ordenado dentro de grupos
                # Doble sort: primero por key, luego estable por z dentro de cada key
                sort_idx = np.lexsort((gz, voxel_key))
                sorted_keys = voxel_key[sort_idx]
                sorted_z = gz[sort_idx]

                # Límites de cada grupo (voxel)
                change_idx = np.where(np.diff(sorted_keys) != 0)[0] + 1
                group_starts = np.concatenate([[0], change_idx])
                group_ends = np.concatenate([change_idx, [len(sorted_keys)]])
                unique_keys = sorted_keys[group_starts]
                counts = group_ends - group_starts

                # P5 y P95 por voxel (z ya ordenado dentro de cada grupo por lexsort)
                p5_idx = np.clip((0.05 * (counts - 1)).astype(np.int32), 0, counts - 1)
                p95_idx = np.clip((0.95 * (counts - 1)).astype(np.int32), 0, counts - 1)
                voxel_p5 = sorted_z[group_starts + p5_idx]
                voxel_p95 = sorted_z[group_starts + p95_idx]

                # Lookup vectorizado: cada sospechoso → su celda (sin vecinos)
                suspect_keys = vox_x[suspect_indices] * 100003 + vox_y[suspect_indices]

                positions = np.searchsorted(unique_keys, suspect_keys)
                positions = np.clip(positions, 0, len(unique_keys) - 1)
                valid = unique_keys[positions] == suspect_keys

                # Decisión vectorizada: P95-P5 > umbral y suficientes puntos
                delta_z_local = np.where(valid, voxel_p95[positions] - voxel_p5[positions], 0.0)
                enough_pts = np.where(valid, counts[positions] >= min_neighbors, False)

                rejected_suspects = enough_pts & (delta_z_local > delta_z_threshold)
                rejected_mask[suspect_indices[rejected_suspects]] = True

        rejected_indices = ground_indices[rejected_mask]
        return rejected_indices if len(rejected_indices) > 0 else np.array([], dtype=np.int32)

    def segment_ground(self, points: np.ndarray):
        """
        Segmentación ground/nonground con Patchwork++ y rechazo de paredes punto a punto.

        Pipeline interno:
        1. Ejecutar Patchwork++ para obtener ground/nonground base
        2. Extraer planos locales (centros, normales) de bins CZM y filtrar
           planos con normal vertical insuficiente (nz < umbral → pared)
        3. Rechazo de paredes punto a punto (si habilitado):
           Analiza cada punto ground individualmente con KDTree,
           rechazando puntos con escalón vertical local > umbral
        4. Construir normales y distancia de plano per-point (opcional, solo
           si config.compute_per_point_planes=True; los stages 2-4 del pipeline
           principal no los consumen)

        Args:
            points: (N, 3) array de puntos XYZ

        Returns:
            ground_points: (M, 3) puntos ground sin paredes
            n_per_point: (N, 3) normales por punto, o None si compute_per_point_planes=False
            d_per_point: (N,) distancias plano por punto, o None si compute_per_point_planes=False
            rejected_indices: (W,) índices de wall points rechazados (ground-space)
        """
        # 1. Ejecutar Patchwork++
        self.patchwork.estimateGround(points)

        ground_points = self.patchwork.getGround()
        ground_indices = self.patchwork.getGroundIndices()
        centers = self.patchwork.getCenters()
        normals = self.patchwork.getNormals()

        # 2. Construir lookup de planos locales (vectorizado)
        local_planes = {}

        if len(centers) > 0:
            with np.errstate(invalid='ignore'):
                centers_arr = np.asarray(centers, dtype=np.float64)
                normals_arr = np.asarray(normals, dtype=np.float64)

            # Asegurar normales apunten hacia arriba
            flip = normals_arr[:, 2] < 0
            normals_arr[flip] *= -1

            # Filtrar planos con nz suficiente (no paredes)
            valid_nz = normals_arr[:, 2] >= self.config.wall_rejection_slope

            # Obtener bins vectorizado
            z_idx, r_idx, s_idx = self.get_czm_bin(centers_arr[:, 0], centers_arr[:, 1])
            valid_bin = (z_idx >= 0) & valid_nz

            # Calcular d vectorizado: d = -(n . c)
            d_arr = -np.sum(normals_arr * centers_arr, axis=1)

            # Construir dict (solo ~400 bins, loop rápido sobre resultados filtrados)
            valid_indices = np.where(valid_bin)[0]
            for i in valid_indices:
                bin_id = (int(z_idx[i]), int(r_idx[i]), int(s_idx[i]))
                local_planes[bin_id] = (normals_arr[i].astype(np.float32), float(d_arr[i]))

        # Almacenar para otras etapas
        self.local_planes = local_planes

        # 3. Rechazo de paredes punto a punto
        rejected_wall_indices = np.array([], dtype=np.int32)

        if self.config.enable_hybrid_wall_rejection and len(ground_indices) > 0:
            rejected_wall_indices = self._validate_and_reject_walls_pointwise(
                points,
                ground_indices,
                delta_z_threshold=self.config.wall_height_diff_threshold,
                use_percentiles=True,
                kdtree_radius=self.config.wall_kdtree_radius,
                min_neighbors=self.config.wall_min_neighbors
            )

        if self.config.verbose:
            print(f"[Stage 1] Planos locales: {len(local_planes)}")
            print(f"[Stage 1] Rechazo de paredes: {len(rejected_wall_indices)} puntos rechazados")

        # 4. Construir normales y d per-point (lookup vectorizado).
        #    Solo se calcula si compute_per_point_planes=True (módulos externos).
        #    El pipeline principal (stages 2-4) NO los consume.
        if self.config.compute_per_point_planes:
            n_per_point, d_per_point = self._build_per_point_plane_params(
                points, local_planes
            )
        else:
            n_per_point, d_per_point = None, None

        return ground_points, n_per_point, d_per_point, rejected_wall_indices

    def _build_per_point_plane_params(
        self,
        points: np.ndarray,
        local_planes: Dict
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Construye normales y distancia de plano por punto usando lookup de planos locales.

        Para cada punto, determina su bin CZM y asigna la normal y distancia del
        plano local correspondiente. Si no existe plano local para ese bin, usa
        el plano global por defecto (horizontal a altura del sensor).

        Args:
            points: (N, 3) puntos XYZ
            local_planes: Dict[(z,r,s)] -> (normal, d)

        Returns:
            n_per_point: (N, 3) normales por punto
            d_per_point: (N,) distancias plano por punto
        """
        # Plano global por defecto (alternativa)
        global_normal = np.array([0.0, 0.0, 1.0])
        global_d = self.config.sensor_height

        # Crear tabla de lookup (4 zonas, 4 anillas, 54 sectores máx)
        planes_table = np.zeros((4, 4, 54, 4), dtype=np.float32)
        planes_table[..., :3] = global_normal
        planes_table[..., 3] = global_d

        # Rellenar con planos locales
        for bin_id, (n_loc, d_loc) in local_planes.items():
            z_b, r_b, s_b = bin_id
            if 0 <= z_b < 4 and 0 <= r_b < 4 and 0 <= s_b < 54:
                planes_table[z_b, r_b, s_b, :3] = n_loc
                planes_table[z_b, r_b, s_b, 3] = d_loc

        # Obtener bins para todos los puntos (vectorizado)
        z_idx, r_idx, s_idx = self.get_czm_bin(points[:, 0], points[:, 1])

        # Inicializar con plano global
        n_per_point = np.full((len(points), 3), global_normal, dtype=np.float32)
        d_per_point = np.full(len(points), global_d, dtype=np.float32)

        # Buscar bins válidos
        valid_bins = (z_idx >= 0) & (r_idx >= 0) & (s_idx >= 0)

        if np.any(valid_bins):
            z_v = z_idx[valid_bins]
            r_v = r_idx[valid_bins]
            s_v = s_idx[valid_bins]

            plane_params = planes_table[z_v, r_v, s_v]
            n_per_point[valid_bins] = plane_params[:, :3]
            d_per_point[valid_bins] = plane_params[:, 3]

        return n_per_point, d_per_point

    def stage1_complete(self, points: np.ndarray) -> Dict:
        """
        Ejecuta Stage 1 completo: segmentación de suelo + rechazo de paredes.

        Orquesta las dos sub-etapas de Stage 1:
        1. Patchwork++ para segmentación base ground/nonground
        2. Rechazo híbrido de paredes punto a punto (si habilitado)

        Las paredes rechazadas se reclasifican como nonground (son obstáculos).

        Args:
            points: (N, 3) array de puntos XYZ

        Returns:
            dict con:
            - ground_indices: (M,) índices ground limpios (sin paredes)
            - nonground_indices: (K,) índices nonground (incluyendo paredes)
            - local_planes: Dict de planos locales por bin CZM
            - rejected_walls: (W,) índices de paredes rechazadas
            - n_per_point, d_per_point: normales y distancias per-point
              (None si config.compute_per_point_planes=False; el pipeline
              principal no los consume)
            - timing_ms: tiempo de ejecución (ms)
        """
        t0 = time.time()

        # 1. Patchwork++ + rechazo de paredes punto a punto
        ground_pts, n_per_point, d_per_point, rejected_wall_indices = \
            self.segment_ground(points)

        # 2. Obtener índices
        ground_indices = self.patchwork.getGroundIndices()
        nonground_indices = self.patchwork.getNongroundIndices()

        # Filtrar ground removiendo wall points
        # Las paredes pasan a nonground (son obstáculos, no desaparecen)
        if len(rejected_wall_indices) > 0:
            # Máscara booleana sobre punto global O(N) — más rápido que np.isin para N grande
            rejected_mask_full = np.zeros(len(points), dtype=bool)
            rejected_mask_full[rejected_wall_indices] = True
            clean_ground = ground_indices[~rejected_mask_full[ground_indices]]
            nonground_indices = np.concatenate([nonground_indices, rejected_wall_indices])
        else:
            clean_ground = ground_indices

        timing = (time.time() - t0) * 1000  # ms

        if self.config.verbose:
            print(f"[Stage 1 Completo] {timing:.1f} ms")
            print(f"  Ground: {len(clean_ground)} | Paredes: {len(rejected_wall_indices)}")

        return {
            'ground_indices': clean_ground,
            'nonground_indices': nonground_indices,
            'local_planes': self.local_planes,
            'rejected_walls': rejected_wall_indices,
            'n_per_point': n_per_point,
            'd_per_point': d_per_point,
            'timing_ms': timing
        }

    # ========================================
    # STAGE 2: DETECCIÓN DE BORDILLOS
    # ========================================

    def detect_curbs(self, points: np.ndarray, ground_mask: np.ndarray) -> np.ndarray:
        """
        Detección de bordillos por discontinuidad de altura inter-ring.

        Compara la Z de puntos ground en rings consecutivos (k, k+1) emparejados
        por azimut. Un salto de Z entre curb_height_min y curb_height_max indica
        un bordillo.

        Args:
            points: (N, 3) nube de puntos
            ground_mask: (N,) máscara de puntos ground

        Returns:
            curb_mask: (N,) máscara de puntos detectados como bordillo
        """
        cfg = self.config
        N = len(points)

        if not np.any(ground_mask):
            return np.zeros(N, dtype=bool)

        t0 = time.time()

        # --- C++ acelerado: nanoflann KDTree + Eigen PCA ---
        # El módulo C++ acepta tanto LUT empírica como discretización lineal:
        #   - si beam_elevations está vacío  → discretización lineal del FOV
        #   - si beam_elevations no está vacío → asignación de ring por LUT
        # La LUT se calibra perezosamente en el primer frame (sólo si
        # use_empirical_ring_lut=True). Si el dataset está motion-compensated,
        # _ensure_ring_lut devuelve None y pasamos array vacío → C++ cae a lineal.
        if HAS_CPP:
            beam_elev_cpp = np.empty(0, dtype=np.float32)
            if cfg.use_empirical_ring_lut:
                lut_asc = self._ensure_ring_lut(points)
                if lut_asc is not None:
                    beam_elev_cpp = lut_asc.astype(np.float32)

            # Detección de bordillos en C++ (OpenMP-parallel).
            curb_mask = curb_detection_cpp.detect_curbs(
                points.astype(np.float32), ground_mask,
                beam_elev_cpp,
                n_rings=cfg.n_rings, fov_up_deg=cfg.fov_up_deg, fov_down_deg=cfg.fov_down_deg,
                curb_height_min=cfg.curb_height_min, curb_height_max=cfg.curb_height_max,
                curb_min_consecutive=cfg.curb_min_consecutive, ring_gap=cfg.curb_ring_gap,
                max_range=cfg.curb_max_range, normal_angle_max=cfg.curb_normal_angle_max,
                normal_k=cfg.curb_normal_k)
            # Filtro de zona muerta del sensor (ver _apply_curb_min_range_filter)
            curb_mask = self._apply_curb_min_range_filter(curb_mask, points)
            t_elapsed = (time.time() - t0) * 1000.0
            if self.config.verbose:
                mode = "LUT" if len(beam_elev_cpp) > 0 else "lineal"
                print(f"[Curb Detection C++ / {mode}] {t_elapsed:.1f} ms | {curb_mask.sum()} bordillos detectados")
            return curb_mask

        # --- Python: scipy cKDTree + numpy PCA (soporta LUT empírica) ---
        from scipy.spatial import cKDTree
        curb_mask = np.zeros(N, dtype=bool)

        # 1. Coordenadas precalculadas (reutilizar si existen del mismo frame)
        x, y, z = points[:, 0], points[:, 1], points[:, 2]
        r_xy = np.sqrt(x**2 + y**2)
        azimuth = np.arctan2(y, x)
        elevation_deg = np.degrees(np.arctan2(z, r_xy))

        # Ring ID: LUT empírica (sensor-agnóstica) o discretización lineal.
        # Si la LUT empírica está activada pero los datos están
        # motion-compensated, _ensure_ring_lut devuelve None y caemos a lineal
        # automáticamente — comportamiento estándar para datasets reproyectados.
        lut_asc = None
        if cfg.use_empirical_ring_lut:
            lut_asc = self._ensure_ring_lut(points)         # None si motion-comp

        if lut_asc is not None:
            n_rings_use = len(lut_asc)
            # Ring 0 = elevación más alta. Negamos para que searchsorted opere
            # con orden ascendente equivalente.
            lut_desc = lut_asc[::-1]
            edges_desc = (lut_desc[:-1] + lut_desc[1:]) / 2.0  # desc
            ring_id = np.searchsorted(-edges_desc, -elevation_deg).astype(np.int32)
            ring_id = np.clip(ring_id, 0, n_rings_use - 1)
        else:
            # Discretización lineal del FOV (caso uniforme o motion-comp fallback).
            fov_up = cfg.fov_up_deg
            fov_down = cfg.fov_down_deg
            fov_total = fov_up - fov_down
            n_rings_use = cfg.n_rings
            ring_id = np.clip(
                ((fov_up - elevation_deg) / fov_total * n_rings_use).astype(np.int32),
                0, n_rings_use - 1
            )

        # 2. Filtro de distancia: solo puntos ground cercanos
        near_ground = ground_mask & (r_xy < cfg.curb_max_range)
        ground_idx = np.where(near_ground)[0]

        if len(ground_idx) < cfg.curb_min_consecutive * 2:
            return curb_mask

        ground_rings = ring_id[ground_idx]
        ground_az = azimuth[ground_idx]
        ground_z = z[ground_idx]

        gap = cfg.curb_ring_gap

        # 3. Pre-agrupar puntos por ring (evita crear máscaras repetidamente)
        ring_data = {}
        for k in range(n_rings_use):
            mask = ground_rings == k
            if mask.sum() >= cfg.curb_min_consecutive:
                idx = ground_idx[mask]
                az = ground_az[mask]
                zz = ground_z[mask]
                order = np.argsort(az)
                ring_data[k] = (idx[order], az[order], zz[order])

        # 4. Detección inter-ring: buscar saltos de Z entre rings
        curb_candidates = np.zeros(N, dtype=bool)

        for k in range(n_rings_use - gap):
            if k not in ring_data or (k + gap) not in ring_data:
                continue

            idx_k, az_k, z_k = ring_data[k]
            idx_k1, az_k1_sorted, z_k1_sorted = ring_data[k + gap]

            # Emparejar por azimut (ambos vecinos, elegir el más cercano)
            insert_pos = np.searchsorted(az_k1_sorted, az_k)
            insert_pos = np.clip(insert_pos, 0, len(az_k1_sorted) - 1)

            # Comparar con vecino izquierdo también
            left_pos = np.clip(insert_pos - 1, 0, len(az_k1_sorted) - 1)
            dist_right = np.abs(az_k - az_k1_sorted[insert_pos])
            dist_left = np.abs(az_k - az_k1_sorted[left_pos])
            best_pos = np.where(dist_left < dist_right, left_pos, insert_pos)

            dz = z_k - z_k1_sorted[best_pos]
            is_curb = (np.abs(dz) >= cfg.curb_height_min) & (np.abs(dz) <= cfg.curb_height_max)

            if np.sum(is_curb) >= cfg.curb_min_consecutive:
                curb_candidates[idx_k[is_curb]] = True
                curb_candidates[idx_k1[best_pos[is_curb]]] = True

        # 5. Filtro de normales locales (vectorizado): solo candidatos con normal inclinada
        cand_idx = np.where(curb_candidates)[0]

        if len(cand_idx) > 0:
            # Reutilizar KDTree si existe del mismo frame, sino crear solo sobre ground cercano.
            # Clave = (id, len) porque Python puede reutilizar id() entre arrays liberados
            cache_key = (id(points), len(points))
            if not hasattr(self, '_kdtree_points_id') or self._kdtree_points_id != cache_key:
                self._kdtree = cKDTree(points[ground_idx])
                self._kdtree_ground_idx = ground_idx
                self._kdtree_points_id = cache_key

            # Buscar vecinos solo entre ground cercano (más rápido que todos los puntos)
            _, knn_local = self._kdtree.query(points[cand_idx], k=cfg.curb_normal_k)

            # Mapear índices locales a globales
            neighbors_all = points[self._kdtree_ground_idx[knn_local]]

            # PCA batch: calcular normales para todos los candidatos a la vez
            centered = neighbors_all - neighbors_all.mean(axis=1, keepdims=True)
            cov_batch = np.einsum('nki,nkj->nij', centered, centered)
            _, eigvecs_batch = np.linalg.eigh(cov_batch)
            normals = eigvecs_batch[:, :, 0]

            # Ángulo respecto a Z (0°=horizontal/bordillo, 90°=vertical/suelo)
            angles = np.abs(np.arcsin(np.clip(np.abs(normals[:, 2]), 0, 1))) * 180.0 / np.pi
            keep = angles < cfg.curb_normal_angle_max
            curb_mask[cand_idx[keep]] = True

        # Filtro de zona muerta del sensor (ver _apply_curb_min_range_filter)
        curb_mask = self._apply_curb_min_range_filter(curb_mask, points)

        t_elapsed = (time.time() - t0) * 1000.0
        n_candidates = int(curb_candidates.sum())
        n_curbs = int(curb_mask.sum())

        if self.config.verbose:
            print(f"[Curb Detection] {t_elapsed:.1f} ms | {n_candidates} candidatos → {n_curbs} tras filtro normales+min_range")

        return curb_mask

    # ------------------------------------------------------------
    # Filtro de zona muerta del sensor (curb_min_range)
    # ------------------------------------------------------------
    def _apply_curb_min_range_filter(self, curb_mask: np.ndarray,
                                     points: np.ndarray) -> np.ndarray:
        """Descarta predicciones de bordillo dentro de la zona muerta radial
        del sensor, donde la geometría del primer anillo del LiDAR genera
        falsos positivos sistemáticos.

        Derivación geométrica:
            El primer anillo (elevación más baja θ_min) impacta el suelo a:
                r_1 = sensor_height / tan(|fov_down_deg|)

            Ejemplos:
                HDL-64E (h=1.73, θ_min=-24.33°):  r_1 ≈ 3.83 m
                VLS-128 (h=2.09, θ_min=-25.00°):  r_1 ≈ 4.48 m

            En la franja [r_1, r_1 + ~1 m] el espaciado radial entre anillos
            consecutivos cae a Δr ≈ 9 cm (HDL-64E), de modo que pequeñas
            irregularidades del terreno y residuales de motion compensation
            generan Δz aparentes del orden de la altura típica de un bordillo,
            disparando falsos positivos sistemáticos. El filtro radial los
            descarta de la salida del detector.

            Umbral seguro: r_min ≈ 1.1 · r_1 (margen del 10% para acomodar
            residuales de motion comp y montajes ligeramente inclinados).

        Convención (curb_min_range):
            0.0           → DESACTIVADO (default, sin filtro)
            -1.0          → AUTO desde sensor (1.1 · sensor_height / tan(|fov_down|))
            X (positivo)  → Umbral fijo X metros

        Args:
            curb_mask: máscara booleana (N,) de predicciones de bordillo.
            points:    nube de puntos (N, 3) en el frame del sensor.

        Returns:
            curb_mask filtrado (en zona muerta puesto a False).
        """
        cfg = self.config
        raw = float(cfg.curb_min_range)

        # Desactivado: comportamiento por defecto, sin filtro.
        if raw == 0.0:
            return curb_mask

        # Auto-cálculo desde la geometría del sensor.
        if raw < 0:
            fov_down_abs = abs(float(cfg.fov_down_deg))
            if fov_down_abs < 1e-3:
                # Sensor casi horizontal: sin zona muerta significativa.
                return curb_mask
            r_1 = float(cfg.sensor_height) / np.tan(np.radians(fov_down_abs))
            r_min = 1.1 * r_1   # margen 10% para residuales
        else:
            r_min = raw

        if r_min <= 0:
            return curb_mask

        # Aplicar el filtro radial.
        r_xy = np.sqrt(points[:, 0] ** 2 + points[:, 1] ** 2)
        in_dead_zone = (r_xy < r_min) & curb_mask
        if in_dead_zone.any():
            curb_mask = curb_mask.copy()
            curb_mask[in_dead_zone] = False
        return curb_mask

    def stage2_complete(self, points: np.ndarray) -> Dict:
        """
        Stages 1+2: segmentación de suelo + rechazo de paredes + detección de bordillos.

        Args:
            points: (N, 3) nube de puntos

        Returns:
            Dict con resultados combinados de Stage 1 + Stage 2
        """
        # Stage 1: Segmentación de suelo + rechazo de paredes
        stage1_result = self.stage1_complete(points)

        N = len(points)

        # Máscara base de obstáculos desde Stage 1
        obs_mask = np.zeros(N, dtype=bool)
        obs_mask[stage1_result['nonground_indices']] = True
        ground_mask = ~obs_mask

        # Stage 2: Detección de bordillos (opcional)
        curb_mask = np.zeros(N, dtype=bool)
        t_curb = time.time()
        if self.config.enable_curb_detection:
            curb_mask = self.detect_curbs(points, ground_mask)
            obs_mask |= curb_mask
            ground_mask = ~obs_mask
        timing_stage2_ms = (time.time() - t_curb) * 1000

        return {
            **stage1_result,
            'obs_mask': obs_mask,
            'ground_mask': ground_mask,
            'curb_mask': curb_mask,
            'timing_ms': stage1_result['timing_ms'],
            'timing_stage2_ms': timing_stage2_ms,
            'timing_total_ms': stage1_result['timing_ms'] + timing_stage2_ms,
        }

    # ========================================
    # STAGE 3: FILTRADO POR CLUSTERING DBSCAN
    # ========================================

    def stage3_cluster_filtering(self, points: np.ndarray, stage2_result: Dict) -> Dict:
        """
        Stage 3: Filtrado de obstáculos por clustering DBSCAN.

        Los obstáculos reales (coches, edificios, personas) forman clusters densos
        en el espacio 3D. Los falsos positivos (ground ambiguo, ruido)
        son puntos dispersos sin estructura espacial coherente.

        DBSCAN agrupa puntos por densidad espacial:
        - Cluster grande (>= min_pts puntos) → obstáculo real → SE MANTIENE
        - Cluster pequeño (< min_pts) o ruido (sin cluster) → FP probable → SE ELIMINA

        Args:
            points: (N, 3) nube de puntos completa
            stage2_result: Dict de stage2 con obs_mask, curb_mask, etc.

        Returns:
            Dict actualizado con obs_mask filtrado + info de clusters
        """
        t_start = time.time()

        cfg = self.config
        obs_mask = stage2_result['obs_mask'].copy()
        N = len(points)

        if not cfg.enable_cluster_filtering:
            return {
                **stage2_result,
                'cluster_labels': np.full(N, -1, dtype=np.int32),
                'n_clusters': 0,
                'n_noise_removed': 0,
                'timing_stage3_ms': 0.0,
            }

        # --- 1. Extraer puntos obstáculo ---
        obs_indices = np.where(obs_mask)[0]
        n_obs = len(obs_indices)

        if n_obs == 0:
            if cfg.verbose:
                print(f"[Stage 3] Sin obstáculos. Saltar.")
            return {
                **stage2_result,
                'cluster_labels': np.full(N, -1, dtype=np.int32),
                'n_clusters': 0,
                'n_noise_removed': 0,
                'timing_stage3_ms': (time.time() - t_start) * 1000.0,
            }

        obs_pts = points[obs_indices]  # (M, 3)

        # --- Filtro de rango: solo clusterizar puntos dentro del rango efectivo ---
        # Los puntos a >cluster_max_range no entran al DBSCAN porque la
        # densidad del sensor es insuficiente para clusters coherentes.
        # Siguen marcados como obs_mask en stage 1/2 (no se pierde información).
        dist_xy = np.sqrt(obs_pts[:, 0] ** 2 + obs_pts[:, 1] ** 2)
        in_range = dist_xy <= cfg.cluster_max_range
        far_obs_indices = obs_indices[~in_range]    # quedarán fuera de cluster_labels
        obs_indices = obs_indices[in_range]
        obs_pts = obs_pts[in_range]
        n_obs_in_range = len(obs_pts)

        if n_obs_in_range == 0:
            return {
                **stage2_result,
                'cluster_labels': np.full(N, -1, dtype=np.int32),
                'n_clusters': 0,
                'n_noise_removed': 0,
                'timing_stage3_ms': (time.time() - t_start) * 1000.0,
            }

        # --- C++ acelerado: componentes conexas sobre voxel grid ---
        if HAS_CPP:
            voxel_size = cfg.cluster_voxel_size
            labels_obs, n_clusters_valid = voxel_cluster_cpp.voxel_cluster(
                obs_pts.astype(np.float32), voxel_size, cfg.cluster_min_pts)
            labels_obs = np.asarray(labels_obs)

            # NOTA: NO filtramos puntos por cluster_min_pts en obs_mask.
            # La gran mayoría de los puntos que descartaría ese filtro son
            # obstáculos reales, así que el clustering se usa solo como
            # AGRUPADOR (cluster_labels para Stage 4), no como filtro.
            obs_mask_new = np.zeros(N, dtype=bool)
            obs_mask_new[obs_indices] = True            # mantener todos los clusterizados
            obs_mask_new[far_obs_indices] = True        # y los lejanos también
            curb_mask = stage2_result.get('curb_mask', np.zeros(N, dtype=bool))
            obs_mask_new |= curb_mask

            cluster_labels_full = np.full(N, -1, dtype=np.int32)
            cluster_labels_full[obs_indices] = labels_obs

            n_removed = int(obs_mask.sum() - obs_mask_new.sum())
            timing_ms = (time.time() - t_start) * 1000.0

            if cfg.verbose:
                print(f"[Stage 3 C++] {timing_ms:.1f} ms | {n_clusters_valid} clusters | {n_removed} puntos eliminados")

            return {
                **stage2_result,
                'obs_mask': obs_mask_new,
                'cluster_labels': cluster_labels_full,
                'n_clusters': n_clusters_valid,
                'n_clusters_rejected': 0,
                'n_noise_removed': 0,
                'n_cluster_total_removed': n_removed,
                'timing_stage3_ms': timing_ms,
                'timing_total_ms': stage2_result.get('timing_total_ms', 0) + timing_ms,
            }

        # --- 2. Python fallback: voxel downsampling + DBSCAN ---
        t_dbscan = time.time()

        # Voxelizar puntos obstáculo para reducir N antes de DBSCAN.
        # NO se usa cfg.cluster_voxel_size: aquí el vóxel sirve para downsamplear
        # los puntos antes del clustering (debe ser < cluster_eps para no perder
        # resolución), mientras que en el path C++ cfg.cluster_voxel_size es el
        # tamaño del vóxel del cluster en sí.
        voxel_size = cfg.cluster_eps * 0.3
        vox_coords = np.floor(obs_pts / voxel_size).astype(np.int32)
        # Hash único por voxel
        vox_keys = (vox_coords[:, 0].astype(np.int64) * 1000003 +
                    vox_coords[:, 1].astype(np.int64) * 1009 +
                    vox_coords[:, 2].astype(np.int64))

        # Agrupar puntos por voxel: calcular centroide de cada voxel
        unique_keys, inverse, counts = np.unique(vox_keys, return_inverse=True, return_counts=True)
        n_voxels = len(unique_keys)

        # Centroides con bincount (evita add.at, ~3x más rápido)
        voxel_centroids = np.column_stack([
            np.bincount(inverse, weights=obs_pts[:, d], minlength=n_voxels)
            for d in range(3)
        ]) / counts[:, np.newaxis]
        voxel_centroids = voxel_centroids.astype(np.float32)

        # DBSCAN sobre centroides (mucho menos puntos)
        db = DBSCAN(
            eps=cfg.cluster_eps,
            min_samples=max(2, cfg.cluster_min_samples // 2),
            n_jobs=-1
        )
        voxel_labels = db.fit_predict(voxel_centroids)

        # Propagar etiquetas de voxel a puntos originales
        cluster_labels_obs = voxel_labels[inverse]

        t_dbscan_end = time.time()

        # --- 3. Filtrar clusters pequeños (vectorizado con bincount) ---
        t_filter = time.time()

        # Contar puntos REALES por cluster usando bincount
        max_label = cluster_labels_obs.max()
        if max_label >= 0:
            # bincount solo funciona con >= 0, separar ruido (-1)
            cluster_sizes = np.bincount(cluster_labels_obs[cluster_labels_obs >= 0],
                                         minlength=max_label + 1)
            # Lookup vectorizado: cada punto → tamaño de su cluster
            point_cluster_size = np.where(
                cluster_labels_obs >= 0,
                cluster_sizes[cluster_labels_obs.clip(0)],
                0
            )
            valid_mask_obs = point_cluster_size >= cfg.cluster_min_pts
        else:
            valid_mask_obs = np.zeros(n_obs, dtype=bool)

        # NO filtramos obs_mask por cluster_min_pts (ver justificación arriba).
        # DBSCAN solo se usa como AGRUPADOR para Stage 4 (cluster_labels).
        # Los obstáculos pequeños/lejanos se preservan en obs_mask.
        obs_mask_new = np.zeros(N, dtype=bool)
        obs_mask_new[obs_indices] = True            # mantener todos los clusterizados
        obs_mask_new[far_obs_indices] = True        # y los lejanos también
        curb_mask = stage2_result.get('curb_mask', np.zeros(N, dtype=bool))
        obs_mask_new |= curb_mask

        # Propagar al array completo
        cluster_labels_full = np.full(N, -1, dtype=np.int32)
        cluster_labels_full[obs_indices] = cluster_labels_obs

        t_filter_end = time.time()

        # --- 4. Métricas y resultado ---
        t_end = time.time()
        timing_ms = (t_end - t_start) * 1000.0

        n_noise = int((cluster_labels_obs == -1).sum())
        n_small_cluster = int((~valid_mask_obs & (cluster_labels_obs >= 0)).sum())
        n_removed = int(obs_mask.sum() - obs_mask_new.sum())

        if max_label >= 0:
            n_clusters_total = int((cluster_sizes > 0).sum())
            n_clusters_valid = int((cluster_sizes >= cfg.cluster_min_pts).sum())
        else:
            n_clusters_total = 0
            n_clusters_valid = 0

        if cfg.verbose:
            print(f"[Stage 3 DBSCAN] {timing_ms:.1f} ms")
            print(f"  Clusters: {n_clusters_total} total | {n_clusters_valid} válidos (>={cfg.cluster_min_pts} pts) | {n_clusters_total - n_clusters_valid} rechazados")
            print(f"  Puntos eliminados: {n_removed} ({100*n_removed/max(n_obs,1):.1f}%) — ruido: {n_noise}, clusters pequeños: {n_small_cluster}")
            print(f"  Tiempos: DBSCAN={1000*(t_dbscan_end-t_dbscan):.0f}ms | filtro={1000*(t_filter_end-t_filter):.0f}ms")

        return {
            **stage2_result,
            'obs_mask': obs_mask_new,
            'cluster_labels': cluster_labels_full,
            'n_clusters': n_clusters_valid,
            'n_clusters_rejected': n_clusters_total - n_clusters_valid,
            'n_noise_removed': n_noise,
            'n_small_cluster_removed': n_small_cluster,
            'n_cluster_total_removed': n_removed,
            'timing_stage3_ms': timing_ms,
            'timing_total_ms': stage2_result.get('timing_total_ms', 0) + timing_ms,
        }

    def stage3_complete(self, points: np.ndarray) -> Dict:
        """
        Pipeline hasta Stage 3: ejecuta Stages 1-2 y filtrado DBSCAN.

        Args:
            points: (N, 3) nube de puntos

        Returns:
            Dict con resultados de Stages 1-3 (obs_mask, cluster_labels, ...)
        """
        stage2_result = self.stage2_complete(points)
        self.last_stage2_result = stage2_result
        return self.stage3_cluster_filtering(points, stage2_result)

    # ========================================
    # STAGE 4: ORIENTED BOUNDING BOXES (OBB)
    # ========================================

    @staticmethod
    def _compute_obb_corners(center: np.ndarray,
                              size: np.ndarray,
                              yaw: float) -> np.ndarray:
        """
        Calcula las 8 esquinas de un OBB en coordenadas globales.

        Convención de esquinas:
            0..3 = cara superior (Z+)
            4..7 = cara inferior (Z-)
            Cada cara: front-right, front-left, back-left, back-right

        Args:
            center: (3,) centro del OBB [x, y, z]
            size:   (3,) dimensiones [dx, dy, dz] (extensión completa)
            yaw:    rotación alrededor de Z (radianes)

        Returns:
            (8, 3) esquinas en coordenadas globales
        """
        dx, dy, dz = size
        # Esquinas en marco local centrado en el origen
        x_corners = np.array([dx, dx, -dx, -dx, dx, dx, -dx, -dx]) / 2.0
        y_corners = np.array([dy, -dy, -dy, dy, dy, -dy, -dy, dy]) / 2.0
        z_corners = np.array([dz, dz, dz, dz, -dz, -dz, -dz, -dz]) / 2.0

        # Matriz de rotación alrededor del eje Z (yaw)
        cos_y = np.cos(yaw)
        sin_y = np.sin(yaw)
        R = np.array([
            [cos_y, -sin_y, 0],
            [sin_y,  cos_y, 0],
            [0,      0,     1],
        ])

        # Aplicar rotación y trasladar al centro
        corners_local = np.stack([x_corners, y_corners, z_corners], axis=0)  # (3, 8)
        corners_rotated = R @ corners_local                                   # (3, 8)
        corners = corners_rotated.T + center                                  # (8, 3)
        return corners.astype(np.float32)

    @staticmethod
    def _symmetry_complete_cluster(points: np.ndarray,
                                    assumed_width: float = 1.8,
                                    min_length: float = 2.5,
                                    max_width: float = 1.2,
                                    min_aspect: float = 1.8,
                                    min_height: float = 0.5,
                                    max_height: float = 2.5) -> Tuple[np.ndarray, bool]:
        """
        Completion por simetría axial vehicular.

        Asumiendo bilateral symmetry de coches/camiones: el LiDAR observa solo
        la cara visible del vehículo (~la mitad cercana al sensor). La cara
        oculta se aproxima reflejando los puntos visibles respecto al eje
        longitudinal del cluster, desplazados al ancho típico del vehículo.

        El cluster solo se completa si pasa los filtros de elegibilidad
        (geometría compatible con vehículo). Otros clusters (peatones, postes,
        edificios) se devuelven sin tocar.

        Filtros de elegibilidad geométrica:
          - Longitudinal > min_length (descarta peatones, postes)
          - Lateral < max_width (debe ser slab estrecho)
          - Aspect ratio (long/lat) > min_aspect (descarta clusters cuadrados)
          - Altura ∈ [min_height, max_height] (descarta edificios, mobiliario fino)

        Args:
            points: (N, 3) puntos del cluster en frame del scan (LiDAR en origen)
            assumed_width: ancho W asumido para el vehículo completo (m)
            min_length, max_width, min_aspect, min_height, max_height: umbrales

        Returns:
            (extended_points, was_completed)
              extended_points: (M, 3) con M ≥ N. Si no se completó, M = N.
              was_completed:   True si se aplicó la reflexión.
        """
        if len(points) < 3:
            return points, False

        # --- 1. PCA en XY (igual que _compute_obb_from_cluster) ---
        xy = points[:, :2]
        centroid_xy = xy.mean(axis=0)
        centered = xy - centroid_xy
        cov = np.cov(centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvecs = eigvecs[:, order]   # col 0 = longitudinal, col 1 = lateral

        # --- 2. Proyección + extensiones ---
        proj = centered @ eigvecs
        length = float(proj[:, 0].max() - proj[:, 0].min())
        width  = float(proj[:, 1].max() - proj[:, 1].min())
        z = points[:, 2]
        height = float(z.max() - z.min())

        # --- 3. Filtros de elegibilidad ---
        if length < min_length:
            return points, False
        if width > max_width:
            return points, False
        if length / max(width, 1e-3) < min_aspect:
            return points, False
        if height < min_height or height > max_height:
            return points, False

        # Si el cluster ya es más ancho que el ancho asumido, no completar
        if width >= assumed_width:
            return points, False

        # --- 4. Determinar dirección "into car" (alejándose del LiDAR) ---
        # El sensor LiDAR está en el origen del frame. La línea de visión va
        # desde origen hacia el centroide del cluster.
        u = centroid_xy / max(np.linalg.norm(centroid_xy), 1e-6)  # (2,) unit vector

        v_lat = eigvecs[:, 1]   # eje lateral en XY
        # Hacer que v_lat apunte "into car" (mismo signo que línea de visión).
        # Si el cluster representa la cara visible (cerca del LiDAR), el lado
        # oculto está MÁS LEJOS → en la dirección u.
        if float(np.dot(v_lat, u)) < 0:
            v_lat = -v_lat

        # --- 5. Translación: visible_points + v_lat * (W_full - w_actual) ---
        # Reflexión a través del centro del coche (ubicado a media anchura
        # del centroide visible en dirección v_lat).
        translation = v_lat * (assumed_width - width)

        # Genera los puntos reflejados de la cara oculta
        mirrored_xy = xy + translation
        mirrored_pts = np.column_stack([mirrored_xy, z])

        extended = np.vstack([points, mirrored_pts])
        return extended, True

    @staticmethod
    def _compute_obb_from_cluster(points: np.ndarray) -> Dict:
        """
        Calcula un OBB para un único cluster de puntos usando PCA en XY.

        Algoritmo:
            1. PCA sobre coordenadas XY → ejes principales (orientación del cluster)
            2. Proyectar puntos en esos ejes → tamaño en cada dirección
            3. Z se obtiene directamente como min/max sin rotación
            4. Yaw = ángulo del primer eigenvector respecto al eje X global

        Args:
            points: (N, 3) puntos del cluster (mínimo 3 puntos)

        Returns:
            Dict con keys: center, size, yaw, corners. None si <3 puntos.
        """
        if len(points) < 3:
            return None

        xy = points[:, :2]
        z = points[:, 2]

        # --- 1. PCA en XY ---
        centroid_xy = xy.mean(axis=0)
        centered = xy - centroid_xy
        cov = np.cov(centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        # Ordenar por varianza descendente (mayor → menor)
        order = np.argsort(eigvals)[::-1]
        eigvecs = eigvecs[:, order]

        # --- 2. Proyectar puntos en los ejes principales ---
        projected = centered @ eigvecs

        # Tamaño en cada eje principal (extensión completa)
        min_proj = projected.min(axis=0)
        max_proj = projected.max(axis=0)
        dx = float(max_proj[0] - min_proj[0])
        dy = float(max_proj[1] - min_proj[1])
        dz = float(z.max() - z.min())

        # --- 3. Centro del OBB ---
        # En coordenadas locales (proyectadas), luego convertir a globales
        center_local = (min_proj + max_proj) / 2.0
        center_xy = centroid_xy + center_local @ eigvecs.T
        center_z = float((z.max() + z.min()) / 2.0)

        # --- 4. Yaw: ángulo del primer eigenvector respecto al eje X ---
        yaw = float(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))

        # --- 5. Calcular las 8 esquinas en coordenadas globales ---
        center = np.array([center_xy[0], center_xy[1], center_z], dtype=np.float32)
        size = np.array([dx, dy, dz], dtype=np.float32)
        corners = LidarPipelineSuite._compute_obb_corners(center, size, yaw)

        return {
            'center': center,
            'size': size,
            'yaw': yaw,
            'corners': corners,
        }

    def stage4_extract_obbs(self,
                             points: np.ndarray,
                             stage3_result: Dict = None) -> List[Dict]:
        """
        Stage 4: extrae Oriented Bounding Boxes (OBB) de los clusters DBSCAN.

        Procesa todos los clusters de forma vectorizada con numpy (sin bucle
        Python por cluster). El PCA 2x2 se calcula analíticamente a partir de
        momentos pre-acumulados con ``np.bincount``, y las extensiones por
        cluster se obtienen con ``np.minimum.reduceat`` / ``np.maximum.reduceat``
        sobre los puntos ordenados por cluster_id.

        Args:
            points:        (N, 3) nube de puntos del frame
            stage3_result: resultado de stage3_complete (si None, se ejecuta)

        Returns:
            Lista de dicts. Cada OBB contiene:
              - cluster_id (int)    ID del cluster DBSCAN del que proviene
              - n_points   (int)    número de puntos del cluster
              - center     (3,)     centro del OBB en coordenadas globales
              - size       (3,)     dimensiones [dx, dy, dz]
              - yaw        (float)  rotación alrededor de Z (radianes)
              - corners    (8, 3)   las 8 esquinas del cubo (lazy)
        """
        if stage3_result is None:
            stage3_result = self.stage3_complete(points)

        cluster_labels = stage3_result.get('cluster_labels', None)
        if cluster_labels is None:
            return []

        cfg = self.config

        # === Ruta rápida C++: si obb_extraction_cpp está disponible y NO se usa
        # symmetry completion, delegamos la extracción al módulo C++.
        # ===
        if HAS_OBB_CPP and not cfg.enable_symmetry_completion:
            pts_f32 = points.astype(np.float32, copy=False)
            labels_i32 = cluster_labels.astype(np.int32, copy=False)
            centers, sizes, yaws, cids, npts, n_elig, n_fd, n_fvmin, n_fvmax = \
                obb_extraction_cpp.extract_obbs(
                    pts_f32, labels_i32,
                    cfg.obb_min_points,
                    float(cfg.obb_filter_max_dim),
                    float(cfg.obb_filter_min_volume),
                    float(cfg.obb_filter_max_volume),
                )
            obbs = []
            for i in range(len(yaws)):
                center = centers[i]
                size = sizes[i]
                yaw = float(yaws[i])
                corners = LidarPipelineSuite._compute_obb_corners(center, size, yaw)
                obbs.append({
                    'cluster_id': int(cids[i]),
                    'n_points': int(npts[i]),
                    'center': center,
                    'size': size,
                    'yaw': yaw,
                    'corners': corners,
                })
            if cfg.verbose and (n_fd + n_fvmin + n_fvmax) > 0:
                print(f"[Stage 4 C++] Filtros de plausibilidad: descartados "
                      f"{n_fd} por max_dim, {n_fvmin} por vol_min, {n_fvmax} por vol_max")
            self._last_n_completed = 0
            self._last_n_eligible_clusters = int(n_elig)
            return obbs

        # === 1. Filtro inicial: solo puntos con cluster_id válido ===
        valid_pt_mask = cluster_labels >= 0   # -1 = ruido DBSCAN
        if not valid_pt_mask.any():
            self._last_n_completed = 0
            self._last_n_eligible_clusters = 0
            return []
        pts_v = points[valid_pt_mask]
        labels_v = cluster_labels[valid_pt_mask]

        # === 2. Conteo por cluster vectorizado ===
        # Re-mapear cluster_ids originales a índices 0..K-1 contiguos
        unique_labels, inverse = np.unique(labels_v, return_inverse=True)
        K = len(unique_labels)
        counts = np.bincount(inverse, minlength=K)

        # Filtrar clusters con suficientes puntos
        cluster_valid = counts >= cfg.obb_min_points
        if not cluster_valid.any():
            self._last_n_completed = 0
            self._last_n_eligible_clusters = 0
            return []

        # === 3. Ruta no vectorizada si symmetry_completion está activo ===
        # (modifica los puntos del cluster antes del PCA → no se puede vectorizar)
        if cfg.enable_symmetry_completion:
            return self._stage4_extract_obbs_legacy(points, stage3_result)

        # === 4. Ordenar puntos por cluster_id para usar reduceat ===
        order = np.argsort(inverse, kind='stable')
        pts_sorted = pts_v[order]
        inverse_sorted = inverse[order]
        boundaries = np.concatenate(([0], np.cumsum(counts[:-1])))

        x = pts_sorted[:, 0]
        y = pts_sorted[:, 1]
        z = pts_sorted[:, 2]

        # === 5. Momentos por cluster (todos a la vez con bincount) ===
        # Pero como pts ya está ordenado, podemos usar reduceat sobre los inicios
        # de cluster. Más rápido que bincount para arrays ya ordenados.
        sum_x = np.add.reduceat(x, boundaries)
        sum_y = np.add.reduceat(y, boundaries)
        sum_xx = np.add.reduceat(x * x, boundaries)
        sum_xy = np.add.reduceat(x * y, boundaries)
        sum_yy = np.add.reduceat(y * y, boundaries)

        n_per = counts.astype(np.float64)
        mean_x = sum_x / n_per
        mean_y = sum_y / n_per

        # Matriz de covarianza 2x2 por cluster (vectorial):
        #     cov_xx = (sum_xx - n * mean_x^2) / (n - 1)  ← ddof=1 estilo np.cov
        ddof = 1.0
        denom = np.maximum(n_per - ddof, 1.0)
        cov_xx = (sum_xx - n_per * mean_x ** 2) / denom
        cov_yy = (sum_yy - n_per * mean_y ** 2) / denom
        cov_xy = (sum_xy - n_per * mean_x * mean_y) / denom

        # === 6. Eigen-decomposición analítica 2x2 (vectorial) ===
        # λ_max = (trace + sqrt(trace² - 4·det)) / 2
        # eigenvector principal: (cov_xy, λ_max - cov_xx) normalizado
        trace = cov_xx + cov_yy
        det = cov_xx * cov_yy - cov_xy ** 2
        disc = np.sqrt(np.maximum(trace * trace * 0.25 - det, 0.0))
        lam_max = trace * 0.5 + disc

        # Eigenvector principal (cubre el caso cov_xy ≈ 0)
        eps = 1e-12
        v1x = lam_max - cov_yy
        v1y = cov_xy
        # Si v1 está cerca de cero (cluster perfectamente alineado al eje X),
        # usar la forma alternativa
        deg_mask = (np.abs(v1x) < eps) & (np.abs(v1y) < eps)
        if deg_mask.any():
            v1x = np.where(deg_mask, 1.0, v1x)
            v1y = np.where(deg_mask, 0.0, v1y)
        v_norm = np.sqrt(v1x ** 2 + v1y ** 2)
        v_norm = np.where(v_norm < eps, 1.0, v_norm)
        e1x = v1x / v_norm     # eje principal X-component
        e1y = v1y / v_norm     # eje principal Y-component

        # Eigenvector secundario (90° rotado)
        e2x = -e1y
        e2y = e1x

        # === 7. Proyectar puntos en los ejes principales (vectorial) ===
        # Para cada punto i en cluster c: proj1[i] = (x_i - mean_x_c) * e1x_c + (y_i - mean_y_c) * e1y_c
        # Usamos inverse_sorted para indexar el eigenvector del cluster correspondiente
        cx_per_pt = mean_x[inverse_sorted]
        cy_per_pt = mean_y[inverse_sorted]
        e1x_pt = e1x[inverse_sorted]
        e1y_pt = e1y[inverse_sorted]
        e2x_pt = e2x[inverse_sorted]
        e2y_pt = e2y[inverse_sorted]

        cx = x - cx_per_pt
        cy = y - cy_per_pt
        proj1 = cx * e1x_pt + cy * e1y_pt
        proj2 = cx * e2x_pt + cy * e2y_pt

        # === 8. min/max por cluster vectorial ===
        min1 = np.minimum.reduceat(proj1, boundaries)
        max1 = np.maximum.reduceat(proj1, boundaries)
        min2 = np.minimum.reduceat(proj2, boundaries)
        max2 = np.maximum.reduceat(proj2, boundaries)
        min_z = np.minimum.reduceat(z, boundaries)
        max_z = np.maximum.reduceat(z, boundaries)

        # === 9. Construcción de dimensiones y centro del OBB (vectorial) ===
        dx_arr = max1 - min1
        dy_arr = max2 - min2
        dz_arr = max_z - min_z

        # Centro: en coordenadas locales + transformación al frame global
        cen_loc1 = (min1 + max1) * 0.5
        cen_loc2 = (min2 + max2) * 0.5
        # center_xy = mean + cen_loc1 * e1 + cen_loc2 * e2
        cen_x = mean_x + cen_loc1 * e1x + cen_loc2 * e2x
        cen_y = mean_y + cen_loc1 * e1y + cen_loc2 * e2y
        cen_z = (min_z + max_z) * 0.5
        yaw_arr = np.arctan2(e1y, e1x)

        # === 10. Filtros de plausibilidad (vectorial) ===
        max_dim = np.maximum(np.maximum(dx_arr, dy_arr), dz_arr)
        volume = dx_arr * dy_arr * dz_arr

        keep_mask = (
            (counts >= cfg.obb_min_points)
            & (max_dim <= cfg.obb_filter_max_dim)
            & (volume >= cfg.obb_filter_min_volume)
            & (volume <= cfg.obb_filter_max_volume)
        )

        # Contadores diagnóstico
        n_filtered_dim = int(np.sum((counts >= cfg.obb_min_points)
                                     & (max_dim > cfg.obb_filter_max_dim)))
        n_filtered_vol_min = int(np.sum((counts >= cfg.obb_min_points)
                                         & (max_dim <= cfg.obb_filter_max_dim)
                                         & (volume < cfg.obb_filter_min_volume)))
        n_filtered_vol_max = int(np.sum((counts >= cfg.obb_min_points)
                                         & (max_dim <= cfg.obb_filter_max_dim)
                                         & (volume > cfg.obb_filter_max_volume)))
        n_eligible_clusters = int(np.sum(counts >= cfg.obb_min_points))

        # === 11. Construir lista de dicts (un solo bucle Python sobre OBBs válidos) ===
        # Los corners se calculan lazy (solo si el usuario accede a ['corners']).
        # Para mantener compatibilidad: pre-calculamos corners (vectorial) o no según
        # convenga; por simplicidad de no romper consumidores, los calculamos aquí
        # pero usando una versión vectorizada simple.
        valid_idx = np.where(keep_mask)[0]
        obbs = []
        for i in valid_idx:
            center = np.array([cen_x[i], cen_y[i], cen_z[i]], dtype=np.float32)
            size = np.array([dx_arr[i], dy_arr[i], dz_arr[i]], dtype=np.float32)
            yaw = float(yaw_arr[i])
            corners = LidarPipelineSuite._compute_obb_corners(center, size, yaw)
            obbs.append({
                'cluster_id': int(unique_labels[i]),
                'n_points': int(counts[i]),
                'center': center,
                'size': size,
                'yaw': yaw,
                'corners': corners,
            })

        if cfg.verbose and (n_filtered_dim + n_filtered_vol_min + n_filtered_vol_max) > 0:
            print(f"[Stage 4] Filtros de plausibilidad: descartados "
                  f"{n_filtered_dim} por max_dim, "
                  f"{n_filtered_vol_min} por vol_min, "
                  f"{n_filtered_vol_max} por vol_max")

        # Diagnósticos accesibles desde tests
        self._last_n_completed = 0   # symmetry deshabilitada en path vectorizado
        self._last_n_eligible_clusters = n_eligible_clusters

        return obbs

    def _stage4_extract_obbs_legacy(self,
                                     points: np.ndarray,
                                     stage3_result: Dict) -> List[Dict]:
        """
        Extracción de OBBs con un bucle Python por cluster.

        Se usa únicamente cuando ``enable_symmetry_completion=True``, ya que la
        completion por simetría modifica los puntos del cluster antes del PCA y
        no se puede vectorizar trivialmente. En el resto de casos se emplea la
        ruta vectorizada de ``stage4_extract_obbs``.
        """
        cluster_labels = stage3_result['cluster_labels']
        unique_labels = np.unique(cluster_labels)
        unique_labels = unique_labels[unique_labels >= 0]

        obbs = []
        cfg = self.config
        n_filtered_dim = 0
        n_filtered_vol_min = 0
        n_filtered_vol_max = 0
        n_completed = 0
        n_eligible_clusters = 0

        for cid in unique_labels:
            mask = cluster_labels == cid
            n = int(mask.sum())
            if n < cfg.obb_min_points:
                continue

            cluster_pts = points[mask]
            n_eligible_clusters += 1

            if cfg.enable_symmetry_completion:
                cluster_pts, was_completed = self._symmetry_complete_cluster(
                    cluster_pts,
                    assumed_width=cfg.sym_assumed_vehicle_width,
                    min_length=cfg.sym_min_length,
                    max_width=cfg.sym_max_width,
                    min_aspect=cfg.sym_min_aspect_ratio,
                    min_height=cfg.sym_min_height,
                    max_height=cfg.sym_max_height,
                )
                if was_completed:
                    n_completed += 1

            obb = self._compute_obb_from_cluster(cluster_pts)
            if obb is None:
                continue

            dx, dy, dz = obb['size']
            volume = float(dx) * float(dy) * float(dz)
            max_dim = max(float(dx), float(dy), float(dz))

            if max_dim > cfg.obb_filter_max_dim:
                n_filtered_dim += 1
                continue
            if volume < cfg.obb_filter_min_volume:
                n_filtered_vol_min += 1
                continue
            if volume > cfg.obb_filter_max_volume:
                n_filtered_vol_max += 1
                continue

            obb['cluster_id'] = int(cid)
            obb['n_points'] = n
            obbs.append(obb)

        if cfg.verbose and (n_filtered_dim + n_filtered_vol_min + n_filtered_vol_max) > 0:
            print(f"[Stage 4 legacy] Filtros: descartados "
                  f"{n_filtered_dim} por max_dim, "
                  f"{n_filtered_vol_min} por vol_min, "
                  f"{n_filtered_vol_max} por vol_max")
        if cfg.verbose and cfg.enable_symmetry_completion:
            print(f"[Stage 4 legacy] Symmetry: {n_completed} clusters completados")

        self._last_n_completed = n_completed
        self._last_n_eligible_clusters = n_eligible_clusters

        return obbs

    def stage4_complete(self, points: np.ndarray) -> Tuple[Dict, List[Dict]]:
        """
        Pipeline completo: ejecuta Stages 1-2-3 y extrae OBBs (Stage 4).

        Es el punto de entrada de más alto nivel del pipeline. Procesa la nube
        completa hasta obtener tanto el dict con los resultados intermedios
        como la lista final de Oriented Bounding Boxes.

        Args:
            points: (N, 3) nube de puntos

        Returns:
            (stage3_result, obbs):
              - stage3_result: dict con obs_mask, cluster_labels, ground_indices...
              - obbs:          lista de OBBs (ver stage4_extract_obbs)
        """
        stage3_result = self.stage3_complete(points)
        obbs = self.stage4_extract_obbs(points, stage3_result)

        if self.config.verbose:
            print(f"[Stage 4] OBBs extraídos: {len(obbs)}")

        return stage3_result, obbs

    # Alias retro-compatible (mantiene compatibilidad con código antiguo)
    def extract_bounding_boxes(self, points: np.ndarray,
                                stage3_result: Dict = None) -> List[Dict]:
        """Alias retro-compatible. Equivale a stage4_extract_obbs."""
        return self.stage4_extract_obbs(points, stage3_result)

    # ========================================
    # UTILIDADES: EGOMOTION Y POSES
    # ========================================

    @staticmethod
    def load_kitti_poses(poses_file: str) -> List[np.ndarray]:
        """
        Carga poses de KITTI desde archivo poses.txt.

        Cada línea contiene 12 valores que representan una matriz de transformación
        3x4 (rotación + traslación) en formato fila. Se reconstruye como matriz
        4x4 homogénea.

        Args:
            poses_file: Ruta al archivo poses.txt

        Returns:
            Lista de matrices 4x4 (una por frame)
        """
        poses = []

        with open(poses_file, 'r') as f:
            for line in f:
                # Parsear 12 valores
                values = [float(x) for x in line.strip().split()]

                if len(values) != 12:
                    raise ValueError(f"Línea de pose inválida: se esperaban 12 valores, se obtuvieron {len(values)}")

                # Convertir a matriz 4x4
                T = np.eye(4, dtype=np.float64)
                T[0, :] = [values[0], values[1], values[2], values[3]]
                T[1, :] = [values[4], values[5], values[6], values[7]]
                T[2, :] = [values[8], values[9], values[10], values[11]]

                poses.append(T)

        return poses

    @staticmethod
    def compute_delta_pose(pose_prev: np.ndarray, pose_current: np.ndarray) -> np.ndarray:
        """
        Calcula la transformación relativa entre dos poses consecutivas.

        En KITTI, pose[i] transforma de world a camera_i. Para transformar
        puntos del frame t-1 al frame t se calcula:
            p_t = T_t^{-1} @ T_{t-1} @ p_{t-1}

        Args:
            pose_prev: Pose del frame anterior (4x4)
            pose_current: Pose del frame actual (4x4)

        Returns:
            delta_pose: Transformación frame t-1 -> frame t (4x4)
        """
        delta_pose = np.linalg.inv(pose_current) @ pose_prev

        return delta_pose

