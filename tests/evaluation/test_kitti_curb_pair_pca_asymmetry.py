#!/usr/bin/env python3
"""
Diagnostico de la asimetria entre candidatos top/bot de cada par inter-anillo
del detector de bordillos tras el filtro PCA.

Para cada par <anillo i, anillo i+k> que produce el detector inter-anillo se
analiza cual de sus dos puntos (inferior, lado calzada; superior, lado acera)
supera el filtro de normales por PCA, con el fin de detectar sesgos geometricos
en la deteccion.

Para cada par detectado por el filtro inter-anillo:
  - bot = punto del anillo inferior i (lado calzada)
  - top = punto del anillo superior i+k (lado acera)

Se mide para cada par el resultado tras PCA:
  AMBOS    - los dos puntos del par pasan el filtro angular
  SOLO TOP - solo el punto superior pasa (rechazado el inferior)
  SOLO BOT - solo el inferior pasa (rechazado el superior)
  NINGUNO  - los dos rechazados

Y reporta:
  - Distribucion de los 4 resultados (% sobre total de pares)
  - Distribucion de altura Z absoluta de cada conjunto
  - Distribucion de altura Z respecto al suelo local
  - Distribucion de Δz del par (separa los <15cm, <30cm, <50cm)

Replica la logica del path Python en lidar_pipeline_suite.detect_curbs
para tener acceso completo a los candidatos pre-PCA y post-PCA.

Uso:
    python3 -u tests/evaluation/test_kitti_curb_pair_pca_asymmetry.py --seq 08 --stride 1
"""

import argparse
import os
import sys
import time
from pathlib import Path
from collections import defaultdict

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "cpp" / "build"))
os.environ.setdefault("OMP_NUM_THREADS", "4")

from scipy.spatial import cKDTree

from lidar_pipeline_suite import LidarPipelineSuite, PipelineConfig
from pipeline_params import get_kitti_config
from data_paths import get_scan_file


# -------------------------------------------------------------
# Re-implementa inter-anillo + PCA con metadata por par
# -------------------------------------------------------------
def detect_curbs_with_pair_metadata(points, ground_mask, cfg):
    """
    Versión instrumentada de detect_curbs que devuelve, ademas de la
    mask final, los pares <bot_idx, top_idx, dz, z_bot, z_top> y el
    veredicto del filtro PCA para cada uno.

    Returns:
        pairs: lista de tuples (bot_idx, top_idx, dz, pass_bot, pass_top)
        ground_z_local_per_pair: lista de tuples (gz_local_bot, gz_local_top)
            altura del suelo local (mediana en vecindad 2D de ~2m)
    """
    N = len(points)
    if not np.any(ground_mask):
        return [], []

    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    r_xy = np.sqrt(x ** 2 + y ** 2)
    azimuth = np.arctan2(y, x)
    elevation_deg = np.degrees(np.arctan2(z, r_xy))

    # Filtro de rango maximo
    range_mask = r_xy <= cfg.curb_max_range
    ground_eff = ground_mask & range_mask
    if not np.any(ground_eff):
        return [], []

    # Discretizacion lineal del FOV (sin LUT empirica para simplicidad)
    fov_total = cfg.fov_up_deg - cfg.fov_down_deg
    ring_id = ((elevation_deg - cfg.fov_down_deg) / fov_total * cfg.n_rings).astype(np.int32)
    ring_id = np.clip(ring_id, 0, cfg.n_rings - 1)

    # Agrupar puntos ground por anillo
    ground_idx_all = np.where(ground_eff)[0]
    ground_ring = ring_id[ground_eff]
    ground_az = azimuth[ground_eff]
    ground_z = z[ground_eff]

    n_rings_use = cfg.n_rings
    gap = cfg.curb_ring_gap

    ring_data = {}
    for k in range(n_rings_use):
        mask = ground_ring == k
        if np.sum(mask) >= cfg.curb_min_consecutive:
            idx = ground_idx_all[mask]
            az = ground_az[mask]
            zz = ground_z[mask]
            order = np.argsort(az)
            ring_data[k] = (idx[order], az[order], zz[order])

    # Detectar pares
    pairs_raw = []  # (bot_idx, top_idx, dz)
    for k in range(n_rings_use - gap):
        if k not in ring_data or (k + gap) not in ring_data:
            continue
        idx_k, az_k, z_k = ring_data[k]
        idx_k1, az_k1_sorted, z_k1_sorted = ring_data[k + gap]

        insert_pos = np.searchsorted(az_k1_sorted, az_k)
        insert_pos = np.clip(insert_pos, 0, len(az_k1_sorted) - 1)
        left_pos = np.clip(insert_pos - 1, 0, len(az_k1_sorted) - 1)
        dist_right = np.abs(az_k - az_k1_sorted[insert_pos])
        dist_left = np.abs(az_k - az_k1_sorted[left_pos])
        best_pos = np.where(dist_left < dist_right, left_pos, insert_pos)

        dz = z_k - z_k1_sorted[best_pos]
        adz = np.abs(dz)
        is_curb = (adz >= cfg.curb_height_min) & (adz <= cfg.curb_height_max)

        if np.sum(is_curb) < cfg.curb_min_consecutive:
            continue

        for i in np.where(is_curb)[0]:
            bot_global = int(idx_k[i])
            top_global = int(idx_k1[best_pos[i]])
            # bot/top por convencion: el que tiene z menor es bot, mayor es top
            if z[bot_global] > z[top_global]:
                bot_global, top_global = top_global, bot_global
            pairs_raw.append((bot_global, top_global, float(adz[i])))

    if not pairs_raw:
        return [], []

    # Conjunto unico de candidatos (un punto puede aparecer en varios pares)
    cand_set = set()
    for b, t, _ in pairs_raw:
        cand_set.add(b)
        cand_set.add(t)
    cand_arr = np.array(sorted(cand_set), dtype=np.int32)

    # PCA local sobre puntos ground
    kdtree = cKDTree(points[ground_idx_all])
    _, knn_local = kdtree.query(points[cand_arr], k=cfg.curb_normal_k)
    neighbors_all = points[ground_idx_all[knn_local]]
    centered = neighbors_all - neighbors_all.mean(axis=1, keepdims=True)
    cov_batch = np.einsum('nki,nkj->nij', centered, centered)
    _, eigvecs_batch = np.linalg.eigh(cov_batch)
    normals = eigvecs_batch[:, :, 0]
    angles = np.abs(np.arcsin(np.clip(np.abs(normals[:, 2]), 0, 1))) * 180.0 / np.pi
    pass_pca = angles < cfg.curb_normal_angle_max

    # Mapa idx_global → pass_pca
    cand_pass = {int(idx): bool(pass_pca[i]) for i, idx in enumerate(cand_arr)}

    # Para cada par, veredicto y altura local del suelo
    # Altura local del suelo: P5 de Z en vecindad XY de 2m
    ground_pts_xy = points[ground_idx_all][:, :2]
    kdtree_2d = cKDTree(ground_pts_xy)

    pairs_result = []  # (bot_idx, top_idx, dz, pass_bot, pass_top)
    ground_z_local_per_pair = []  # (gz_local_bot, gz_local_top)

    bot_top_xy = []
    for b, t, dz in pairs_raw:
        bot_top_xy.append(points[b, :2])
        bot_top_xy.append(points[t, :2])
    bot_top_xy = np.array(bot_top_xy)

    # Para cada candidato, encontrar vecinos ground en 2D radio 2m
    # y calcular P5 de Z
    nbr_lists = kdtree_2d.query_ball_point(bot_top_xy, r=2.0)
    gz_local = []
    for nbrs in nbr_lists:
        if len(nbrs) > 0:
            gz_local.append(np.percentile(points[ground_idx_all[nbrs], 2], 5))
        else:
            gz_local.append(np.nan)

    for i, (b, t, dz) in enumerate(pairs_raw):
        pb = cand_pass.get(b, False)
        pt = cand_pass.get(t, False)
        pairs_result.append((b, t, dz, pb, pt))
        ground_z_local_per_pair.append((gz_local[2 * i], gz_local[2 * i + 1]))

    return pairs_result, ground_z_local_per_pair


# -------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seq', default='08')
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--max_frames', type=int, default=None)
    args = parser.parse_args()

    cfg = get_kitti_config()
    cfg.verbose = False
    pipe = LidarPipelineSuite(cfg)

    scan_ids = list(range(0, 99999, args.stride))
    valid_ids = []
    for sid in scan_ids:
        if get_scan_file(args.seq, sid).exists():
            valid_ids.append(sid)
    scan_ids = valid_ids
    if args.max_frames:
        scan_ids = scan_ids[:args.max_frames]

    print("=" * 80)
    print(f"ANALISIS ASIMETRIA TOP/BOT — Etapa 2 curb detector")
    print(f"Secuencia: {args.seq} | Frames: {len(scan_ids)} (stride={args.stride})")
    print("=" * 80, flush=True)

    # Contadores
    n_pairs_total = 0
    n_both = 0
    n_only_top = 0
    n_only_bot = 0
    n_none = 0

    # Alturas
    z_abs_bot_passed = []
    z_abs_top_passed = []
    z_above_bot_passed = []  # altura sobre suelo local
    z_above_top_passed = []
    dz_pair_both = []
    dz_pair_only_top = []
    dz_pair_only_bot = []
    dz_pair_none = []

    t0 = time.time()
    for i, scan_id in enumerate(scan_ids):
        scan_file = get_scan_file(args.seq, scan_id)
        pts = np.fromfile(scan_file, dtype=np.float32).reshape(-1, 4)[:, :3]

        # Stage 1: PW++ + WR
        stage1_result = pipe.stage1_complete(pts)
        ground_mask = np.zeros(len(pts), dtype=bool)
        ground_mask[stage1_result['ground_indices']] = True

        # Inter-anillo + PCA con metadata
        pairs, gz_local = detect_curbs_with_pair_metadata(pts, ground_mask, cfg)

        for (b, t, dz, pb, pt), (gz_b, gz_t) in zip(pairs, gz_local):
            n_pairs_total += 1
            zb = pts[b, 2]
            zt = pts[t, 2]

            if pb and pt:
                n_both += 1
                z_abs_bot_passed.append(zb)
                z_abs_top_passed.append(zt)
                if not np.isnan(gz_b):
                    z_above_bot_passed.append(zb - gz_b)
                if not np.isnan(gz_t):
                    z_above_top_passed.append(zt - gz_t)
                dz_pair_both.append(dz)
            elif pt and not pb:
                n_only_top += 1
                z_abs_top_passed.append(zt)
                if not np.isnan(gz_t):
                    z_above_top_passed.append(zt - gz_t)
                dz_pair_only_top.append(dz)
            elif pb and not pt:
                n_only_bot += 1
                z_abs_bot_passed.append(zb)
                if not np.isnan(gz_b):
                    z_above_bot_passed.append(zb - gz_b)
                dz_pair_only_bot.append(dz)
            else:
                n_none += 1
                dz_pair_none.append(dz)

        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(scan_ids)} frames | {n_pairs_total} pares acumulados", flush=True)

    elapsed = time.time() - t0
    print(f"\n  Procesado en {elapsed:.1f}s\n", flush=True)

    if n_pairs_total == 0:
        print("No se detectaron pares.")
        return

    # ------------------- REPORTE -------------------
    print("=" * 80)
    print("RESULTADO DEL FILTRO PCA POR PAR")
    print("=" * 80)
    print(f"  Total pares (post inter-anillo): {n_pairs_total:,}")
    print(f"")
    p_both = 100.0 * n_both / n_pairs_total
    p_top = 100.0 * n_only_top / n_pairs_total
    p_bot = 100.0 * n_only_bot / n_pairs_total
    p_none = 100.0 * n_none / n_pairs_total
    print(f"  AMBOS pasan PCA  : {n_both:>10,} ({p_both:>5.1f}%)")
    print(f"  SOLO TOP pasa    : {n_only_top:>10,} ({p_top:>5.1f}%)")
    print(f"  SOLO BOT pasa    : {n_only_bot:>10,} ({p_bot:>5.1f}%)")
    print(f"  NINGUNO pasa     : {n_none:>10,} ({p_none:>5.1f}%)")
    print(f"")
    print(f"  Asimetria top vs bot:")
    n_top_passed = n_both + n_only_top
    n_bot_passed = n_both + n_only_bot
    print(f"    TOP aceptados (total)  : {n_top_passed:>10,} ({100.0*n_top_passed/n_pairs_total:>5.1f}% de pares)")
    print(f"    BOT aceptados (total)  : {n_bot_passed:>10,} ({100.0*n_bot_passed/n_pairs_total:>5.1f}% de pares)")
    if n_bot_passed > 0:
        print(f"    Ratio TOP/BOT          : {n_top_passed/n_bot_passed:.2f}x")

    # Distribuciones de altura
    print(f"\n" + "=" * 80)
    print("ALTURA Z ABSOLUTA DE LOS PUNTOS QUE PASAN PCA")
    print("=" * 80)
    if z_abs_top_passed:
        za_top = np.array(z_abs_top_passed)
        print(f"  TOP ({len(za_top):,}): mean {np.mean(za_top):>6.2f}m, mediana {np.median(za_top):>6.2f}m, "
              f"P5 {np.percentile(za_top, 5):>6.2f}m, P95 {np.percentile(za_top, 95):>6.2f}m")
    if z_abs_bot_passed:
        za_bot = np.array(z_abs_bot_passed)
        print(f"  BOT ({len(za_bot):,}): mean {np.mean(za_bot):>6.2f}m, mediana {np.median(za_bot):>6.2f}m, "
              f"P5 {np.percentile(za_bot, 5):>6.2f}m, P95 {np.percentile(za_bot, 95):>6.2f}m")

    print(f"\n" + "=" * 80)
    print("ALTURA SOBRE SUELO LOCAL (z - P5 vecindad 2m) DE LOS QUE PASAN PCA")
    print("=" * 80)
    if z_above_top_passed:
        zh_top = np.array(z_above_top_passed)
        print(f"  TOP ({len(zh_top):,}): mean {np.mean(zh_top):>6.3f}m, mediana {np.median(zh_top):>6.3f}m, "
              f"P5 {np.percentile(zh_top, 5):>6.3f}m, P95 {np.percentile(zh_top, 95):>6.3f}m")
    if z_above_bot_passed:
        zh_bot = np.array(z_above_bot_passed)
        print(f"  BOT ({len(zh_bot):,}): mean {np.mean(zh_bot):>6.3f}m, mediana {np.median(zh_bot):>6.3f}m, "
              f"P5 {np.percentile(zh_bot, 5):>6.3f}m, P95 {np.percentile(zh_bot, 95):>6.3f}m")

    # Δz por veredicto
    print(f"\n" + "=" * 80)
    print("DELTA-Z DEL PAR (cm) POR VEREDICTO PCA")
    print("=" * 80)
    for name, arr in [("AMBOS", dz_pair_both), ("SOLO TOP", dz_pair_only_top),
                       ("SOLO BOT", dz_pair_only_bot), ("NINGUNO", dz_pair_none)]:
        if arr:
            a = np.array(arr) * 100  # cm
            print(f"  {name:<10}: mean {np.mean(a):>5.1f}cm, mediana {np.median(a):>5.1f}cm "
                  f"(P5 {np.percentile(a, 5):>5.1f}, P95 {np.percentile(a, 95):>5.1f})")

    # Veredicto final
    print(f"\n" + "=" * 80)
    print("VEREDICTO")
    print("=" * 80)
    if p_both > 50:
        print(f"  PASAN AMBOS la mayoria del tiempo ({p_both:.1f}%): doble linea efectiva")
    elif p_top > p_bot * 1.5:
        print(f"  ASIMETRIA SIGNIFICATIVA hacia TOP ({p_top:.1f}% vs {p_bot:.1f}%).")
        print(f"  Confirma sesgo geometrico: el detector marca mayoritariamente")
        print(f"  la linea superior (lado acera).")
    elif abs(p_top - p_bot) < 5:
        print(f"  SIMETRICO ({p_top:.1f}% vs {p_bot:.1f}%): pasan top y bot por igual.")
    else:
        print(f"  Asimetria leve: top {p_top:.1f}%, bot {p_bot:.1f}%")


if __name__ == '__main__':
    main()
