/**
 * Stage 4: OBB extraction acelerada con C++ + Eigen.
 *
 * Para cada cluster del Stage 3 (con etiqueta cluster_id >= 0):
 *   1. Calcula PCA 2x2 analítica sobre coordenadas XY del cluster
 *   2. Proyecta puntos en ejes principales y calcula extensiones (dx, dy)
 *   3. Calcula dz = max(Z) - min(Z)
 *   4. Yaw = atan2 del eigenvector principal
 *   5. Aplica filtros de plausibilidad (min_points, max_dim, min/max_volume)
 *
 * Reemplazo drop-in de stage4_extract_obbs (Python vectorizado) con
 * speedup ×2-3 esperado.
 *
 * Compilar con CMakeLists.txt junto con curb_detection.cpp y voxel_cluster.cpp.
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <Eigen/Dense>
#include <vector>
#include <cmath>
#include <algorithm>

namespace py = pybind11;


/**
 * Extrae OBBs de los clusters del Stage 3.
 *
 * Args:
 *   points:         (N, 3) float32 — nube de puntos del frame
 *   cluster_labels: (N,) int32 — etiqueta de cluster por punto (-1 = ruido)
 *   min_points:     int — puntos mínimos por cluster
 *   max_dim:        float — dimensión máxima en cualquier eje (m)
 *   min_volume:     float — volumen mínimo (m³)
 *   max_volume:     float — volumen máximo (m³)
 *
 * Returns:
 *   tuple de arrays (K = número de OBBs válidos):
 *     centers       (K, 3) float32 — centros de los OBBs
 *     sizes         (K, 3) float32 — dimensiones [dx, dy, dz]
 *     yaws          (K,)   float32 — rotación alrededor de Z
 *     cluster_ids   (K,)   int32 — id del cluster del que proviene
 *     n_points_per  (K,)   int32 — número de puntos del cluster
 *     n_eligible    int — # clusters con >= min_points
 *     n_filtered_dim, n_filtered_vol_min, n_filtered_vol_max int — diagnostics
 */
py::tuple extract_obbs(
    py::array_t<float, py::array::c_style | py::array::forcecast> points_arr,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> labels_arr,
    int min_points,
    float max_dim,
    float min_volume,
    float max_volume
) {
    auto pts = points_arr.unchecked<2>();
    auto labels = labels_arr.unchecked<1>();
    int N = pts.shape(0);

    if (N == 0 || labels.shape(0) != N) {
        std::vector<py::ssize_t> shape_2d = {0, 3};
        std::vector<py::ssize_t> shape_1d = {0};
        py::array_t<float> empty_centers(shape_2d);
        py::array_t<float> empty_sizes(shape_2d);
        py::array_t<float> empty_yaws(shape_1d);
        py::array_t<int32_t> empty_ids(shape_1d);
        py::array_t<int32_t> empty_npts(shape_1d);
        return py::make_tuple(empty_centers, empty_sizes, empty_yaws,
                               empty_ids, empty_npts, 0, 0, 0, 0);
    }

    // === 1. Agrupar índices por cluster_id ===
    // Encontrar el id máximo para dimensionar el vector
    int max_id = -1;
    for (int i = 0; i < N; i++) {
        if (labels(i) > max_id) max_id = labels(i);
    }
    if (max_id < 0) {
        // Ningún cluster válido
        std::vector<py::ssize_t> shape_2d = {0, 3};
        std::vector<py::ssize_t> shape_1d = {0};
        py::array_t<float> empty_centers(shape_2d);
        py::array_t<float> empty_sizes(shape_2d);
        py::array_t<float> empty_yaws(shape_1d);
        py::array_t<int32_t> empty_ids(shape_1d);
        py::array_t<int32_t> empty_npts(shape_1d);
        return py::make_tuple(empty_centers, empty_sizes, empty_yaws,
                               empty_ids, empty_npts, 0, 0, 0, 0);
    }

    int K = max_id + 1;
    std::vector<std::vector<int>> cluster_indices(K);
    for (int i = 0; i < N; i++) {
        int cid = labels(i);
        if (cid >= 0) cluster_indices[cid].push_back(i);
    }

    // Pre-reservar buffers de salida
    std::vector<float> centers_buf;
    std::vector<float> sizes_buf;
    std::vector<float> yaws_buf;
    std::vector<int32_t> ids_buf;
    std::vector<int32_t> npts_buf;
    centers_buf.reserve(K * 3);
    sizes_buf.reserve(K * 3);
    yaws_buf.reserve(K);
    ids_buf.reserve(K);
    npts_buf.reserve(K);

    int n_eligible = 0;
    int n_filtered_dim = 0;
    int n_filtered_vol_min = 0;
    int n_filtered_vol_max = 0;

    // === 2. Para cada cluster, calcular OBB ===
    for (int cid = 0; cid < K; cid++) {
        const auto& idxs = cluster_indices[cid];
        int n = (int)idxs.size();
        if (n < min_points) continue;

        n_eligible++;

        // Calcular momentos para PCA 2x2
        double sum_x = 0, sum_y = 0;
        double sum_xx = 0, sum_xy = 0, sum_yy = 0;
        double min_z = std::numeric_limits<double>::infinity();
        double max_z = -std::numeric_limits<double>::infinity();

        for (int idx : idxs) {
            double x = pts(idx, 0);
            double y = pts(idx, 1);
            double z = pts(idx, 2);
            sum_x += x;
            sum_y += y;
            sum_xx += x * x;
            sum_xy += x * y;
            sum_yy += y * y;
            if (z < min_z) min_z = z;
            if (z > max_z) max_z = z;
        }

        double mean_x = sum_x / n;
        double mean_y = sum_y / n;

        // Covarianza 2x2 con ddof=1 (estilo np.cov)
        double denom = std::max((double)(n - 1), 1.0);
        double cov_xx = (sum_xx - n * mean_x * mean_x) / denom;
        double cov_yy = (sum_yy - n * mean_y * mean_y) / denom;
        double cov_xy = (sum_xy - n * mean_x * mean_y) / denom;

        // Eigen-decomposición analítica 2x2:
        //   λ_max = (trace + sqrt(trace²/4 - det)) ... (forma estable)
        double trace = cov_xx + cov_yy;
        double det = cov_xx * cov_yy - cov_xy * cov_xy;
        double disc = std::sqrt(std::max(trace * trace * 0.25 - det, 0.0));
        double lam_max = trace * 0.5 + disc;

        // Eigenvector principal: (lam_max - cov_yy, cov_xy) normalizado
        double v1x = lam_max - cov_yy;
        double v1y = cov_xy;
        if (std::abs(v1x) < 1e-12 && std::abs(v1y) < 1e-12) {
            v1x = 1.0;
            v1y = 0.0;
        }
        double v_norm = std::sqrt(v1x * v1x + v1y * v1y);
        if (v_norm < 1e-12) v_norm = 1.0;
        double e1x = v1x / v_norm;
        double e1y = v1y / v_norm;
        double e2x = -e1y;
        double e2y = e1x;

        // Proyectar puntos en ejes principales para obtener dx, dy
        double min_p1 = std::numeric_limits<double>::infinity();
        double max_p1 = -std::numeric_limits<double>::infinity();
        double min_p2 = std::numeric_limits<double>::infinity();
        double max_p2 = -std::numeric_limits<double>::infinity();

        for (int idx : idxs) {
            double cx = pts(idx, 0) - mean_x;
            double cy = pts(idx, 1) - mean_y;
            double p1 = cx * e1x + cy * e1y;
            double p2 = cx * e2x + cy * e2y;
            if (p1 < min_p1) min_p1 = p1;
            if (p1 > max_p1) max_p1 = p1;
            if (p2 < min_p2) min_p2 = p2;
            if (p2 > max_p2) max_p2 = p2;
        }

        double dx = max_p1 - min_p1;
        double dy = max_p2 - min_p2;
        double dz = max_z - min_z;

        double center_loc1 = (min_p1 + max_p1) * 0.5;
        double center_loc2 = (min_p2 + max_p2) * 0.5;
        double cx_g = mean_x + center_loc1 * e1x + center_loc2 * e2x;
        double cy_g = mean_y + center_loc1 * e1y + center_loc2 * e2y;
        double cz_g = (max_z + min_z) * 0.5;
        double yaw = std::atan2(e1y, e1x);

        // Filtros de plausibilidad
        double max_d = std::max(std::max(dx, dy), dz);
        double volume = dx * dy * dz;
        if (max_d > max_dim) { n_filtered_dim++; continue; }
        if (volume < min_volume) { n_filtered_vol_min++; continue; }
        if (volume > max_volume) { n_filtered_vol_max++; continue; }

        // Guardar OBB válido
        centers_buf.push_back((float)cx_g);
        centers_buf.push_back((float)cy_g);
        centers_buf.push_back((float)cz_g);
        sizes_buf.push_back((float)dx);
        sizes_buf.push_back((float)dy);
        sizes_buf.push_back((float)dz);
        yaws_buf.push_back((float)yaw);
        ids_buf.push_back(cid);
        npts_buf.push_back(n);
    }

    int K_valid = (int)ids_buf.size();

    // === 3. Construir arrays numpy de salida ===
    std::vector<py::ssize_t> shape_2d_K = {(py::ssize_t)K_valid, 3};
    std::vector<py::ssize_t> shape_1d_K = {(py::ssize_t)K_valid};
    py::array_t<float> centers_arr(shape_2d_K);
    py::array_t<float> sizes_arr(shape_2d_K);
    py::array_t<float> yaws_arr(shape_1d_K);
    py::array_t<int32_t> ids_arr(shape_1d_K);
    py::array_t<int32_t> npts_arr(shape_1d_K);

    if (K_valid > 0) {
        std::memcpy(centers_arr.mutable_data(), centers_buf.data(),
                    centers_buf.size() * sizeof(float));
        std::memcpy(sizes_arr.mutable_data(), sizes_buf.data(),
                    sizes_buf.size() * sizeof(float));
        std::memcpy(yaws_arr.mutable_data(), yaws_buf.data(),
                    yaws_buf.size() * sizeof(float));
        std::memcpy(ids_arr.mutable_data(), ids_buf.data(),
                    ids_buf.size() * sizeof(int32_t));
        std::memcpy(npts_arr.mutable_data(), npts_buf.data(),
                    npts_buf.size() * sizeof(int32_t));
    }

    return py::make_tuple(
        centers_arr, sizes_arr, yaws_arr, ids_arr, npts_arr,
        n_eligible, n_filtered_dim, n_filtered_vol_min, n_filtered_vol_max
    );
}


PYBIND11_MODULE(obb_extraction_cpp, m) {
    m.doc() = "Stage 4 OBB extraction acelerada (C++ + Eigen)";
    m.def("extract_obbs", &extract_obbs,
          py::arg("points"),
          py::arg("cluster_labels"),
          py::arg("min_points") = 10,
          py::arg("max_dim") = 30.0f,
          py::arg("min_volume") = 0.10f,
          py::arg("max_volume") = 500.0f,
          "Extrae OBBs por cluster usando PCA 2x2 analítica.");
}
