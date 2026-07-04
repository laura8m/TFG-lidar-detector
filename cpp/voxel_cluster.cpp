/**
 * Clustering por connected components en voxel grid.
 *
 * Reemplaza DBSCAN con clustering O(N) basado en adyacencia de voxels.
 * Dos puntos están en el mismo cluster si sus voxels son vecinos (26-connectivity).
 *
 * Compilar junto con curb_detection.cpp.
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <queue>
#include <cmath>

namespace py = pybind11;

struct VoxelKey {
    int x, y, z;
    bool operator==(const VoxelKey& o) const { return x == o.x && y == o.y && z == o.z; }
};

struct VoxelKeyHash {
    size_t operator()(const VoxelKey& k) const {
        return std::hash<int>()(k.x) ^ (std::hash<int>()(k.y) << 11) ^ (std::hash<int>()(k.z) << 22);
    }
};

/**
 * Clustering por connected components en voxel grid.
 *
 * Args:
 *   points: (N, 3) float32 — puntos obstáculo
 *   voxel_size: tamaño de voxel (m)
 *   min_cluster_pts: mínimo puntos por cluster
 *
 * Returns:
 *   labels: (N,) int32 — cluster ID por punto (-1 = ruido/filtrado)
 *   n_clusters: int — número de clusters válidos
 */
std::tuple<py::array_t<int32_t>, int> voxel_cluster(
    py::array_t<float> points_arr,
    float voxel_size,
    int min_cluster_pts
) {
    auto pts = points_arr.unchecked<2>();
    int N = pts.shape(0);

    // 1. Voxelizar: punto → voxel key
    std::unordered_map<VoxelKey, std::vector<int>, VoxelKeyHash> voxel_map;
    std::vector<VoxelKey> point_voxel(N);

    for (int i = 0; i < N; i++) {
        VoxelKey k;
        k.x = (int)std::floor(pts(i, 0) / voxel_size);
        k.y = (int)std::floor(pts(i, 1) / voxel_size);
        k.z = (int)std::floor(pts(i, 2) / voxel_size);
        point_voxel[i] = k;
        voxel_map[k].push_back(i);
    }

    // 2. Connected components (BFS con 26-connectivity)
    std::unordered_map<VoxelKey, int, VoxelKeyHash> voxel_label;
    int cluster_id = 0;

    for (auto& [key, _] : voxel_map) {
        if (voxel_label.count(key)) continue;

        // BFS
        std::queue<VoxelKey> queue;
        queue.push(key);
        voxel_label[key] = cluster_id;

        while (!queue.empty()) {
            VoxelKey curr = queue.front();
            queue.pop();

            // 26 vecinos
            for (int dx = -1; dx <= 1; dx++) {
                for (int dy = -1; dy <= 1; dy++) {
                    for (int dz = -1; dz <= 1; dz++) {
                        if (dx == 0 && dy == 0 && dz == 0) continue;
                        VoxelKey neighbor = {curr.x + dx, curr.y + dy, curr.z + dz};
                        if (voxel_map.count(neighbor) && !voxel_label.count(neighbor)) {
                            voxel_label[neighbor] = cluster_id;
                            queue.push(neighbor);
                        }
                    }
                }
            }
        }
        cluster_id++;
    }

    // 3. Propagar labels a puntos y contar tamaños
    std::vector<int> cluster_sizes(cluster_id, 0);
    auto labels_arr = py::array_t<int32_t>(N);
    auto labels = labels_arr.mutable_unchecked<1>();

    for (int i = 0; i < N; i++) {
        int cl = voxel_label[point_voxel[i]];
        labels(i) = cl;
        cluster_sizes[cl]++;
    }

    // 4. Filtrar clusters pequeños
    int n_valid = 0;
    std::vector<int> remap(cluster_id, -1);
    for (int c = 0; c < cluster_id; c++) {
        if (cluster_sizes[c] >= min_cluster_pts) {
            remap[c] = n_valid++;
        }
    }

    for (int i = 0; i < N; i++) {
        labels(i) = remap[labels(i)];
    }

    return {labels_arr, n_valid};
}


PYBIND11_MODULE(voxel_cluster_cpp, m) {
    m.doc() = "Clustering por connected components en voxel grid (C++)";
    m.def("voxel_cluster", &voxel_cluster,
          py::arg("points"), py::arg("voxel_size") = 0.45f,
          py::arg("min_cluster_pts") = 5);
}
