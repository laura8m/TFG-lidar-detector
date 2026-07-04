#!/bin/bash
# Configura el entorno para ejecutar el pipeline.
# Uso: source setup_env.sh
#
# Antes de ejecutar, configura las rutas de datos:
#   export KITTI_DATA_ROOT=/ruta/a/datos/kitti
#   export GOOSE_DATA_ROOT=/ruta/a/datos/goose
# O edita config/data_paths.yaml

# Aceleracion C++ (si compilaste cpp/)
if [ -d "cpp/build" ]; then
    export PYTHONPATH=$(pwd)/cpp/build:$PYTHONPATH
    echo "[OK] C++ activado"
else
    echo "[INFO] C++ no compilado (usa Python fallback). Para compilar:"
    echo "       cd cpp && mkdir -p build && cd build"
    echo "       cmake .. -Dpybind11_DIR=\$(python3 -m pybind11 --cmakedir) && make -j4"
fi

# Mitigacion de thread oversubscription entre los modulos OpenMP
# (Patchwork++, curb_detection_cpp, voxel_cluster_cpp). Fijar el numero de
# hilos evita que cada modulo lance los suyos y degrade la latencia.
export OMP_NUM_THREADS=4
echo "[OK] OMP_NUM_THREADS=$OMP_NUM_THREADS (mitigacion oversubscription multi-modulo)"

# Verificar datos
if [ -n "$KITTI_DATA_ROOT" ]; then
    echo "[OK] KITTI_DATA_ROOT=$KITTI_DATA_ROOT"
else
    echo "[AVISO] KITTI_DATA_ROOT no configurado (usara default: ../)"
fi

if [ -n "$GOOSE_DATA_ROOT" ]; then
    echo "[OK] GOOSE_DATA_ROOT=$GOOSE_DATA_ROOT"
else
    echo "[INFO] GOOSE_DATA_ROOT no configurado (GOOSE no disponible)"
fi

# KITTI-360 (tests opcionales: test_kitti360_*.py, test_obb_quality_2d_sweep_kitti360.py).
# Busca kitti360Scripts y dataset en ubicaciones tipicas y los anade automaticamente.
for kitti360_scripts_path in \
    "./kitti360Scripts" \
    "$HOME/kitti360Scripts"; do
    if [ -d "$kitti360_scripts_path/kitti360scripts" ]; then
        export PYTHONPATH=$PYTHONPATH:$kitti360_scripts_path
        echo "[OK] kitti360Scripts en PYTHONPATH: $kitti360_scripts_path"
        break
    fi
done

if [ -z "$KITTI360_DATASET" ]; then
    for kitti360_data_path in \
        "$HOME/KITTI-360" \
        "$HOME/data/KITTI-360"; do
        if [ -d "$kitti360_data_path" ]; then
            export KITTI360_DATASET="$kitti360_data_path"
            echo "[OK] KITTI360_DATASET=$KITTI360_DATASET"
            break
        fi
    done
fi

echo ""
echo "Listo. Ejecuta desde esta carpeta (detector/)."
