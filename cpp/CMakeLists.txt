cmake_minimum_required(VERSION 3.14)
project(curb_detection_cpp)

set(CMAKE_CXX_STANDARD 17)

find_package(pybind11 REQUIRED)

# Eigen3: intentar find_package, si no usar directorio local
find_package(Eigen3 QUIET)
if(NOT Eigen3_FOUND)
    if(DEFINED EIGEN3_INCLUDE_DIR)
        message(STATUS "Using local Eigen3: ${EIGEN3_INCLUDE_DIR}")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/eigen3")
        set(EIGEN3_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/eigen3")
        message(STATUS "Using bundled Eigen3: ${EIGEN3_INCLUDE_DIR}")
    else()
        message(FATAL_ERROR "Eigen3 not found. Install with 'sudo apt install libeigen3-dev' or clone to cpp/eigen3/")
    endif()
endif()

pybind11_add_module(curb_detection_cpp curb_detection.cpp)
if(Eigen3_FOUND)
    target_link_libraries(curb_detection_cpp PRIVATE Eigen3::Eigen)
else()
    target_include_directories(curb_detection_cpp PRIVATE ${EIGEN3_INCLUDE_DIR})
endif()
target_compile_options(curb_detection_cpp PRIVATE -O3 -fopenmp)
target_link_options(curb_detection_cpp PRIVATE -fopenmp)

pybind11_add_module(voxel_cluster_cpp voxel_cluster.cpp)
target_compile_options(voxel_cluster_cpp PRIVATE -O3)

# === Etapa 4: extracción de OBB (acelerador C++) ===
pybind11_add_module(obb_extraction_cpp obb_extraction.cpp)
if(Eigen3_FOUND)
    target_link_libraries(obb_extraction_cpp PRIVATE Eigen3::Eigen)
else()
    target_include_directories(obb_extraction_cpp PRIVATE ${EIGEN3_INCLUDE_DIR})
endif()
target_compile_options(obb_extraction_cpp PRIVATE -O3)
