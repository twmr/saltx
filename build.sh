#!/bin/bash

set -x
set -e

export PETSC_DIR=${CONDA_PREFIX}  # for compiling dolfinx

export DOLFINX_BRANCH=v0.12.0
export UFL_BRANCH=2026.3.0
export FFCX_BRANCH=v0.12.0
export BASIX_BRANCH=v0.12.0

export CMAKE_NUM_PROCESSES=4
export DOLFINX_MODE=complex
export DOLFINX_PRECISION=64
export DOLFINX_CMAKE_CXX_FLAGS="-march=native"
export BUILD_TYPE=Release

# Install UFL
git clone --branch=${UFL_BRANCH} --single-branch --depth=1 https://github.com/fenics/ufl.git && \
    python3 -m pip install ./ufl

# Install basix
git clone --branch=${BASIX_BRANCH} --single-branch https://github.com/fenics/basix.git
cmake -G Ninja -B build-dir-basix \
      -DCMAKE_INSTALL_PREFIX=${CONDA_PREFIX} \
      -DCMAKE_BUILD_TYPE=${BUILD_TYPE} \
      -S ./basix/cpp
cmake --build  build-dir-basix
cmake --install  build-dir-basix
python3 -m pip -v install --check-build-dependencies \
        --config-settings=build-dir=build-dir-basix \
        --config-settings=install.strip=false \
        --config-settings=cmake.build-type=${BUILD_TYPE} \
        --config-settings=cmake.define.CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_NUM_PROCESSES} \
        --no-build-isolation \
        ./basix/python/

# Install FFCx
git clone --branch=${FFCX_BRANCH} --single-branch --depth=1 https://github.com/fenics/ffcx.git && \
    python3 -m pip install ./ffcx

# Install DOLFINx
git clone --branch=${DOLFINX_BRANCH} --single-branch --depth=1 https://github.com/fenics/dolfinx.git
cmake -G Ninja -B build-dir-${DOLFINX_MODE}-${DOLFINX_PRECISION} \
      -DCMAKE_INSTALL_PREFIX=${CONDA_PREFIX} \
      -DCMAKE_BUILD_TYPE=${BUILD_TYPE} \
      -DCMAKE_CXX_FLAGS="${DOLFINX_CMAKE_CXX_FLAGS}" \
      -S ./dolfinx/cpp

cmake --build build-dir-${DOLFINX_MODE}-${DOLFINX_PRECISION}
cmake --install build-dir-${DOLFINX_MODE}-${DOLFINX_PRECISION}
python3 -m pip -v install --check-build-dependencies \
        --config-settings=build-dir="build-${BUILD_TYPE}-${DOLFINX_MODE}-${DOLFINX_PRECISION}" \
        --config-settings=install.strip=false \
        --config-settings=cmake.build-type="${BUILD_TYPE}" \
        --config-settings=cmake.define.CMAKE_CXX_FLAGS="${DOLFINX_CMAKE_CXX_FLAGS}" \
        --config-settings=cmake.define.CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_NUM_PROCESSES} \
        --no-build-isolation \
        ./dolfinx/python/

# now remove all repos
rm -rf ufl ffcx basix
rm -rf build-dir-basix build-dir-complex-64
# needs to be kept s.t. the dolfinx import works ... why?
rm -rf dolfinx

python -c 'import dolfinx'
