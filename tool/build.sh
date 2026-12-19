#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CXX_BIN="${CXX:-g++}"
mkdir -p "${SCRIPT_DIR}/bin"

"${CXX_BIN}" -std=c++17 -O3 -fopenmp -DNDEBUG -Wall -Wextra -Wpedantic \
    -I"${SCRIPT_DIR}/src" \
    "${SCRIPT_DIR}/src/io.cpp" \
    "${SCRIPT_DIR}/src/alignment.cpp" \
    "${SCRIPT_DIR}/src/distance.cpp" \
    "${SCRIPT_DIR}/src/tree.cpp" \
    "${SCRIPT_DIR}/src/model.cpp" \
    "${SCRIPT_DIR}/src/likelihood.cpp" \
    "${SCRIPT_DIR}/src/optimize.cpp" \
    "${SCRIPT_DIR}/src/main.cpp" \
    -o "${SCRIPT_DIR}/bin/arborml" \
    -lm
