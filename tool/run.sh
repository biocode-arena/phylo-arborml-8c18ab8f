#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 3 ]; then
    echo "Usage: $0 <msa.fasta> <out.nwk> <threads>" >&2
    exit 2
fi

MSA_PATH="$1"
OUT_PATH="$2"
THREADS="$3"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="${SCRIPT_DIR}/bin/arborml"

if [ ! -x "${BIN}" ]; then
    "${SCRIPT_DIR}/build.sh"
fi

OUT_DIR="$(dirname "${OUT_PATH}")"
mkdir -p "${OUT_DIR}"

exec "${BIN}" "${MSA_PATH}" "${OUT_PATH}" "${THREADS}"
