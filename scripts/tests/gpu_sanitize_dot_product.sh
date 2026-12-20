#!/usr/bin/env bash

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
binary="${1:-${repo_root}/build/cuda-debug/apps/pls_dot_product}"

if [[ ! -x "${binary}" ]]; then
  echo "CUDA dot-product binary is missing or not executable: ${binary}" >&2
  exit 1
fi
if ! command -v compute-sanitizer >/dev/null 2>&1; then
  echo "compute-sanitizer is not available" >&2
  exit 1
fi

for tool in memcheck racecheck initcheck synccheck; do
  echo "Running dot-product Compute Sanitizer ${tool}"
  compute-sanitizer --error-exitcode 99 --tool "${tool}" \
    "${binary}" --backend cuda --n 1009 --threads 1 \
    --threads-per-block 128 --dataset-id sanitizer-n1009
done
