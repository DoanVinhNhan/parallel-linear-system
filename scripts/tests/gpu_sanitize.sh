#!/usr/bin/env bash

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
binary="${1:-${repo_root}/build/cuda-debug/tests/pls_cuda_tests}"

if [[ ! -x "${binary}" ]]; then
  echo "CUDA test binary is missing or not executable: ${binary}" >&2
  exit 1
fi
if ! command -v compute-sanitizer >/dev/null 2>&1; then
  echo "compute-sanitizer is not available" >&2
  exit 1
fi

for tool in memcheck racecheck initcheck synccheck; do
  echo "Running Compute Sanitizer ${tool}"
  compute-sanitizer --error-exitcode 99 --tool "${tool}" "${binary}"
done
