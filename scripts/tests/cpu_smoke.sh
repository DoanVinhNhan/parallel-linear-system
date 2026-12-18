#!/usr/bin/env bash

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
dataset_id="${1:-ss-norris-fv1-principal-1024}"
dataset_dir="${repo_root}/data/external/suitesparse/normalized/${dataset_id}"
cache_dir="${repo_root}/data/cache/${dataset_id}"
matrix_file="${cache_dir}/A.f64le.bin"
sequential_binary="${repo_root}/build/cpu-sequential-release/apps/pls_solve"
openmp_binary="${repo_root}/build/cpu-openmp-release/apps/pls_solve"
result_file="$(mktemp "${TMPDIR:-/tmp}/pls-cpu-smoke.XXXXXX.jsonl")"

cleanup() {
  rm -f "${result_file}"
}
trap cleanup EXIT

for required_file in \
  "${dataset_dir}/A.f64le.bin.gz" \
  "${dataset_dir}/b.f64le.bin" \
  "${dataset_dir}/x0.f64le.bin" \
  "${dataset_dir}/x_ref.f64le.bin" \
  "${sequential_binary}" \
  "${openmp_binary}"; do
  if [[ ! -f "${required_file}" ]]; then
    echo "Missing required file: ${required_file}" >&2
    exit 1
  fi
done

mkdir -p "${cache_dir}"
if [[ ! -f "${matrix_file}" || "${dataset_dir}/A.f64le.bin.gz" -nt "${matrix_file}" ]]; then
  gzip -dc "${dataset_dir}/A.f64le.bin.gz" >"${matrix_file}"
fi

n="$(python3 - "${dataset_dir}/metadata.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    print(json.load(stream)["matrix"]["n"])
PY
)"

run_case() {
  local binary="$1"
  local solver="$2"
  local backend="$3"
  local threads="$4"

  "${binary}" \
    --solver "${solver}" \
    --backend "${backend}" \
    --n "${n}" \
    --matrix "${matrix_file}" \
    --rhs "${dataset_dir}/b.f64le.bin" \
    --x0 "${dataset_dir}/x0.f64le.bin" \
    --x-ref "${dataset_dir}/x_ref.f64le.bin" \
    --dataset-id "${dataset_id}" \
    --tol 1e-10 \
    --max-iters 10000 \
    --check-every 10 \
    --block-size 64 \
    --threads "${threads}" | tee -a "${result_file}"
}

for solver in jacobi cg cholesky; do
  run_case "${sequential_binary}" "${solver}" sequential 1
  run_case "${openmp_binary}" "${solver}" openmp 4
done

python3 - "${result_file}" <<'PY'
import json
import math
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    records = [json.loads(line) for line in stream if line.strip()]

if len(records) != 6:
    raise SystemExit(f"expected 6 records, found {len(records)}")

by_case = {(item["solver"], item["backend"]): item for item in records}
expected = {
    (solver, backend)
    for solver in ("jacobi", "cg", "cholesky")
    for backend in ("sequential", "openmp")
}
if set(by_case) != expected:
    raise SystemExit(f"unexpected cases: {sorted(by_case)}")

for key, item in by_case.items():
    if item["status"] != "success":
        raise SystemExit(f"{key} failed with status {item['status']}")
    residual = item["relative_residual_l2"]
    error = item["relative_solution_error_l2"]
    if residual is None or not math.isfinite(residual) or residual > 1.0e-10:
        raise SystemExit(f"{key} has invalid relative residual {residual}")
    if error is None or not math.isfinite(error) or error > 1.0e-9:
        raise SystemExit(f"{key} has invalid relative solution error {error}")

for solver in ("jacobi", "cg"):
    sequential = by_case[(solver, "sequential")]
    openmp = by_case[(solver, "openmp")]
    if sequential["iterations"] != openmp["iterations"]:
        raise SystemExit(
            f"{solver} iteration mismatch: "
            f"{sequential['iterations']} != {openmp['iterations']}"
        )

print("CPU smoke test passed: 6/6 solver/backend cases")
PY
