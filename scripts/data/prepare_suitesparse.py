#!/usr/bin/env python3
"""Download, normalize, and verify selected SuiteSparse matrices."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import ssl
import sys
import tarfile
import urllib.request
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import scipy
try:
    import certifi
except ImportError:  # Fall back to the interpreter's configured CA store.
    certifi = None
from scipy import sparse
from scipy.io import mmread
from scipy.sparse.linalg import eigsh, spsolve


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = REPO_ROOT / "data/manifests/suitesparse-v1.json"
DEFAULT_DATA_ROOT = REPO_ROOT / "data/external/suitesparse"
SCRIPT_VERSION = 1
CHUNK_TARGET_BYTES = 16 * 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    if manifest.get("schema_version") != 1:
        raise ValueError(f"Unsupported manifest schema: {manifest.get('schema_version')}")
    return manifest


def selected_variants(
    manifest: dict[str, Any], requested_ids: set[str] | None
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    selected: list[tuple[dict[str, Any], dict[str, Any]]] = []
    known_ids: set[str] = set()
    for source in manifest["datasets"]:
        known_ids.add(source["id"])
        for variant in source["variants"]:
            known_ids.add(variant["id"])
            if (
                requested_ids is None
                or source["id"] in requested_ids
                or variant["id"] in requested_ids
            ):
                selected.append((source, variant))
    if requested_ids is not None:
        unknown = requested_ids - known_ids
        if unknown:
            raise ValueError(f"Unknown dataset id(s): {', '.join(sorted(unknown))}")
    return selected


def selected_sources(
    variants: Iterable[tuple[dict[str, Any], dict[str, Any]]]
) -> list[dict[str, Any]]:
    unique: dict[str, dict[str, Any]] = {}
    for source, _ in variants:
        unique[source["id"]] = source
    return list(unique.values())


def archive_path(data_root: Path, source: dict[str, Any]) -> Path:
    return data_root / "raw" / source["archive_file"]


def verify_archive(path: Path, source: dict[str, Any]) -> None:
    actual = sha256_file(path)
    expected = source["archive_sha256"]
    if actual != expected:
        raise ValueError(
            f"Archive checksum mismatch for {source['id']}: "
            f"expected {expected}, got {actual}"
        )


def download_source(
    data_root: Path, source: dict[str, Any], force: bool = False
) -> None:
    destination = archive_path(data_root, source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        verify_archive(destination, source)
        print(f"download: verified cached {source['id']}")
        return

    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(
        source["archive_url"],
        headers={"User-Agent": "parallel-linear-system-data-preparer/1"},
    )
    tls_context = ssl.create_default_context(
        cafile=certifi.where() if certifi is not None else None
    )
    try:
        with urllib.request.urlopen(
            request, timeout=120, context=tls_context
        ) as response:
            with temporary.open("wb") as output:
                shutil.copyfileobj(response, output)
        verify_archive(temporary, source)
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    print(f"download: saved {source['id']} -> {destination.relative_to(REPO_ROOT)}")


def read_matrix_market_member(archive: Path, member_name: str) -> Any:
    with tarfile.open(archive, mode="r:gz") as bundle:
        member = bundle.getmember(member_name)
        extracted = bundle.extractfile(member)
        if extracted is None:
            raise ValueError(f"Cannot read {member_name} from {archive}")
        return mmread(extracted)


def as_csr_float64(value: Any) -> sparse.csr_matrix:
    matrix = sparse.csr_matrix(value, dtype=np.float64)
    matrix.sum_duplicates()
    matrix.sort_indices()
    return matrix


def load_source_matrix(data_root: Path, source: dict[str, Any]) -> sparse.csr_matrix:
    archive = archive_path(data_root, source)
    verify_archive(archive, source)
    matrix = as_csr_float64(
        read_matrix_market_member(archive, source["matrix_member"])
    )
    expected = source["expected"]
    if list(matrix.shape) != [expected["n"], expected["n"]]:
        raise ValueError(
            f"Unexpected shape for {source['id']}: {matrix.shape}, "
            f"expected {expected['n']} square"
        )
    if matrix.nnz != expected["nnz"]:
        raise ValueError(
            f"Unexpected nnz for {source['id']}: {matrix.nnz}, "
            f"expected {expected['nnz']}"
        )
    return matrix


def transform_matrix(
    matrix: sparse.csr_matrix, transform: dict[str, Any]
) -> sparse.csr_matrix:
    transform_type = transform["type"]
    if transform_type == "original":
        return matrix
    if transform_type == "leading_principal":
        n = int(transform["n"])
        if n <= 0 or n > matrix.shape[0]:
            raise ValueError(f"Invalid principal submatrix size: {n}")
        result = matrix[:n, :n].tocsr(copy=True)
        result.eliminate_zeros()
        result.sort_indices()
        return result
    raise ValueError(f"Unsupported transform: {transform_type}")


def relative_symmetry_error(matrix: sparse.csr_matrix) -> float:
    difference = matrix - matrix.T
    if difference.nnz == 0:
        return 0.0
    denominator = float(np.max(np.abs(matrix.data)))
    numerator = float(np.max(np.abs(difference.data)))
    return numerator / denominator if denominator else numerator


def spectral_metrics(matrix: sparse.csr_matrix) -> dict[str, Any]:
    n, m = matrix.shape
    if n != m:
        raise ValueError("Matrix must be square")
    symmetry_error = relative_symmetry_error(matrix)
    diagonal = matrix.diagonal()
    if symmetry_error > 1e-12:
        raise ValueError(f"Matrix is not symmetric: relative error {symmetry_error}")
    if not np.all(np.isfinite(matrix.data)):
        raise ValueError("Matrix contains non-finite values")
    if np.any(diagonal <= 0):
        raise ValueError("Matrix has a non-positive diagonal entry")

    row_abs = np.asarray(np.abs(matrix).sum(axis=1)).ravel()
    off_diagonal_abs = row_abs - np.abs(diagonal)
    margin = np.abs(diagonal) - off_diagonal_abs
    tolerance = 1e-12 * np.maximum(row_abs, 1.0)

    inverse_sqrt_diagonal = sparse.diags(1.0 / np.sqrt(diagonal))
    jacobi_similar = (
        sparse.eye(n, format="csr")
        - inverse_sqrt_diagonal @ matrix @ inverse_sqrt_diagonal
    )
    indices = np.arange(1, n + 1, dtype=np.float64)
    initial = (
        np.sin(np.sqrt(2.0) * indices)
        + np.cos(np.sqrt(3.0) * indices)
        + 0.01 * indices / n
    )
    jacobi_rho = float(
        abs(
            eigsh(
                jacobi_similar,
                k=1,
                which="LM",
                return_eigenvectors=False,
                tol=1e-9,
                maxiter=300_000,
                v0=initial,
            )[0]
        )
    )
    lambda_max = float(
        eigsh(
            matrix,
            k=1,
            which="LA",
            return_eigenvectors=False,
            tol=1e-9,
            maxiter=300_000,
            v0=initial,
        )[0]
    )
    lambda_near_zero = float(
        eigsh(
            matrix,
            k=1,
            sigma=0.0,
            which="LM",
            return_eigenvectors=False,
            tol=1e-9,
            maxiter=300_000,
            v0=initial,
        )[0]
    )
    if lambda_near_zero <= 0:
        raise ValueError(
            f"Matrix is not numerically SPD: eigenvalue near zero {lambda_near_zero}"
        )

    return {
        "n": n,
        "nnz": int(matrix.nnz),
        "density": float(matrix.nnz / (n * n)),
        "symmetry_relative_max": symmetry_error,
        "diagonal_min": float(diagonal.min()),
        "diagonal_max": float(diagonal.max()),
        "strict_diagonal_dominance_fraction": float(np.mean(margin > tolerance)),
        "weak_diagonal_dominance_fraction": float(np.mean(margin >= -tolerance)),
        "lambda_max_estimate": lambda_max,
        "lambda_near_zero_estimate": lambda_near_zero,
        "condition_2_estimate": lambda_max / lambda_near_zero,
        "jacobi_spectral_radius_estimate": jacobi_rho,
        "jacobi_converges_estimate": jacobi_rho < 1.0,
    }


def load_source_rhs(
    data_root: Path, source: dict[str, Any], expected_n: int
) -> np.ndarray:
    member = source.get("rhs_member")
    if member is None:
        raise ValueError(f"{source['id']} does not provide a source right-hand side")
    raw = read_matrix_market_member(archive_path(data_root, source), member)
    if sparse.issparse(raw):
        vector = np.asarray(raw.toarray(), dtype=np.float64).reshape(-1)
    else:
        vector = np.asarray(raw, dtype=np.float64).reshape(-1)
    if vector.size != expected_n:
        raise ValueError(
            f"Unexpected RHS size for {source['id']}: {vector.size}, "
            f"expected {expected_n}"
        )
    return vector


def build_linear_system(
    data_root: Path,
    source: dict[str, Any],
    variant: dict[str, Any],
    matrix: sparse.csr_matrix,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    n = matrix.shape[0]
    rhs_mode = variant["rhs"]["mode"]
    if rhs_mode == "source":
        if variant["transform"]["type"] != "original":
            raise ValueError("Source RHS is only valid for an unmodified matrix")
        b = load_source_rhs(data_root, source, n)
        x_ref = np.asarray(spsolve(matrix.tocsc(), b), dtype=np.float64)
        provenance = {
            "mode": "source",
            "source_member": source["rhs_member"],
            "reference_solution": "SciPy sparse direct solve during preparation",
        }
    elif rhs_mode == "manufactured":
        indices = np.arange(1, n + 1, dtype=np.float64)
        x_ref = (
            1.0
            + 0.25 * np.sin(indices)
            + 0.125 * np.cos(np.sqrt(2.0) * indices)
        )
        b = np.asarray(matrix @ x_ref, dtype=np.float64)
        provenance = {
            "mode": "manufactured",
            "formula": "x[i] = 1 + 0.25*sin(i+1) + 0.125*cos(sqrt(2)*(i+1))",
            "reference_solution": "stored exact input used to compute b=A*x_ref",
        }
    else:
        raise ValueError(f"Unsupported RHS mode: {rhs_mode}")

    x0 = np.zeros(n, dtype=np.float64)
    residual = b - matrix @ x_ref
    b_norm = float(np.linalg.norm(b))
    relative_residual = float(np.linalg.norm(residual) / b_norm) if b_norm else 0.0
    provenance["reference_relative_residual_2"] = relative_residual
    if not np.all(np.isfinite(x_ref)) or relative_residual > 1e-10:
        raise ValueError(
            f"Reference solution validation failed for {variant['id']}: "
            f"relative residual {relative_residual}"
        )
    return b, x_ref, x0, provenance


def row_blocks(matrix: sparse.csr_matrix) -> Iterable[np.ndarray]:
    n = matrix.shape[0]
    rows_per_chunk = max(1, min(256, CHUNK_TARGET_BYTES // (8 * n)))
    for start in range(0, n, rows_per_chunk):
        stop = min(n, start + rows_per_chunk)
        dense = matrix[start:stop].toarray(order="C")
        yield np.asarray(dense, dtype="<f8", order="C")


def dense_logical_sha256(matrix: sparse.csr_matrix) -> tuple[str, int]:
    digest = hashlib.sha256()
    byte_count = 0
    for block in row_blocks(matrix):
        payload = block.tobytes(order="C")
        digest.update(payload)
        byte_count += len(payload)
    return digest.hexdigest(), byte_count


def write_dense_gzip(matrix: sparse.csr_matrix, path: Path) -> dict[str, Any]:
    temporary = path.with_suffix(path.suffix + ".part")
    logical_digest = hashlib.sha256()
    logical_bytes = 0
    try:
        with temporary.open("wb") as raw_output:
            with gzip.GzipFile(
                filename="",
                mode="wb",
                compresslevel=6,
                fileobj=raw_output,
                mtime=0,
            ) as compressed:
                for block in row_blocks(matrix):
                    payload = block.tobytes(order="C")
                    logical_digest.update(payload)
                    logical_bytes += len(payload)
                    compressed.write(payload)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return {
        "path": path.name,
        "compression": "gzip",
        "compressed_bytes": path.stat().st_size,
        "compressed_sha256": sha256_file(path),
        "logical_bytes": logical_bytes,
        "logical_sha256": logical_digest.hexdigest(),
    }


def write_vector(vector: np.ndarray, path: Path) -> dict[str, Any]:
    little_endian = np.asarray(vector, dtype="<f8", order="C")
    temporary = path.with_suffix(path.suffix + ".part")
    try:
        little_endian.tofile(temporary)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return {
        "path": path.name,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "length": int(little_endian.size),
    }


def prepare_variant(
    data_root: Path,
    source: dict[str, Any],
    variant: dict[str, Any],
    force: bool = False,
) -> None:
    output = data_root / "normalized" / variant["id"]
    metadata_path = output / "metadata.json"
    if metadata_path.exists() and not force:
        print(f"prepare: kept existing {variant['id']}")
        return
    output.mkdir(parents=True, exist_ok=True)

    source_matrix = load_source_matrix(data_root, source)
    matrix = transform_matrix(source_matrix, variant["transform"])
    metrics = spectral_metrics(matrix)
    b, x_ref, x0, rhs_provenance = build_linear_system(
        data_root, source, variant, matrix
    )

    matrix_file = write_dense_gzip(matrix, output / "A.f64le.bin.gz")
    b_file = write_vector(b, output / "b.f64le.bin")
    x_ref_file = write_vector(x_ref, output / "x_ref.f64le.bin")
    x0_file = write_vector(x0, output / "x0.f64le.bin")

    metadata = {
        "format_version": 1,
        "dataset_id": variant["id"],
        "description": variant["description"],
        "suite_tags": variant["suite_tags"],
        "source": {
            "collection": "SuiteSparse Matrix Collection",
            "source_id": source["id"],
            "group": source["group"],
            "name": source["name"],
            "page_url": source["page_url"],
            "archive_url": source["archive_url"],
            "archive_file": source["archive_file"],
            "archive_sha256": source["archive_sha256"],
            "matrix_member": source["matrix_member"],
            "license": "CC-BY-4.0",
            "domain": source["domain"],
        },
        "modification": variant["modification"],
        "transform": variant["transform"],
        "matrix": {
            "dtype": "float64",
            "endianness": "little",
            "layout": "row-major",
            "storage": "dense",
            "source_values": "sparse-valued",
            **metrics,
        },
        "linear_system": rhs_provenance,
        "files": {
            "A": matrix_file,
            "b": b_file,
            "x_ref": x_ref_file,
            "x0": x0_file,
        },
        "preparer": {
            "script": "scripts/data/prepare_suitesparse.py",
            "script_version": SCRIPT_VERSION,
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
    }
    temporary_metadata = metadata_path.with_suffix(".json.part")
    with temporary_metadata.open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, sort_keys=True)
        stream.write("\n")
    temporary_metadata.replace(metadata_path)
    print(
        f"prepare: wrote {variant['id']} "
        f"(n={metrics['n']}, rho_J={metrics['jacobi_spectral_radius_estimate']:.6g})"
    )


def verify_gzip_file(
    path: Path, expected_sha256: str, expected_bytes: int
) -> None:
    if sha256_file(path) != expected_sha256:
        raise ValueError(f"Compressed checksum mismatch: {path}")
    logical_digest = hashlib.sha256()
    byte_count = 0
    with gzip.open(path, mode="rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            logical_digest.update(chunk)
            byte_count += len(chunk)
    if byte_count != expected_bytes:
        raise ValueError(
            f"Unexpected decompressed size for {path}: "
            f"{byte_count}, expected {expected_bytes}"
        )
    return logical_digest.hexdigest()


def verify_vector(path: Path, metadata: dict[str, Any], expected_n: int) -> None:
    if path.stat().st_size != metadata["bytes"]:
        raise ValueError(f"Vector size mismatch: {path}")
    if metadata["length"] != expected_n:
        raise ValueError(f"Vector length metadata mismatch: {path}")
    if sha256_file(path) != metadata["sha256"]:
        raise ValueError(f"Vector checksum mismatch: {path}")


def verify_variant(
    data_root: Path,
    source: dict[str, Any],
    variant: dict[str, Any],
) -> None:
    output = data_root / "normalized" / variant["id"]
    with (output / "metadata.json").open("r", encoding="utf-8") as stream:
        metadata = json.load(stream)
    matrix_metadata = metadata["matrix"]
    n = int(matrix_metadata["n"])

    matrix = transform_matrix(
        load_source_matrix(data_root, source), variant["transform"]
    )
    if matrix.shape != (n, n):
        raise ValueError(f"Matrix shape mismatch for {variant['id']}")

    matrix_file = metadata["files"]["A"]
    decompressed_sha = verify_gzip_file(
        output / matrix_file["path"],
        matrix_file["compressed_sha256"],
        matrix_file["logical_bytes"],
    )
    expected_logical_sha, expected_bytes = dense_logical_sha256(matrix)
    if expected_bytes != matrix_file["logical_bytes"]:
        raise ValueError(f"Dense byte count mismatch for {variant['id']}")
    if (
        decompressed_sha != matrix_file["logical_sha256"]
        or expected_logical_sha != matrix_file["logical_sha256"]
    ):
        raise ValueError(f"Dense logical checksum mismatch for {variant['id']}")

    for key in ("b", "x_ref", "x0"):
        verify_vector(output / metadata["files"][key]["path"], metadata["files"][key], n)

    b = np.fromfile(output / metadata["files"]["b"]["path"], dtype="<f8")
    x_ref = np.fromfile(output / metadata["files"]["x_ref"]["path"], dtype="<f8")
    x0 = np.fromfile(output / metadata["files"]["x0"]["path"], dtype="<f8")
    residual = b - matrix @ x_ref
    b_norm = float(np.linalg.norm(b))
    relative_residual = float(np.linalg.norm(residual) / b_norm) if b_norm else 0.0
    if relative_residual > 1e-10:
        raise ValueError(
            f"Reference residual too large for {variant['id']}: {relative_residual}"
        )
    if np.any(x0 != 0):
        raise ValueError(f"Initial guess is not zero for {variant['id']}")
    print(
        f"verify: {variant['id']} ok "
        f"(n={n}, relative residual={relative_residual:.3e})"
    )


def materialize_variant(data_root: Path, variant: dict[str, Any]) -> None:
    source = data_root / "normalized" / variant["id"]
    destination = data_root.parents[1] / "cache" / variant["id"]
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / "A.f64le.bin"
    temporary = output.with_suffix(".bin.part")
    try:
        with gzip.open(source / "A.f64le.bin.gz", "rb") as compressed:
            with temporary.open("wb") as raw:
                shutil.copyfileobj(compressed, raw, length=8 * 1024 * 1024)
        temporary.replace(output)
    finally:
        if temporary.exists():
            temporary.unlink()
    for name in ("b.f64le.bin", "x_ref.f64le.bin", "x0.f64le.bin", "metadata.json"):
        shutil.copy2(source / name, destination / name)
    print(f"materialize: {variant['id']} -> {destination.relative_to(REPO_ROOT)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=("download", "prepare", "verify", "materialize", "all"),
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--id",
        dest="ids",
        action="append",
        help="Source or variant id to process; repeat for multiple ids",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Redownload archives and overwrite normalized bundles",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = load_manifest(args.manifest.resolve())
    data_root = args.data_root.resolve()
    requested = set(args.ids) if args.ids else None
    variants = selected_variants(manifest, requested)
    sources = selected_sources(variants)

    if args.action in ("download", "all"):
        for source in sources:
            download_source(data_root, source, force=args.force)
    if args.action in ("prepare", "all"):
        for source in sources:
            if not archive_path(data_root, source).exists():
                raise FileNotFoundError(
                    f"Missing archive for {source['id']}; run download first"
                )
        for source, variant in variants:
            prepare_variant(data_root, source, variant, force=args.force)
    if args.action in ("verify", "all"):
        for source, variant in variants:
            verify_archive(archive_path(data_root, source), source)
            verify_variant(data_root, source, variant)
    if args.action == "materialize":
        for _, variant in variants:
            materialize_variant(data_root, variant)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
