# 用途：验证 frozen z_J 是否可由单一全局线性 PCA 子空间充分解释。
"""Run global-linear sufficiency validation experiments for frozen z_J embeddings."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import PolynomialFeatures

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from representation_io import l2_normalize, read_embedding_bundle  # noqa: E402
from scientific_judgment_geometry.evaluation.manifold import (  # noqa: E402
    mle_intrinsic_dimension,
    participation_ratio,
    pca_intrinsic_dimension,
)


class NumpyJSONEncoder(json.JSONEncoder):
    """Convert numpy values into JSON-compatible values."""

    def default(self, obj: Any) -> Any:
        """Return a JSON-compatible representation for numpy values."""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            value = float(obj)
            return value if math.isfinite(value) else None
        return super().default(obj)


def safe_float(value: Any, default: float = 0.0) -> float:
    """Return a finite float, or a default when conversion fails."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def write_json(path: Path, data: Any) -> None:
    """Write a UTF-8 JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, cls=NumpyJSONEncoder) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    """Write UTF-8 CSV rows with stable field ordering."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def sample_indices(size: int, sample_size: int | None, seed: int) -> np.ndarray:
    """Return deterministic sampled row indices."""
    if sample_size is None or sample_size >= size:
        return np.arange(size)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(size, size=sample_size, replace=False))


def load_validated_zj(path: Path) -> np.ndarray:
    """Load and validate the frozen normalized z_J matrix."""
    z = np.load(path)
    if z.ndim != 2:
        raise ValueError(f"Expected a 2-D z_J matrix, got shape {z.shape}")
    if not np.all(np.isfinite(z)):
        raise ValueError("z_J matrix contains non-finite values")
    norms = np.linalg.norm(z, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        print("[WARNING] z_J rows are not exactly L2-normalized; applying row-wise L2 normalization", flush=True)
        z = l2_normalize(z)
    return np.asarray(z, dtype=float)


def load_metadata_count(path: Path) -> int | None:
    """Return metadata row count when the embeddings JSONL is available."""
    if not path.exists():
        return None
    try:
        items, _z_j, _z_d = read_embedding_bundle(path)
    except Exception as exc:  # noqa: BLE001
        print(f"[WARNING] Could not read metadata from {path}: {exc}", flush=True)
        return None
    return len(items)


def pca_reconstruct(pca: PCA, x: np.ndarray, n_components: int) -> np.ndarray:
    """Reconstruct rows with the first n PCA components."""
    components = pca.components_[:n_components]
    centered = x - pca.mean_
    return centered @ components.T @ components + pca.mean_


def reconstruction_metrics(x: np.ndarray, reconstructed: np.ndarray, center: np.ndarray | None = None) -> dict[str, float]:
    """Compute held-out reconstruction error metrics."""
    residual = x - reconstructed
    squared = np.sum(residual**2, axis=1)
    if center is None:
        center = np.mean(x, axis=0, keepdims=True)
    baseline = float(np.linalg.norm(x - center))
    return {
        "mse_mean": safe_float(np.mean(squared)),
        "mse_median": safe_float(np.median(squared)),
        "relative_frobenius_error": safe_float(np.linalg.norm(residual) / max(baseline, 1e-12)),
    }


def global_vs_local_reconstruction(
    z: np.ndarray,
    dims: list[int],
    k_values: list[int],
    test_size: float,
    sample_size: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compare held-out global PCA and local-neighborhood PCA reconstruction."""
    train, test = train_test_split(z, test_size=test_size, random_state=seed, shuffle=True)
    eval_indices = sample_indices(len(test), min(sample_size, len(test)), seed)
    test_eval = test[eval_indices]
    max_components = min(max(dims), train.shape[0], train.shape[1])
    global_pca = PCA(n_components=max_components, random_state=seed)
    global_pca.fit(train)

    rows: list[dict[str, Any]] = []
    global_by_dim: dict[int, dict[str, float]] = {}
    for dim in dims:
        effective_dim = min(dim, max_components)
        reconstructed = pca_reconstruct(global_pca, test_eval, effective_dim)
        metrics = reconstruction_metrics(test_eval, reconstructed, global_pca.mean_)
        global_by_dim[dim] = metrics
        rows.append(
            {
                "method": "global_pca",
                "dimension": dim,
                "effective_dimension": effective_dim,
                "k": "",
                "train_size": len(train),
                "test_size": len(test),
                "evaluated_test_size": len(test_eval),
                "mse_mean": metrics["mse_mean"],
                "mse_median": metrics["mse_median"],
                "relative_frobenius_error": metrics["relative_frobenius_error"],
                "local_global_error_ratio": "",
            }
        )

    neighbor_model = NearestNeighbors(n_neighbors=max(k_values))
    neighbor_model.fit(train)
    neighbors = neighbor_model.kneighbors(test_eval, return_distance=False)
    for k in k_values:
        if k <= 1 or k > len(train):
            continue
        for dim in dims:
            effective_dim = min(dim, k - 1, train.shape[1])
            reconstructed_rows: list[np.ndarray] = []
            for row_index, point in enumerate(test_eval):
                neighborhood = train[neighbors[row_index, :k]]
                pca = PCA(n_components=effective_dim, random_state=seed)
                pca.fit(neighborhood)
                reconstructed_rows.append(pca_reconstruct(pca, point[None, :], effective_dim)[0])
            reconstructed = np.asarray(reconstructed_rows, dtype=float)
            metrics = reconstruction_metrics(
                test_eval,
                reconstructed,
                global_pca.mean_,
            )
            global_error = global_by_dim[dim]["relative_frobenius_error"]
            rows.append(
                {
                    "method": "local_pca",
                    "dimension": dim,
                    "effective_dimension": effective_dim,
                    "k": k,
                    "train_size": len(train),
                    "test_size": len(test),
                    "evaluated_test_size": len(test_eval),
                    "mse_mean": metrics["mse_mean"],
                    "mse_median": metrics["mse_median"],
                    "relative_frobenius_error": metrics["relative_frobenius_error"],
                    "local_global_error_ratio": safe_float(metrics["relative_frobenius_error"] / max(global_error, 1e-12)),
                }
            )
    summary = {
        "train_size": int(len(train)),
        "test_size": int(len(test)),
        "evaluated_test_size": int(len(test_eval)),
        "global_by_dim": global_by_dim,
    }
    return rows, summary


def polynomial_features_for_dim(coords: np.ndarray, dim: int) -> np.ndarray:
    """Create quadratic features, capping pairwise interactions for large coordinate counts."""
    if dim <= 20:
        transformer = PolynomialFeatures(degree=2, include_bias=False)
        return transformer.fit_transform(coords)
    squares = coords**2
    return np.concatenate([coords, squares], axis=1)


def residual_prediction(z: np.ndarray, dims: list[int], test_size: float, seed: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Test whether PCA residuals are predictable from linear or quadratic PCA coordinates."""
    train, test = train_test_split(z, test_size=test_size, random_state=seed, shuffle=True)
    rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {"train_size": int(len(train)), "test_size": int(len(test))}
    max_components = min(max(dims), train.shape[0], train.shape[1])
    pca_full = PCA(n_components=max_components, random_state=seed)
    pca_full.fit(train)

    for dim in dims:
        effective_dim = min(dim, max_components)
        train_coords = pca_full.transform(train)[:, :effective_dim]
        test_coords = pca_full.transform(test)[:, :effective_dim]
        train_reconstructed = pca_reconstruct(pca_full, train, effective_dim)
        test_reconstructed = pca_reconstruct(pca_full, test, effective_dim)
        train_residual = train - train_reconstructed
        test_residual = test - test_reconstructed
        zero_sse = float(np.sum(test_residual**2))
        zero_mse = safe_float(zero_sse / max(len(test), 1))

        linear = Ridge(alpha=1.0)
        linear.fit(train_coords, train_residual)
        linear_pred = linear.predict(test_coords)
        linear_sse = float(np.sum((test_residual - linear_pred) ** 2))

        train_poly = polynomial_features_for_dim(train_coords, effective_dim)
        test_poly = polynomial_features_for_dim(test_coords, effective_dim)
        quadratic = Ridge(alpha=10.0)
        quadratic.fit(train_poly, train_residual)
        quadratic_pred = quadratic.predict(test_poly)
        quadratic_sse = float(np.sum((test_residual - quadratic_pred) ** 2))

        baseline_center = np.mean(train_residual, axis=0, keepdims=True)
        for model_name, sse in (
            ("zero_residual_baseline", zero_sse),
            ("linear_regression", linear_sse),
            ("quadratic_regression", quadratic_sse),
        ):
            row = {
                "dimension": dim,
                "effective_dimension": effective_dim,
                "model": model_name,
                "train_size": len(train),
                "test_size": len(test),
                "residual_mse": safe_float(sse / max(len(test), 1)),
                "residual_relative_frobenius_error": safe_float(math.sqrt(sse) / max(np.linalg.norm(test_residual - baseline_center), 1e-12)),
                "explained_variance_vs_zero": safe_float(1.0 - sse / max(zero_sse, 1e-12)),
                "improvement_over_linear_pca": safe_float((zero_sse - sse) / max(zero_sse, 1e-12)),
                "quadratic_gain_over_linear": "",
            }
            if model_name == "quadratic_regression":
                row["quadratic_gain_over_linear"] = safe_float((linear_sse - quadratic_sse) / max(zero_sse, 1e-12))
            rows.append(row)
        summary[str(dim)] = {
            "zero_mse": zero_mse,
            "linear_explained_variance": safe_float(1.0 - linear_sse / max(zero_sse, 1e-12)),
            "quadratic_explained_variance": safe_float(1.0 - quadratic_sse / max(zero_sse, 1e-12)),
            "quadratic_gain_over_linear": safe_float((linear_sse - quadratic_sse) / max(zero_sse, 1e-12)),
        }
    return rows, summary


def generate_linear_null(z: np.ndarray, signal_rank: int, rng: np.random.Generator, seed: int) -> np.ndarray:
    """Generate a linear-subspace null dataset with matched PCA spectrum and residual noise."""
    n_components = min(z.shape[0], z.shape[1])
    pca = PCA(n_components=n_components, random_state=seed)
    coords = pca.fit_transform(z)
    rank = min(signal_rank, coords.shape[1] - 1)
    signal = coords[:, :rank] @ pca.components_[:rank] + pca.mean_
    residual_eigenvalues = pca.explained_variance_[rank:]
    residual_components = pca.components_[rank:]
    if len(residual_eigenvalues) and len(residual_components):
        noise_coords = rng.normal(size=(len(z), len(residual_eigenvalues))) * np.sqrt(np.maximum(residual_eigenvalues, 0.0))
        noise = noise_coords @ residual_components
    else:
        noise_scale = float(np.std(z - signal))
        noise = rng.normal(scale=noise_scale, size=z.shape)
    return l2_normalize(signal + noise)


def reconstruction_gap_stat(rows: list[dict[str, Any]], dim: int, k: int) -> float:
    """Return global-minus-local relative reconstruction error for one dim and k."""
    global_error = None
    local_error = None
    for row in rows:
        if int(row["dimension"]) != dim:
            continue
        if row["method"] == "global_pca":
            global_error = float(row["relative_frobenius_error"])
        elif row["method"] == "local_pca" and int(row["k"]) == k:
            local_error = float(row["relative_frobenius_error"])
    if global_error is None or local_error is None:
        return 0.0
    return safe_float(global_error - local_error)


def residual_gain_stat(rows: list[dict[str, Any]], dim: int) -> float:
    """Return quadratic gain over linear residual prediction for one dimension."""
    for row in rows:
        if int(row["dimension"]) == dim and row["model"] == "quadratic_regression":
            return safe_float(row.get("quadratic_gain_over_linear", 0.0))
    return 0.0


def linear_null_bootstrap(
    z: np.ndarray,
    real_reconstruction_rows: list[dict[str, Any]],
    real_residual_rows: list[dict[str, Any]],
    dims: list[int],
    k_values: list[int],
    signal_rank: int,
    n_bootstrap: int,
    test_size: float,
    sample_size: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compare real statistics against linear noisy subspace bootstrap datasets."""
    stat_specs: list[tuple[str, int, int | None]] = []
    for dim in [value for value in dims if value in {5, 10, 20}]:
        for k in k_values:
            stat_specs.append(("local_global_gap", dim, k))
    for dim in dims:
        stat_specs.append(("quadratic_residual_gain", dim, None))

    real_values: dict[tuple[str, int, int | None], float] = {}
    for spec in stat_specs:
        stat_name, dim, k = spec
        if stat_name == "local_global_gap":
            real_values[spec] = reconstruction_gap_stat(real_reconstruction_rows, dim, int(k))
        else:
            real_values[spec] = residual_gain_stat(real_residual_rows, dim)

    null_values: dict[tuple[str, int, int | None], list[float]] = {spec: [] for spec in stat_specs}
    bootstrap_rows: list[dict[str, Any]] = []
    bootstrap_dims = sorted({dim for _, dim, _ in stat_specs})

    for bootstrap_index in range(n_bootstrap):
        print(f"null bootstrap {bootstrap_index + 1}/{n_bootstrap}", flush=True)
        draw_rng = np.random.default_rng(seed + 1000 + bootstrap_index)
        z_null = generate_linear_null(
            z,
            signal_rank,
            draw_rng,
            seed + bootstrap_index,
        )
        recon_rows, _ = global_vs_local_reconstruction(
            z_null,
            bootstrap_dims,
            k_values,
            test_size,
            sample_size,
            seed + bootstrap_index,
        )
        residual_rows, _ = residual_prediction(z_null, bootstrap_dims, test_size, seed + bootstrap_index)
        for spec in stat_specs:
            stat_name, dim, k = spec
            if stat_name == "local_global_gap":
                value = reconstruction_gap_stat(recon_rows, dim, int(k))
            else:
                value = residual_gain_stat(residual_rows, dim)
            null_values[spec].append(value)
            bootstrap_rows.append(
                {
                    "bootstrap_index": bootstrap_index,
                    "statistic": stat_name,
                    "dimension": dim,
                    "k": "" if k is None else k,
                    "value": value,
                }
            )

    summary_rows: list[dict[str, Any]] = []
    for spec, values in null_values.items():
        stat_name, dim, k = spec
        array = np.asarray(values, dtype=float)
        real = real_values[spec]
        percentile = safe_float(100.0 * np.mean(array <= real)) if len(array) else 0.0
        p_value = safe_float((1.0 + np.sum(array >= real)) / (len(array) + 1.0)) if len(array) else 1.0
        summary_rows.append(
            {
                "statistic": stat_name,
                "dimension": dim,
                "k": "" if k is None else k,
                "real_value": real,
                "null_mean": safe_float(np.mean(array)),
                "null_std": safe_float(np.std(array)),
                "null_p05": safe_float(np.percentile(array, 5)),
                "null_p50": safe_float(np.percentile(array, 50)),
                "null_p95": safe_float(np.percentile(array, 95)),
                "real_percentile_under_null": percentile,
                "empirical_p_value_greater_equal": p_value,
                "bootstrap_count": len(array),
            }
        )
    return summary_rows, {"bootstrap_rows": bootstrap_rows, "signal_rank": int(signal_rank)}


def choose_conclusion(null_rows: list[dict[str, Any]], reconstruction_rows: list[dict[str, Any]], residual_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Choose conservative final wording from held-out and null-adjusted evidence."""
    gap_rows = [row for row in null_rows if row["statistic"] == "local_global_gap" and int(row["dimension"]) in {5, 10, 20}]
    gain_rows = [row for row in null_rows if row["statistic"] == "quadratic_residual_gain"]
    strong_gap = any(float(row["real_value"]) > 0.02 and float(row["empirical_p_value_greater_equal"]) <= 0.05 for row in gap_rows)
    strong_gain = any(float(row["real_value"]) > 0.01 and float(row["empirical_p_value_greater_equal"]) <= 0.05 for row in gain_rows)
    best_local_ratio = min(
        [float(row["local_global_error_ratio"]) for row in reconstruction_rows if row["method"] == "local_pca"],
        default=1.0,
    )
    best_quadratic_gain = max(
        [float(row["quadratic_gain_over_linear"]) for row in residual_rows if row["model"] == "quadratic_regression"],
        default=0.0,
    )
    if strong_gap and strong_gain:
        label = "B"
        text = "z_J exhibits manifold-like structure: locally low-dimensional neighborhoods connected through smoothly varying directions."
        wording = "The learned judgment space is not fully captured by a single global linear PCA subspace; local linear approximations and nonlinear residual corrections provide null-adjusted evidence for systematic curvature."
    elif best_local_ratio >= 0.95 and best_quadratic_gain <= 0.01:
        label = "A"
        text = "z_J is well described as a low-dimensional linear judgment space."
        wording = "A low-dimensional global PCA approximation accounts for the main structure of the learned judgment space, with no strong held-out evidence for systematic nonlinear correction."
    else:
        label = "C"
        text = "Evidence is insufficient to distinguish linear and nonlinear geometry."
        wording = "The learned judgment space shows low-dimensional structure, but the current evidence is not sufficient to rule out a noisy global linear subspace explanation."
    return {
        "conclusion_label": label,
        "conclusion_text": text,
        "recommended_paper_wording": wording,
        "diagnostics": {
            "strong_local_global_gap": strong_gap,
            "strong_quadratic_gain": strong_gain,
            "best_local_global_error_ratio": best_local_ratio,
            "best_quadratic_gain": best_quadratic_gain,
        },
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zj-path", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dims", type=int, nargs="+", default=[2, 5, 10, 15, 20, 30, 50])
    parser.add_argument("--k-values", type=int, nargs="+", default=[20, 50, 100])
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--sample-size", type=int, default=2000)
    parser.add_argument("--null-bootstrap", type=int, default=100)
    parser.add_argument("--seed", type=int, default=13)
    return parser.parse_args()


def main() -> None:
    """Run all validation experiments and write artifacts."""
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print("loading frozen z_J", flush=True)
    z = load_validated_zj(args.zj_path)
    metadata_count = load_metadata_count(args.embeddings)
    if metadata_count is not None and metadata_count != len(z):
        raise ValueError(f"Metadata row count mismatch: {metadata_count} != {len(z)}")

    print("estimating intrinsic dimension", flush=True)
    pca_intrinsic = pca_intrinsic_dimension(z, seed=args.seed)
    estimated_dim = int(pca_intrinsic["dimensions_by_threshold"].get("0.95", min(20, z.shape[1])))
    intrinsic = {
        "pca": pca_intrinsic,
        "participation_ratio": participation_ratio(z, seed=args.seed),
        "mle": mle_intrinsic_dimension(z, sample_size=min(args.sample_size, len(z)), seed=args.seed),
        "estimated_dimension": estimated_dim,
    }

    print("running global vs local PCA reconstruction", flush=True)
    reconstruction_rows, reconstruction_summary = global_vs_local_reconstruction(
        z,
        args.dims,
        args.k_values,
        args.test_size,
        args.sample_size,
        args.seed,
    )
    write_csv(
        output_dir / "global_vs_local_reconstruction.csv",
        reconstruction_rows,
        [
            "method",
            "dimension",
            "effective_dimension",
            "k",
            "train_size",
            "test_size",
            "evaluated_test_size",
            "mse_mean",
            "mse_median",
            "relative_frobenius_error",
            "local_global_error_ratio",
        ],
    )

    print("running residual predictability", flush=True)
    residual_rows, residual_summary = residual_prediction(z, args.dims, args.test_size, args.seed)
    write_csv(
        output_dir / "residual_prediction.csv",
        residual_rows,
        [
            "dimension",
            "effective_dimension",
            "model",
            "train_size",
            "test_size",
            "residual_mse",
            "residual_relative_frobenius_error",
            "explained_variance_vs_zero",
            "improvement_over_linear_pca",
            "quadratic_gain_over_linear",
        ],
    )

    print("running linear noisy subspace null model", flush=True)
    null_rows, null_details = linear_null_bootstrap(
        z,
        reconstruction_rows,
        residual_rows,
        args.dims,
        args.k_values,
        estimated_dim,
        args.null_bootstrap,
        args.test_size,
        args.sample_size,
        args.seed,
    )
    write_csv(
        output_dir / "null_model_summary.csv",
        null_rows,
        [
            "statistic",
            "dimension",
            "k",
            "real_value",
            "null_mean",
            "null_std",
            "null_p05",
            "null_p50",
            "null_p95",
            "real_percentile_under_null",
            "empirical_p_value_greater_equal",
            "bootstrap_count",
        ],
    )
    write_csv(
        output_dir / "null_model_bootstrap.csv",
        null_details["bootstrap_rows"],
        ["bootstrap_index", "statistic", "dimension", "k", "value"],
    )

    config = {
        "zj_path": str(args.zj_path),
        "embeddings": str(args.embeddings),
        "output_dir": str(output_dir),
        "n_samples": int(len(z)),
        "n_features": int(z.shape[1]),
        "dims": args.dims,
        "k_values": args.k_values,
        "test_size": args.test_size,
        "sample_size": args.sample_size,
        "null_bootstrap": args.null_bootstrap,
        "seed": args.seed,
    }
    conclusion = choose_conclusion(null_rows, reconstruction_rows, residual_rows)
    write_json(
        output_dir / "manifold_validation_results.json",
        {
            "config": config,
            "intrinsic": intrinsic,
            "reconstruction_summary": reconstruction_summary,
            "residual_summary": residual_summary,
            "null_model_summary": null_rows,
            "conclusion": conclusion,
        },
    )
    print(f"wrote manifold validation outputs to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
