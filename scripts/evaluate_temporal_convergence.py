"""Analyze temporal convergence metrics for ICLR review embeddings."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np

from temporal_common import bootstrap_ci, get_paths, load_config, read_csv, resolve_path, shannon_metrics, write_csv, write_json

REPRESENTATIONS = {
    "residualized_zJ": "review_zJ_residualized",
    "raw_zJ": "review_zJ_raw",
    "scibert": "review_scibert",
}


def load_review_data(config: dict[str, Any], sample: str) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """Load review embeddings and metadata for one sample."""
    paths = get_paths(config)
    npz_path = paths.embeddings_dir / f"{sample}_review_embeddings.npz"
    meta_path = paths.embeddings_dir / f"{sample}_review_metadata.csv"
    if not npz_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Missing embedding artifacts for {sample}: {npz_path}, {meta_path}")
    bundle = np.load(npz_path, allow_pickle=True)
    embeddings = {name: np.asarray(bundle[key], dtype=float) for name, key in REPRESENTATIONS.items()}
    metadata = read_csv(meta_path)
    if len(metadata) != next(iter(embeddings.values())).shape[0]:
        raise ValueError("Review metadata row count does not match embeddings.")
    return embeddings, metadata


def euclidean(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Euclidean distance between two vectors."""
    return float(np.linalg.norm(a - b))


def paper_groups(metadata: list[dict[str, Any]]) -> dict[str, list[int]]:
    """Return review indices grouped by paper ID."""
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(metadata):
        groups[str(row.get("paper_id"))].append(index)
    return dict(groups)


def mean_log_review_length(metadata: list[dict[str, Any]], indices: list[int]) -> float:
    """Compute mean log review length for selected reviews."""
    values = []
    for index in indices:
        try:
            values.append(math.log(max(float(metadata[index].get("normalized_review_word_count") or 0), 1.0)))
        except ValueError:
            values.append(0.0)
    return float(np.mean(values)) if values else 0.0


def compute_paper_dispersion(embeddings: dict[str, np.ndarray], metadata: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute within-paper dispersion for papers with exactly three reviews."""
    rows: list[dict[str, Any]] = []
    for paper_id, indices in sorted(paper_groups(metadata).items()):
        if len(indices) != 3:
            continue
        first = metadata[indices[0]]
        row: dict[str, Any] = {
            "year": int(first.get("year")),
            "paper_id": paper_id,
            "forum_id": first.get("forum_id"),
            "review_count": len(indices),
            "decision_binary": first.get("decision_binary") or "unknown",
            "decision_accept": 1 if first.get("decision_binary") == "accept" else 0,
            "mean_log_review_length": mean_log_review_length(metadata, indices),
        }
        for rep_name, matrix in embeddings.items():
            vectors = matrix[indices]
            d01 = euclidean(vectors[0], vectors[1])
            d02 = euclidean(vectors[0], vectors[2])
            d12 = euclidean(vectors[1], vectors[2])
            row[f"H_p_{rep_name}"] = (d01 + d02 + d12) / 3.0
        rows.append(row)
    return rows


def yearly_dispersion_rows(paper_rows: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    """Summarize paper dispersion by year with paper-level bootstrap CI."""
    iterations = int(config.get("analysis", {}).get("bootstrap_iterations", 1000))
    seed = int(config.get("seed", 42))
    rows: list[dict[str, Any]] = []
    years = sorted({int(row["year"]) for row in paper_rows})
    for year in years:
        subset = [row for row in paper_rows if int(row["year"]) == year]
        for rep_name in REPRESENTATIONS:
            values = [float(row[f"H_p_{rep_name}"]) for row in subset]
            ci_low, ci_high = bootstrap_ci(values, iterations, seed + year)
            rows.append(
                {
                    "year": year,
                    "representation": rep_name,
                    "paper_count": len(values),
                    "mean": float(np.mean(values)) if values else float("nan"),
                    "median": float(np.median(values)) if values else float("nan"),
                    "standard_deviation": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                    "bootstrap_ci_low": ci_low,
                    "bootstrap_ci_high": ci_high,
                }
            )
    return rows


def compute_knn_for_year(matrix: np.ndarray, metadata: list[dict[str, Any]], indices: list[int], k: int) -> dict[int, float]:
    """Compute per-review kNN distances excluding same-paper reviews."""
    result: dict[int, float] = {}
    if len(indices) <= k:
        return result
    sub = matrix[indices]
    papers = [metadata[index].get("paper_id") for index in indices]
    distances = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * np.clip(sub @ sub.T, -1.0, 1.0)))
    for local_index, global_index in enumerate(indices):
        candidates = [j for j in range(len(indices)) if j != local_index and papers[j] != papers[local_index]]
        if len(candidates) < k:
            continue
        nearest = sorted(float(distances[local_index, j]) for j in candidates)[:k]
        result[global_index] = float(np.mean(nearest))
    return result


def yearly_knn_rows(embeddings: dict[str, np.ndarray], metadata: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute yearly local concentration with paper-level bootstrap."""
    analysis = config.get("analysis", {})
    ks = [int(analysis.get("knn_primary_k", 10))] + [int(k) for k in analysis.get("knn_robustness_k", [5, 20])]
    ks = sorted(set(ks))
    iterations = int(analysis.get("bootstrap_iterations", 1000))
    seed = int(config.get("seed", 42))
    rows: list[dict[str, Any]] = []
    years = sorted({int(row.get("year")) for row in metadata})
    for year in years:
        year_indices = [index for index, row in enumerate(metadata) if int(row.get("year")) == year]
        for rep_name, matrix in embeddings.items():
            for k in ks:
                per_review = compute_knn_for_year(matrix, metadata, year_indices, k)
                by_paper: dict[str, list[float]] = defaultdict(list)
                for index, value in per_review.items():
                    by_paper[str(metadata[index].get("paper_id"))].append(value)
                paper_values = [float(np.mean(values)) for values in by_paper.values()]
                ci_low, ci_high = bootstrap_ci(paper_values, iterations, seed + year + k)
                rows.append(
                    {
                        "year": year,
                        "representation": rep_name,
                        "k": k,
                        "review_count": len(per_review),
                        "paper_count": len(paper_values),
                        "mean_knn_distance": float(np.mean(paper_values)) if paper_values else float("nan"),
                        "median_knn_distance": float(np.median(paper_values)) if paper_values else float("nan"),
                        "bootstrap_ci_low": ci_low,
                        "bootstrap_ci_high": ci_high,
                    }
                )
    return rows


def split_labels(value: str) -> list[str]:
    """Split semicolon-delimited labels."""
    return [part.strip() for part in str(value or "").split(";") if part.strip()]


def yearly_label_diversity_rows(metadata: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute structured label diversity by year and label family."""
    rare_threshold = int(config.get("analysis", {}).get("rare_label_threshold", 2))
    rows: list[dict[str, Any]] = []
    for year in sorted({int(row.get("year")) for row in metadata}):
        subset = [row for row in metadata if int(row.get("year")) == year]
        for family, column in (("concern", "concerns"), ("criterion", "criteria"), ("tradeoff", "tradeoffs")):
            labels: list[str] = []
            for row in subset:
                labels.extend(sorted(set(split_labels(str(row.get(column) or "")))))
            metrics = shannon_metrics(labels, rare_threshold)
            rows.append({"year": year, "label_family": family, "review_count": len(subset), **metrics})
    return rows


def normal_p_value(t_value: float) -> float:
    """Approximate two-sided p value with a standard normal distribution."""
    normal = NormalDist()
    return float(2.0 * (1.0 - normal.cdf(abs(t_value))))


def fit_ols(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit OLS and return beta, HC3 SE, normal CI, and p-values."""
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    residuals = y - x @ beta
    xtx_inv = np.linalg.pinv(x.T @ x)
    leverage = np.sum((x @ xtx_inv) * x, axis=1)
    hc3 = residuals / np.maximum(1.0 - leverage, 1e-12)
    meat = x.T @ ((hc3**2)[:, None] * x)
    cov = xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    ci = np.column_stack([beta - 1.96 * se, beta + 1.96 * se])
    p = np.asarray([normal_p_value(float(b / s)) if s > 0 else float("nan") for b, s in zip(beta, se, strict=True)])
    return beta, se, ci, p


def regression_rows(paper_rows: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    """Run separate adjusted pre/post and all-year trend models."""
    groups = config.get("groups", {})
    pre = set(int(year) for year in groups.get("pre", []))
    post = set(int(year) for year in groups.get("post", []))
    reference_year = float(config.get("analysis", {}).get("centered_year_reference", 2020))
    rows: list[dict[str, Any]] = []
    model_specs = [
        (
            "pre_post",
            [row for row in paper_rows if int(row["year"]) in pre | post],
            ["intercept", "post", "mean_log_review_length"],
            lambda row: [
                1.0,
                1.0 if int(row["year"]) in post else 0.0,
                float(row.get("mean_log_review_length", 0.0)),
            ],
        ),
        (
            "all_year_trend",
            list(paper_rows),
            ["intercept", "centered_year", "mean_log_review_length"],
            lambda row: [
                1.0,
                float(row["year"]) - reference_year,
                float(row.get("mean_log_review_length", 0.0)),
            ],
        ),
    ]
    for model_name, model_rows, terms, design_row in model_specs:
        if len(model_rows) < 6:
            continue
        x = np.asarray([design_row(row) for row in model_rows], dtype=float)
        for rep_name in REPRESENTATIONS:
            y = np.asarray(
                [float(row[f"H_p_{rep_name}"]) for row in model_rows],
                dtype=float,
            )
            beta, se, ci, p = fit_ols(y, x)
            y_sd = float(np.std(y, ddof=1)) if len(y) > 1 else float("nan")
            pre_mean = float(
                np.mean(
                    [
                        float(row[f"H_p_{rep_name}"])
                        for row in paper_rows
                        if int(row["year"]) in pre
                    ]
                )
            )
            for index, term in enumerate(terms):
                rows.append(
                    {
                        "model": model_name,
                        "representation": rep_name,
                        "term": term,
                        "beta": float(beta[index]),
                        "standard_error": float(se[index]),
                        "ci_low": float(ci[index, 0]),
                        "ci_high": float(ci[index, 1]),
                        "p_value": float(p[index]),
                        "standardized_effect_size": (
                            float(beta[index] / y_sd)
                            if y_sd and math.isfinite(y_sd) and y_sd > 0
                            else float("nan")
                        ),
                        "relative_to_pre_mean": (
                            float(beta[index] / pre_mean)
                            if model_name == "pre_post"
                            and term == "post"
                            and pre_mean != 0
                            else ""
                        ),
                        "paper_count": len(model_rows),
                    }
                )
    return rows


def robustness_rows(paper_rows: list[dict[str, Any]], knn_rows: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute requested robustness summaries."""
    groups = config.get("groups", {})
    pre = set(int(year) for year in groups.get("pre", []))
    post = set(int(year) for year in groups.get("post", []))
    rows: list[dict[str, Any]] = []
    for rep_name in REPRESENTATIONS:
        pre_values = [float(row[f"H_p_{rep_name}"]) for row in paper_rows if int(row["year"]) in pre]
        post_values = [float(row[f"H_p_{rep_name}"]) for row in paper_rows if int(row["year"]) in post]
        rows.append(
            {
                "analysis": "pre_post_median_difference",
                "representation": rep_name,
                "estimate": float(np.median(post_values) - np.median(pre_values)) if pre_values and post_values else float("nan"),
                "n_pre": len(pre_values),
                "n_post": len(post_values),
                "notes": "post minus pre median dispersion",
            }
        )
        for decision in ("accept", "reject"):
            pre_d = [float(row[f"H_p_{rep_name}"]) for row in paper_rows if int(row["year"]) in pre and row.get("decision_binary") == decision]
            post_d = [float(row[f"H_p_{rep_name}"]) for row in paper_rows if int(row["year"]) in post and row.get("decision_binary") == decision]
            rows.append(
                {
                    "analysis": f"{decision}_only_pre_post_mean_difference",
                    "representation": rep_name,
                    "estimate": float(np.mean(post_d) - np.mean(pre_d)) if pre_d and post_d else float("nan"),
                    "n_pre": len(pre_d),
                    "n_post": len(post_d),
                    "notes": "post minus pre mean dispersion",
                }
            )
        before_2020 = [float(row[f"H_p_{rep_name}"]) for row in paper_rows if int(row["year"]) <= 2020]
        after_2020 = [float(row[f"H_p_{rep_name}"]) for row in paper_rows if int(row["year"]) > 2020]
        rows.append(
            {
                "analysis": "placebo_breakpoint_2020_mean_difference",
                "representation": rep_name,
                "estimate": float(np.mean(after_2020) - np.mean(before_2020)) if before_2020 and after_2020 else float("nan"),
                "n_pre": len(before_2020),
                "n_post": len(after_2020),
                "notes": "after 2020 minus through 2020 mean dispersion; no breakpoint search performed",
            }
        )
    for row in knn_rows:
        if int(row.get("k", 0)) in {5, 20}:
            rows.append(
                {
                    "analysis": f"knn_k_{row['k']}",
                    "representation": row["representation"],
                    "estimate": row.get("mean_knn_distance"),
                    "n_pre": "",
                    "n_post": "",
                    "notes": f"year {row['year']}; exact duplicate removal applied in preparation stage",
                }
            )
    return rows


def main() -> None:
    """Run temporal convergence analysis."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/temporal_review_convergence.yaml")
    parser.add_argument("--sample", choices=["pilot", "full"], required=True)
    args = parser.parse_args()

    config = load_config(resolve_path(args.config))
    paths = get_paths(config)
    output_dir = paths.output_dir / args.sample
    output_dir.mkdir(parents=True, exist_ok=True)
    embeddings, metadata = load_review_data(config, args.sample)
    paper_rows = compute_paper_dispersion(embeddings, metadata)
    yearly_disp = yearly_dispersion_rows(paper_rows, config)
    knn = yearly_knn_rows(embeddings, metadata, config)
    diversity = yearly_label_diversity_rows(metadata, config)
    regressions = regression_rows(paper_rows, config)
    robustness = robustness_rows(paper_rows, knn, config)
    write_csv(output_dir / "paper_level_dispersion.csv", paper_rows)
    write_csv(output_dir / "yearly_dispersion.csv", yearly_disp)
    write_csv(output_dir / "yearly_knn_concentration.csv", knn)
    write_csv(output_dir / "yearly_label_diversity.csv", diversity)
    yearly_metrics = yearly_disp + knn + diversity
    write_csv(output_dir / "yearly_metrics.csv", yearly_metrics)
    write_csv(output_dir / "regression_results.csv", regressions)
    write_csv(output_dir / "robustness_results.csv", robustness)
    summary = {
        "sample": args.sample,
        "review_count": len(metadata),
        "paper_count": len(paper_rows),
        "years": sorted({int(row["year"]) for row in paper_rows}),
        "regression_rows": len(regressions),
        "robustness_rows": len(robustness),
    }
    write_json(output_dir / "analysis_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
