"""Evaluate whether judgment embeddings support a manifold interpretation."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import trustworthiness
from sklearn.metrics import accuracy_score, average_precision_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors


DEFAULT_VARIANCE_CHECKPOINTS = (2, 5, 10, 20, 50, 100, 128, 256)


def _as_float(value: float | np.floating[Any]) -> float:
    return float(value) if np.isfinite(value) else 0.0


def _sample_indices(size: int, sample_size: int | None, seed: int) -> np.ndarray:
    if sample_size is None or sample_size >= size:
        return np.arange(size)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(size, size=sample_size, replace=False))


def _safe_auprc(y_true: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.0
    return float(average_precision_score(y_true, scores))


def _neighbor_indices(space: np.ndarray, k: int) -> np.ndarray:
    if len(space) <= k:
        raise ValueError(f"k={k} requires more than {k} samples, got {len(space)}")
    model = NearestNeighbors(n_neighbors=k + 1)
    model.fit(space)
    return model.kneighbors(return_distance=False)[:, 1:]


def _factor_labels(items: list[dict[str, Any]], keywords: list[str]) -> np.ndarray:
    lowered = [keyword.lower() for keyword in keywords]
    labels: list[float] = []
    for item in items:
        values = []
        for field in ("concerns", "criteria", "tradeoffs"):
            values.extend(str(value) for value in item.get(field, []))
        text = " ".join(values).lower()
        labels.append(1.0 if any(keyword in text for keyword in lowered) else 0.0)
    return np.asarray(labels, dtype=float)


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator <= 0.0:
        return 0.0
    return float(np.dot(left, right) / denominator)


def pca_intrinsic_dimension(
    z: np.ndarray,
    thresholds: tuple[float, ...] = (0.8, 0.9, 0.95, 0.99),
    seed: int = 13,
) -> dict[str, Any]:
    """Estimate intrinsic dimension from the PCA explained-variance curve."""
    n_components = min(z.shape[0], z.shape[1])
    pca = PCA(n_components=n_components, random_state=seed)
    pca.fit(z)
    ratios = pca.explained_variance_ratio_.astype(float)
    cumulative = np.cumsum(ratios)
    dimensions_by_threshold = {
        str(threshold): int(np.searchsorted(cumulative, threshold, side="left") + 1)
        for threshold in thresholds
        if threshold <= 1.0
    }
    variance_at_dimensions = {
        str(dim): _as_float(cumulative[min(dim, len(cumulative)) - 1])
        for dim in DEFAULT_VARIANCE_CHECKPOINTS
        if dim <= len(cumulative)
    }
    return {
        "n_samples": int(z.shape[0]),
        "original_dimension": int(z.shape[1]),
        "pca_components": int(n_components),
        "explained_variance_ratio": ratios.tolist(),
        "cumulative_explained_variance": cumulative.astype(float).tolist(),
        "dimensions_by_threshold": dimensions_by_threshold,
        "variance_at_dimensions": variance_at_dimensions,
    }


def participation_ratio(z: np.ndarray, seed: int = 13) -> float:
    """Compute the PCA eigenvalue participation ratio."""
    n_components = min(z.shape[0], z.shape[1])
    pca = PCA(n_components=n_components, random_state=seed)
    pca.fit(z)
    eigenvalues = pca.explained_variance_.astype(float)
    denominator = float(np.sum(eigenvalues**2))
    if denominator <= 0.0:
        return 0.0
    return float(np.sum(eigenvalues) ** 2 / denominator)


def mle_intrinsic_dimension(
    z: np.ndarray,
    ks: tuple[int, ...] = (5, 10, 20),
    sample_size: int | None = None,
    seed: int = 13,
) -> dict[str, Any]:
    """Estimate intrinsic dimension with the Levina-Bickel MLE estimator."""
    indices = _sample_indices(len(z), sample_size, seed)
    sample = z[indices]
    estimates: dict[str, float] = {}
    for k in ks:
        if len(sample) <= k:
            continue
        model = NearestNeighbors(n_neighbors=k + 1)
        model.fit(sample)
        distances = model.kneighbors(return_distance=True)[0][:, 1:]
        radius = distances[:, -1]
        inner = distances[:, :-1]
        valid = (radius > 0) & np.all(inner > 0, axis=1)
        if not np.any(valid):
            continue
        logs = np.log(radius[valid, None] / inner[valid])
        local = (k - 1) / np.sum(logs, axis=1)
        local = local[np.isfinite(local) & (local > 0)]
        if len(local):
            estimates[str(k)] = float(np.mean(local))
    return {
        "dimensions_by_k": estimates,
        "dimension_mean": float(np.mean(list(estimates.values()))) if estimates else 0.0,
        "sample_size": int(len(sample)),
    }


def knn_overlap(
    original: np.ndarray,
    transformed: np.ndarray,
    k: int,
    sample_size: int | None = None,
    seed: int = 13,
) -> float:
    """Compute average k-neighborhood overlap between two representations."""
    indices = _sample_indices(len(original), sample_size, seed)
    original_sample = original[indices]
    transformed_sample = transformed[indices]
    original_neighbors = _neighbor_indices(original_sample, k)
    transformed_neighbors = _neighbor_indices(transformed_sample, k)
    overlaps = []
    for left, right in zip(original_neighbors, transformed_neighbors, strict=True):
        overlaps.append(len(set(left.tolist()) & set(right.tolist())) / k)
    return float(np.mean(overlaps)) if overlaps else 0.0


def continuity_score(
    original: np.ndarray,
    transformed: np.ndarray,
    k: int,
    sample_size: int | None = None,
    seed: int = 13,
) -> float:
    """Compute continuity, the dual of trustworthiness for preserved original neighbors."""
    indices = _sample_indices(len(original), sample_size, seed)
    original_sample = original[indices]
    transformed_sample = transformed[indices]
    if len(original_sample) <= k:
        raise ValueError(f"k={k} requires more than {k} samples, got {len(original_sample)}")
    return float(trustworthiness(transformed_sample, original_sample, n_neighbors=k))


def neighborhood_preservation_summary(
    original: np.ndarray,
    transformed_spaces: dict[str, np.ndarray],
    ks: tuple[int, ...] = (5, 10, 20, 50),
    sample_size: int | None = None,
    seed: int = 13,
) -> dict[str, Any]:
    """Summarize kNN overlap, trustworthiness, and continuity for reduced spaces."""
    summary: dict[str, Any] = {}
    for name, transformed in transformed_spaces.items():
        metrics_by_k: dict[str, dict[str, float]] = {}
        for k in ks:
            if len(original) <= k:
                continue
            indices = _sample_indices(len(original), sample_size, seed)
            original_sample = original[indices]
            transformed_sample = transformed[indices]
            metrics_by_k[str(k)] = {
                "knn_overlap": knn_overlap(original, transformed, k, sample_size, seed),
                "trustworthiness": float(
                    trustworthiness(original_sample, transformed_sample, n_neighbors=k)
                ),
                "continuity": continuity_score(original, transformed, k, sample_size, seed),
            }
        summary[name] = metrics_by_k
    return summary


def semantic_factor_probes(
    z: np.ndarray,
    items: list[dict[str, Any]],
    factor_specs: dict[str, list[str]],
    test_size: float = 0.25,
    seed: int = 13,
) -> dict[str, Any]:
    """Train linear probes for weak semantic factors and compare directions with PCs."""
    pca_components = min(10, z.shape[0], z.shape[1])
    pca = PCA(n_components=pca_components, random_state=seed)
    pca.fit(z)
    results: dict[str, Any] = {}
    for factor_name, keywords in factor_specs.items():
        y = _factor_labels(items, keywords)
        positive = int(np.sum(y))
        negative = int(len(y) - positive)
        if positive < 2 or negative < 2:
            results[factor_name] = {
                "skipped": True,
                "reason": "factor needs at least two positive and two negative examples",
                "positive_count": positive,
                "negative_count": negative,
            }
            continue
        stratify = y if min(positive, negative) >= 2 else None
        x_train, x_test, y_train, y_test = train_test_split(
            z,
            y,
            test_size=test_size,
            random_state=seed,
            stratify=stratify,
        )
        if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
            results[factor_name] = {"skipped": True, "reason": "split produced one class"}
            continue
        classifier = LogisticRegression(max_iter=1000)
        classifier.fit(x_train, y_train)
        predictions = classifier.predict(x_test)
        scores = classifier.predict_proba(x_test)[:, 1]
        majority = 1.0 if np.mean(y_train) >= 0.5 else 0.0
        majority_predictions = np.full_like(y_test, majority)
        coefficient = classifier.coef_[0].astype(float)
        pc_cosines = {
            f"pc{index + 1}": _cosine(coefficient, component)
            for index, component in enumerate(pca.components_)
        }
        strongest_pc = max(pc_cosines, key=lambda key: abs(pc_cosines[key])) if pc_cosines else None
        results[factor_name] = {
            "keywords": keywords,
            "positive_count": positive,
            "negative_count": negative,
            "positive_rate": float(np.mean(y)),
            "f1": float(f1_score(y_test, predictions, zero_division=0)),
            "auprc": _safe_auprc(y_test, scores),
            "accuracy": float(accuracy_score(y_test, predictions)),
            "majority_accuracy": float(accuracy_score(y_test, majority_predictions)),
            "coefficient_norm": float(np.linalg.norm(coefficient)),
            "pc_cosines": pc_cosines,
            "strongest_pc_alignment": strongest_pc,
        }
    return results

