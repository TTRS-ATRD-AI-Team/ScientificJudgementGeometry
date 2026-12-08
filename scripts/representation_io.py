"""I/O and residualization shared by the paper-only evaluation scripts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def read_embedding_bundle(
    path: Path,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    """Read aligned metadata, raw z_J, and z_D from the exported JSONL."""
    items: list[dict[str, Any]] = []
    z_j: list[list[float]] = []
    z_d: list[list[float]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            z_j.append(record.pop("z_J"))
            z_d.append(record.pop("z_D"))
            items.append(record)
    return (
        items,
        np.asarray(z_j, dtype=np.float32),
        np.asarray(z_d, dtype=np.float32),
    )


def fit_domain_residualizer(
    z_j: np.ndarray,
    domains: list[str],
    alpha: float = 1.0,
) -> dict[str, Any]:
    """Fit the paper's one-hot-domain ridge residualizer."""
    domain_ids = sorted(set(domains))
    domain_to_index = {domain: index for index, domain in enumerate(domain_ids)}
    design = np.zeros((len(domains), len(domain_ids)), dtype=float)
    for row, domain in enumerate(domains):
        design[row, domain_to_index[domain]] = 1.0
    model = Ridge(alpha=alpha)
    model.fit(design, z_j)
    return {
        "coef": model.coef_.T.astype(float),
        "intercept": model.intercept_.astype(float),
        "domain_ids": domain_ids,
        "domain_to_index": domain_to_index,
        "alpha": float(alpha),
    }


def apply_domain_residualizer(
    z_j: np.ndarray,
    domains: list[str],
    residualizer: dict[str, Any],
) -> np.ndarray:
    domain_to_index = {
        str(domain): int(index)
        for domain, index in residualizer["domain_to_index"].items()
    }
    unknown = sorted(set(domains) - set(domain_to_index))
    if unknown:
        raise ValueError(f"Residualizer has no coefficients for domains: {unknown}")
    design = np.zeros((len(domains), len(domain_to_index)), dtype=float)
    for row, domain in enumerate(domains):
        design[row, domain_to_index[domain]] = 1.0
    predicted = (
        design @ np.asarray(residualizer["coef"], dtype=float)
        + np.asarray(residualizer["intercept"], dtype=float)
    )
    return l2_normalize(np.asarray(z_j, dtype=float) - predicted)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
