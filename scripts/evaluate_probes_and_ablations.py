"""Reproduce the factor-probe, domain-leakage, and objective-ablation results."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_distances
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from representation_io import l2_normalize, read_embedding_bundle, write_json
from scientific_judgment_geometry.evaluation.judgment_probes import (
    deterministic_random_embedding,
)
from scientific_judgment_geometry.evaluation.manifold import (
    neighborhood_preservation_summary,
    pca_intrinsic_dimension,
    semantic_factor_probes,
)


FACTOR_SPECS = {
    "evidence_rigor": ["evidence", "rigor", "rigour", "validity", "statistical", "sample"],
    "novelty_preference": ["novelty", "originality", "innovation", "innovative", "new"],
    "methodology_concern": ["method", "methodology", "design", "analysis", "analytic"],
    "reproducibility_concern": ["reproducibility", "replication", "robustness", "reliability"],
    "impact_orientation": ["impact", "significance", "importance", "utility", "useful"],
}
LABEL_FIELDS = ("concerns", "criteria", "tradeoffs")


def parse_variant(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Use NAME=REPRESENTATION_DIR")
    name, directory = value.split("=", 1)
    if not name or not directory:
        raise argparse.ArgumentTypeError("Use NAME=REPRESENTATION_DIR")
    return name, Path(directory)


def domain_leakage_probe(
    matrix: np.ndarray,
    items: list[dict[str, Any]],
    seed: int,
) -> dict[str, Any]:
    labels = np.asarray([str(item.get("domain", "")) for item in items])
    counts = Counter(labels.tolist())
    valid = {label for label, count in counts.items() if label and count >= 2}
    mask = np.asarray([label in valid for label in labels])
    x = matrix[mask]
    y = labels[mask]
    if len(valid) < 2 or len(y) < 10:
        return {"skipped": True, "reason": "not enough repeated domain labels"}
    stratify = y if min(Counter(y.tolist()).values()) >= 2 else None
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.25,
        random_state=seed,
        stratify=stratify,
    )
    classifier = LogisticRegression(max_iter=1000)
    classifier.fit(x_train, y_train)
    accuracy = float(classifier.score(x_test, y_test))
    majority = Counter(y_train.tolist()).most_common(1)[0][1] / len(y_train)
    return {
        "domain_count": len(valid),
        "sample_count": len(y),
        "accuracy": accuracy,
        "majority_baseline": float(majority),
        "excess_accuracy_over_majority": float(accuracy - majority),
    }


def mean_probe_f1(
    matrix: np.ndarray,
    items: list[dict[str, Any]],
    seed: int,
) -> tuple[float, dict[str, Any]]:
    probes = semantic_factor_probes(matrix, items, FACTOR_SPECS, seed=seed)
    values = [
        float(result["f1"])
        for result in probes.values()
        if not result.get("skipped") and result.get("f1") is not None
    ]
    return float(np.mean(values)) if values else float("nan"), probes


def label_set(item: dict[str, Any], field: str) -> set[str]:
    values = item.get(field, [])
    if values is None:
        return set()
    if isinstance(values, str):
        return {values} if values else set()
    return {str(value) for value in values if str(value)}


def jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def distance_similarity_spearman(
    matrix: np.ndarray,
    items: list[dict[str, Any]],
    sample_size: int,
    pair_count: int,
    seed: int,
) -> float:
    rng = np.random.default_rng(seed)
    if sample_size < len(matrix):
        selected = np.sort(rng.choice(len(matrix), size=sample_size, replace=False))
    else:
        selected = np.arange(len(matrix))
    sample = matrix[selected]
    sampled_items = [items[int(index)] for index in selected]
    left = rng.integers(0, len(sample), size=pair_count)
    right = rng.integers(0, len(sample), size=pair_count)
    same = left == right
    while np.any(same):
        right[same] = rng.integers(0, len(sample), size=int(np.sum(same)))
        same = left == right
    pairs = np.column_stack([left, right]).astype(int)
    distances = np.diag(cosine_distances(sample[pairs[:, 0]], sample[pairs[:, 1]]))
    similarities = np.asarray(
        [
            np.mean(
                [
                    jaccard(
                        label_set(sampled_items[int(i)], field),
                        label_set(sampled_items[int(j)], field),
                    )
                    for field in LABEL_FIELDS
                ]
            )
            for i, j in pairs
        ],
        dtype=float,
    )
    return float(spearmanr(distances, similarities).statistic)


def pca50_knn50(
    matrix: np.ndarray,
    sample_size: int,
    seed: int,
) -> float:
    rng = np.random.default_rng(seed)
    if sample_size < len(matrix):
        indices = np.sort(rng.choice(len(matrix), size=sample_size, replace=False))
        sample = matrix[indices]
    else:
        sample = matrix
    pca50 = PCA(
        n_components=min(50, sample.shape[0], sample.shape[1]),
        random_state=seed,
    ).fit_transform(sample)
    summary = neighborhood_preservation_summary(
        sample,
        {"pca50": pca50},
        ks=(50,),
        sample_size=None,
        seed=seed,
    )
    return float(summary["pca50"]["50"]["knn_overlap"])


def load_representation_directory(
    directory: Path,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]:
    items, raw_z_j, z_d = read_embedding_bundle(directory / "episode_embeddings.jsonl")
    residualized = np.load(directory / "domain_residualized_zj.npy").astype(np.float32)
    raw_scibert = np.load(directory / "raw_scibert.npy").astype(np.float32)
    lengths = {len(items), len(raw_z_j), len(z_d), len(residualized), len(raw_scibert)}
    if len(lengths) != 1:
        raise ValueError(f"Misaligned representation rows in {directory}: {sorted(lengths)}")
    return items, residualized, z_d, raw_scibert


def load_ablation_directory(directory: Path) -> tuple[list[dict[str, Any]], np.ndarray]:
    items, raw_z_j, _z_d = read_embedding_bundle(directory / "episode_embeddings.jsonl")
    residualized = np.load(directory / "domain_residualized_zj.npy").astype(np.float32)
    if len(items) != len(raw_z_j) or len(items) != len(residualized):
        raise ValueError(f"Misaligned ablation rows in {directory}")
    return items, residualized


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-dir", type=Path, required=True)
    parser.add_argument(
        "--variant",
        action="append",
        type=parse_variant,
        default=[],
        help="Ablation representation directory as NAME=PATH; repeat for all variants.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=3000)
    parser.add_argument("--pair-count", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    items, z_j, z_d, raw_scibert = load_representation_directory(args.full_dir)
    representations = {
        "z_J": l2_normalize(z_j),
        "z_D": l2_normalize(z_d),
        "raw_scibert": l2_normalize(raw_scibert),
        "random": deterministic_random_embedding(len(items), z_j.shape[1], args.seed),
    }
    summary: dict[str, Any] = {"representations": {}, "ablations": {}}
    for name, matrix in representations.items():
        probe_mean, probes = mean_probe_f1(matrix, items, args.seed)
        summary["representations"][name] = {
            "mean_factor_probe_f1": probe_mean,
            "factor_probes": probes,
            "domain_leakage": domain_leakage_probe(matrix, items, args.seed),
        }

    variant_inputs = [("full", args.full_dir), *args.variant]
    seen: set[str] = set()
    for name, directory in variant_inputs:
        if name in seen:
            raise ValueError(f"Duplicate variant name: {name}")
        seen.add(name)
        variant_items, variant_z_j = load_ablation_directory(directory)
        if len(variant_items) != len(variant_z_j):
            raise ValueError(f"Misaligned ablation rows for {name}")
        probe_mean, probes = mean_probe_f1(variant_z_j, variant_items, args.seed)
        pca_result = pca_intrinsic_dimension(variant_z_j, seed=args.seed)
        summary["ablations"][name] = {
            "pca95_dimension": pca_result["dimensions_by_threshold"]["0.95"],
            "mean_factor_probe_f1": probe_mean,
            "distance_similarity_spearman": distance_similarity_spearman(
                variant_z_j,
                variant_items,
                min(args.sample_size, len(variant_z_j)),
                min(args.pair_count, 5000),
                args.seed,
            ),
            "pca50_knn50_overlap": pca50_knn50(
                variant_z_j,
                min(args.sample_size, len(variant_z_j)),
                args.seed,
            ),
            "factor_probes": probes,
            "domain_leakage": domain_leakage_probe(
                variant_z_j,
                variant_items,
                args.seed,
            ),
        }
    write_json(args.output, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
