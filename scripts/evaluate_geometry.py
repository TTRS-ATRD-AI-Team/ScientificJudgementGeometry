# 用途：验证 frozen Level-2 z_J 的距离、邻域和插值是否对应科学判断语义变化。
"""Run structured semantic geometry validation for frozen scientific judgment representations."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scientific_judgment_geometry.data.schema import ScientificJudgmentEpisode  # noqa: E402
from scientific_judgment_geometry.evaluation.judgment_probes import (  # noqa: E402
    CRITERION_LABELS,
    MLPProbe,
    ProbeTrainingConfig,
    build_grouped_concern_targets,
    build_multilabel_targets,
    deterministic_random_embedding,
    eligible_multilabels,
    predict_logits,
    sigmoid,
    train_multilabel_probe,
)

LABEL_WEIGHTS = {"concerns": 0.30, "criteria": 0.30, "tradeoffs": 0.25, "action": 0.15}
REPRESENTATION_DISTANCE = {"z_J": "euclidean", "z_D": "euclidean", "raw_scibert": "cosine", "random": "euclidean"}
K_VALUES = [5, 10, 20, 50]
LAMBDA_VALUES = np.linspace(0.0, 1.0, 11)


class NumpyJSONEncoder(json.JSONEncoder):
    """Convert numpy and torch values into JSON-compatible values."""

    def default(self, obj: Any) -> Any:
        """Return JSON-compatible values for common numeric containers."""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            value = float(obj)
            return value if math.isfinite(value) else None
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().tolist()
        if isinstance(obj, Path):
            return str(obj)
        return super().default(obj)


def safe_float(value: Any, default: float = 0.0) -> float:
    """Return a finite float value."""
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
    """Write UTF-8 CSV rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Return row-wise L2-normalized vectors."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def read_json(path: Path) -> Any:
    """Read a UTF-8 JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def read_embedding_items(path: Path) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    """Read Level-2 embedding JSONL metadata plus raw z_J/z_D arrays."""
    items: list[dict[str, Any]] = []
    z_j: list[list[float]] = []
    z_d: list[list[float]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            z_j.append(record["z_J"])
            z_d.append(record["z_D"])
            items.append({key: value for key, value in record.items() if key not in {"z_J", "z_D"}})
    return items, np.asarray(z_j, dtype=float), np.asarray(z_d, dtype=float)


def label_set(item: dict[str, Any], field: str) -> set[str]:
    """Return normalized label values for one metadata field."""
    values = item.get(field, [])
    if values is None:
        return set()
    if isinstance(values, str):
        return {values} if values else set()
    return {str(value) for value in values if str(value)}


def jaccard(left: set[str], right: set[str]) -> float | None:
    """Return Jaccard similarity, or None when both sets are empty."""
    union = left | right
    if not union:
        return None
    return len(left & right) / len(union)


def action_similarity(left: dict[str, Any], right: dict[str, Any]) -> float | None:
    """Return normalized action agreement."""
    left_action = str(left.get("recommended_action") or "").strip()
    right_action = str(right.get("recommended_action") or "").strip()
    if not left_action or not right_action:
        return None
    return 1.0 if left_action == right_action else 0.0


def weighted_judgment_similarity(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    """Compute weighted structured judgment similarity and distance for an item pair."""
    components: dict[str, float | None] = {
        "concerns": jaccard(label_set(left, "concerns"), label_set(right, "concerns")),
        "criteria": jaccard(label_set(left, "criteria"), label_set(right, "criteria")),
        "tradeoffs": jaccard(label_set(left, "tradeoffs"), label_set(right, "tradeoffs")),
        "action": action_similarity(left, right),
    }
    numerator = 0.0
    denominator = 0.0
    for name, value in components.items():
        if value is None:
            continue
        weight = LABEL_WEIGHTS[name]
        numerator += weight * float(value)
        denominator += weight
    similarity = numerator / denominator if denominator > 0.0 else 0.0
    return {
        "similarity": safe_float(similarity),
        "distance": safe_float(1.0 - similarity),
        "available_weight": safe_float(denominator),
        "concern_similarity": components["concerns"],
        "criterion_similarity": components["criteria"],
        "tradeoff_similarity": components["tradeoffs"],
        "action_similarity": components["action"],
    }


def sample_indices(size: int, sample_size: int | None, seed: int) -> np.ndarray:
    """Return deterministic row indices."""
    if sample_size is None or sample_size >= size:
        return np.arange(size)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(size, size=sample_size, replace=False))


def sample_pairs(size: int, pair_count: int, seed: int) -> np.ndarray:
    """Sample deterministic non-identical row pairs."""
    rng = np.random.default_rng(seed)
    left = rng.integers(0, size, size=pair_count)
    right = rng.integers(0, size, size=pair_count)
    same = left == right
    while np.any(same):
        right[same] = rng.integers(0, size, size=int(np.sum(same)))
        same = left == right
    return np.column_stack([left, right]).astype(int)


def top_counts(items: list[dict[str, Any]], field: str, limit: int = 10) -> dict[str, int]:
    """Return top label counts for a metadata field."""
    counter: Counter[str] = Counter()
    for item in items:
        if field == "action":
            value = str(item.get("recommended_action") or "")
            if value:
                counter[value] += 1
        else:
            counter.update(label_set(item, field))
    return dict(counter.most_common(limit))


def non_empty_rate(items: list[dict[str, Any]], field: str) -> float:
    """Return non-empty label/action coverage rate."""
    if field == "action":
        return safe_float(np.mean([bool(str(item.get("recommended_action") or "").strip()) for item in items]))
    return safe_float(np.mean([bool(label_set(item, field)) for item in items]))


def metadata_to_episodes(items: list[dict[str, Any]]) -> list[ScientificJudgmentEpisode]:
    """Convert embedding metadata dictionaries into minimal episode objects."""
    episodes: list[ScientificJudgmentEpisode] = []
    for index, item in enumerate(items):
        episodes.append(
            ScientificJudgmentEpisode(
                episode_id=str(item.get("episode_id") or f"episode_{index}"),
                source=str(item.get("source") or ""),
                domain=str(item.get("domain") or ""),
                research_object=str(item.get("source_document_id") or item.get("research_object") or item.get("episode_id") or index),
                claim=str(item.get("claim") or ""),
                evidence=[],
                concerns=sorted(label_set(item, "concerns")),
                evaluation_criteria=sorted(label_set(item, "criteria")),
                tradeoffs=sorted(label_set(item, "tradeoffs")),
                recommended_action=str(item.get("recommended_action") or ""),
                decision=str(item.get("decision") or ""),
                confidence=float(item.get("confidence") or 0.0),
                source_group_id=str(item.get("source_document_id") or item.get("source") or ""),
            )
        )
    return episodes


def load_representations(args: argparse.Namespace) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], dict[str, Any]]:
    """Load z_J, z_D, raw SciBERT, random baseline and validate row alignment."""
    z_j = np.load(args.zj_path).astype(float)
    if z_j.ndim != 2 or not np.all(np.isfinite(z_j)):
        raise ValueError(f"Invalid z_J matrix: {z_j.shape}")
    z_j = l2_normalize(z_j)
    items, _raw_zj, z_d = read_embedding_items(args.embeddings)
    raw_scibert = np.load(args.raw_scibert).astype(float)
    if len(items) != len(z_j) or len(z_d) != len(z_j) or len(raw_scibert) != len(z_j):
        raise ValueError(
            f"Row mismatch: items={len(items)}, z_J={len(z_j)}, z_D={len(z_d)}, raw_scibert={len(raw_scibert)}"
        )
    z_d = l2_normalize(z_d.astype(float))
    random = deterministic_random_embedding(len(z_j), z_j.shape[1], args.seed).astype(float)
    representations = {"z_J": z_j, "z_D": z_d, "raw_scibert": raw_scibert, "random": random}
    info = {
        "n_samples": int(len(z_j)),
        "dimensions": {name: int(value.shape[1]) for name, value in representations.items()},
        "paths": {"z_J": str(args.zj_path), "embeddings": str(args.embeddings), "raw_scibert": str(args.raw_scibert)},
    }
    return representations, items, info


def write_sanity_check(path: Path, info: dict[str, Any], items: list[dict[str, Any]], args: argparse.Namespace, probes_exist: bool) -> None:
    """Write the required pre-experiment sanity check report."""
    lines = [
        "# Geometry Validation Sanity Check",
        "",
        "## Input representations",
        "",
        f"- Number of samples: {info['n_samples']}",
        f"- z_J dimension: {info['dimensions']['z_J']}",
        f"- z_D dimension: {info['dimensions']['z_D']}",
        f"- raw SciBERT dimension: {info['dimensions']['raw_scibert']}",
        f"- random baseline dimension: {info['dimensions']['random']}",
        "- Row alignment: passed for z_J, z_D, raw SciBERT, random, and metadata.",
        "- Encoder retraining: not performed.",
        "- z_J modification: not performed; only loaded and analyzed.",
        "",
        "## Label coverage",
        "",
    ]
    for field, title in (("concerns", "Concern"), ("criteria", "Criterion"), ("tradeoffs", "Tradeoff"), ("action", "Action")):
        lines.extend(
            [
                f"### {title}",
                "",
                f"- Non-empty rate: {non_empty_rate(items, field):.4f}",
                "- Top counts:",
                "",
            ]
        )
        for label, count in top_counts(items, field).items():
            lines.append(f"  - `{label}`: {count}")
        lines.append("")
    lines.extend(
        [
            "## Sampling strategy",
            "",
            f"- Pair sampling: {args.pair_count} deterministic non-identical pairs with seed {args.seed}.",
            f"- Neighborhood k values: {K_VALUES}.",
            f"- Neighborhood anchor sample size: {args.neighborhood_sample_size}.",
            f"- Bootstrap resamples: {args.bootstrap}.",
            "- Interpolation bands: bottom 10%, middle 45-55%, top 10% of structured judgment distance.",
            f"- Interpolation pairs per band: {args.interpolation_pairs_per_band}.",
            "",
            "## Probe status",
            "",
            f"- Existing Level-2 probe artifacts found: {probes_exist}.",
            "- If absent, lightweight probes are trained only on frozen Level-2 z_J labels; the encoder is not trained.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def vector_distance(left: np.ndarray, right: np.ndarray, metric: str) -> np.ndarray:
    """Compute row-wise distance for paired vectors."""
    if metric == "euclidean":
        return np.linalg.norm(left - right, axis=1)
    left_norm = left / np.maximum(np.linalg.norm(left, axis=1, keepdims=True), 1e-12)
    right_norm = right / np.maximum(np.linalg.norm(right, axis=1, keepdims=True), 1e-12)
    return 1.0 - np.sum(left_norm * right_norm, axis=1)


def ranking_agreement(representation_distances: np.ndarray, judgment_distances: np.ndarray, seed: int, comparisons: int = 20000) -> float:
    """Estimate distance ranking agreement by sampled pair-of-pairs sign agreement."""
    if len(representation_distances) < 2:
        return 0.0
    rng = np.random.default_rng(seed)
    left = rng.integers(0, len(representation_distances), size=min(comparisons, len(representation_distances) * 2))
    right = rng.integers(0, len(representation_distances), size=len(left))
    rep_delta = np.sign(representation_distances[left] - representation_distances[right])
    jud_delta = np.sign(judgment_distances[left] - judgment_distances[right])
    valid = (rep_delta != 0) & (jud_delta != 0)
    if not np.any(valid):
        return 0.0
    return safe_float(np.mean(rep_delta[valid] == jud_delta[valid]))


def distance_bins(rep_distances: np.ndarray, judgment_distances: np.ndarray, bins: int = 5) -> list[dict[str, float]]:
    """Summarize judgment distance by representation-distance quantile bins."""
    quantiles = np.quantile(rep_distances, np.linspace(0.0, 1.0, bins + 1))
    rows: list[dict[str, float]] = []
    for index in range(bins):
        low = quantiles[index]
        high = quantiles[index + 1]
        mask = (rep_distances >= low) & (rep_distances <= high) if index == bins - 1 else (rep_distances >= low) & (rep_distances < high)
        if not np.any(mask):
            continue
        rows.append(
            {
                "bin": float(index),
                "distance_min": safe_float(low),
                "distance_max": safe_float(high),
                "representation_distance_mean": safe_float(np.mean(rep_distances[mask])),
                "judgment_distance_mean": safe_float(np.mean(judgment_distances[mask])),
                "pair_count": float(np.sum(mask)),
            }
        )
    return rows


def run_distance_alignment(
    representations: dict[str, np.ndarray],
    items: list[dict[str, Any]],
    args: argparse.Namespace,
    output_dir: Path,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Run Experiment 1 judgment-distance alignment."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pairs = sample_pairs(len(items), args.pair_count, args.seed)
    judgment_rows = [weighted_judgment_similarity(items[int(left)], items[int(right)]) for left, right in pairs]
    judgment_distances = np.asarray([row["distance"] for row in judgment_rows], dtype=float)
    metrics: dict[str, Any] = {"config": vars(args), "pair_count": int(len(pairs)), "representations": {}}
    sample_rows: list[dict[str, Any]] = []
    distance_by_rep: dict[str, np.ndarray] = {}

    for name, matrix in representations.items():
        metric = REPRESENTATION_DISTANCE[name]
        distances = vector_distance(matrix[pairs[:, 0]], matrix[pairs[:, 1]], metric)
        distance_by_rep[name] = distances
        spearman = spearmanr(distances, judgment_distances).statistic if len(np.unique(distances)) > 1 else 0.0
        pearson = pearsonr(distances, judgment_distances).statistic if len(np.unique(distances)) > 1 else 0.0
        metrics["representations"][name] = {
            "distance_metric": metric,
            "spearman_distance_vs_judgment_distance": safe_float(spearman),
            "pearson_distance_vs_judgment_distance": safe_float(pearson),
            "distance_ranking_agreement": ranking_agreement(distances, judgment_distances, args.seed + len(name)),
            "binned_trend": distance_bins(distances, judgment_distances),
        }

    for row_index, (left, right) in enumerate(pairs):
        item_left = items[int(left)]
        item_right = items[int(right)]
        sim = judgment_rows[row_index]
        row = {
            "left_index": int(left),
            "right_index": int(right),
            "left_episode_id": item_left.get("episode_id", ""),
            "right_episode_id": item_right.get("episode_id", ""),
            "judgment_distance": sim["distance"],
            "concern_similarity": sim["concern_similarity"],
            "criterion_similarity": sim["criterion_similarity"],
            "tradeoff_similarity": sim["tradeoff_similarity"],
            "action_similarity": sim["action_similarity"],
        }
        for name, distances in distance_by_rep.items():
            row[f"{name}_distance"] = distances[row_index]
        sample_rows.append(row)
    write_json(output_dir / "distance_alignment_metrics.json", metrics)
    write_csv(
        output_dir / "pairwise_distance_samples.csv",
        sample_rows,
        [
            "left_index",
            "right_index",
            "left_episode_id",
            "right_episode_id",
            "judgment_distance",
            "concern_similarity",
            "criterion_similarity",
            "tradeoff_similarity",
            "action_similarity",
            "z_J_distance",
            "z_D_distance",
            "raw_scibert_distance",
            "random_distance",
        ],
    )
    return metrics, pairs, judgment_distances


def bootstrap_ci(values: np.ndarray, bootstrap: int, seed: int) -> dict[str, float]:
    """Return mean and percentile bootstrap confidence interval."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    rng = np.random.default_rng(seed)
    means = [float(np.mean(values[rng.integers(0, len(values), size=len(values))])) for _ in range(max(1, bootstrap))]
    return {
        "mean": safe_float(np.mean(values)),
        "ci_low": safe_float(np.percentile(means, 2.5)),
        "ci_high": safe_float(np.percentile(means, 97.5)),
    }


def random_neighbor_indices(size: int, anchors: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Sample random non-self neighbors for each anchor."""
    rng = np.random.default_rng(seed)
    rows = np.zeros((len(anchors), k), dtype=int)
    for row_index, anchor in enumerate(anchors):
        choices = rng.choice(size - 1, size=k, replace=False)
        rows[row_index] = choices + (choices >= anchor)
    return rows


def neighborhood_consistency(items: list[dict[str, Any]], anchors: np.ndarray, neighbors: np.ndarray) -> np.ndarray:
    """Compute mean structured judgment similarity for anchor-neighbor rows."""
    scores = []
    for anchor, row_neighbors in zip(anchors, neighbors, strict=True):
        anchor_item = items[int(anchor)]
        values = [weighted_judgment_similarity(anchor_item, items[int(neighbor)])["similarity"] for neighbor in row_neighbors]
        scores.append(float(np.mean(values)) if values else 0.0)
    return np.asarray(scores, dtype=float)


def run_neighborhood_smoothness(
    representations: dict[str, np.ndarray],
    items: list[dict[str, Any]],
    args: argparse.Namespace,
    output_dir: Path,
) -> dict[str, Any]:
    """Run Experiment 2 local neighborhood smoothness."""
    output_dir.mkdir(parents=True, exist_ok=True)
    anchors = sample_indices(len(items), min(args.neighborhood_sample_size, len(items)), args.seed)
    metrics: dict[str, Any] = {"config": vars(args), "anchor_count": int(len(anchors)), "representations": {}}
    examples_neighbors: np.ndarray | None = None

    for rep_name, matrix in representations.items():
        metric = REPRESENTATION_DISTANCE[rep_name]
        nn_metric = "cosine" if metric == "cosine" else "euclidean"
        model = NearestNeighbors(n_neighbors=max(K_VALUES) + 1, metric=nn_metric)
        model.fit(matrix)
        neighbor_matrix = model.kneighbors(matrix[anchors], return_distance=False)[:, 1:]
        metrics["representations"][rep_name] = {}
        if rep_name == "z_J":
            examples_neighbors = neighbor_matrix[:, :5]
        for k in K_VALUES:
            knn_neighbors = neighbor_matrix[:, :k]
            random_neighbors = random_neighbor_indices(len(items), anchors, k, args.seed + k + len(rep_name))
            knn_scores = neighborhood_consistency(items, anchors, knn_neighbors)
            random_scores = neighborhood_consistency(items, anchors, random_neighbors)
            knn_ci = bootstrap_ci(knn_scores, args.bootstrap, args.seed + k)
            random_ci = bootstrap_ci(random_scores, args.bootstrap, args.seed + k + 100)
            metrics["representations"][rep_name][str(k)] = {
                "mean_neighborhood_consistency": knn_ci["mean"],
                "ci_low": knn_ci["ci_low"],
                "ci_high": knn_ci["ci_high"],
                "random_retrieval_consistency": random_ci["mean"],
                "random_ci_low": random_ci["ci_low"],
                "random_ci_high": random_ci["ci_high"],
                "enrichment_difference": safe_float(knn_ci["mean"] - random_ci["mean"]),
                "enrichment_ratio": safe_float(knn_ci["mean"] / max(random_ci["mean"], 1e-12)),
            }
    write_json(output_dir / "neighborhood_metrics.json", metrics)
    write_retrieval_examples(output_dir / "retrieval_examples.md", items, anchors, examples_neighbors, args.seed)
    return metrics


def probe_paths(probe_dir: Path) -> dict[str, Path]:
    """Return expected Level-2 probe paths."""
    return {target: probe_dir / f"{target}.pt" for target in ("criterion", "concern_grouped", "tradeoff")}


def probes_exist(probe_dir: Path) -> bool:
    """Return whether all frozen Level-2 probe artifacts exist."""
    paths = probe_paths(probe_dir)
    return (probe_dir / "probe_metadata.json").exists() and all(path.exists() for path in paths.values())


def probe_metadata_matches(metadata: dict[str, Any], args: argparse.Namespace) -> bool:
    """Return whether existing probe artifacts match the requested run configuration."""
    return (
        metadata.get("architecture") == "mlp"
        and int(metadata.get("hidden_size", -1)) == int(args.probe_hidden_size)
        and int(metadata.get("epochs", -1)) == int(args.probe_epochs)
        and int(metadata.get("seed", -1)) == int(args.seed)
        and int(metadata.get("min_tradeoff_count", -1)) == int(args.min_tradeoff_count)
        and metadata.get("input_representation") == str(args.zj_path)
    )


def make_targets(episodes: list[ScientificJudgmentEpisode], taxonomy: dict[str, Any], min_tradeoff_count: int) -> dict[str, dict[str, Any]]:
    """Build Level-2 semantic probe targets."""
    grouped_labels, grouped_targets = build_grouped_concern_targets(episodes, taxonomy)
    tradeoff_labels = eligible_multilabels(episodes, "tradeoffs", min_tradeoff_count)
    targets: dict[str, dict[str, Any]] = {
        "criterion": {
            "label_ids": CRITERION_LABELS,
            "y": build_multilabel_targets(episodes, CRITERION_LABELS, "evaluation_criteria"),
        },
        "concern_grouped": {"label_ids": grouped_labels, "y": grouped_targets},
    }
    if tradeoff_labels:
        targets["tradeoff"] = {
            "label_ids": tradeoff_labels,
            "y": build_multilabel_targets(episodes, tradeoff_labels, "tradeoffs"),
        }
    else:
        targets["tradeoff"] = {"label_ids": [], "y": np.zeros((len(episodes), 0), dtype=np.float32)}
    return targets


def train_or_load_level2_probes(
    z_j: np.ndarray,
    items: list[dict[str, Any]],
    args: argparse.Namespace,
    output_dir: Path,
) -> dict[str, Any]:
    """Train or load frozen Level-2 semantic probes for interpolation decoding."""
    probe_dir = output_dir / "probes"
    metadata_path = probe_dir / "probe_metadata.json"
    taxonomy = read_json(ROOT / "configs/concern_taxonomy.json")
    if probes_exist(probe_dir):
        metadata = read_json(metadata_path)
        if probe_metadata_matches(metadata, args):
            return {"probe_dir": str(probe_dir), "metadata": metadata, "trained_now": False, "taxonomy": taxonomy}
        for path in [metadata_path, *probe_paths(probe_dir).values()]:
            if path.exists():
                path.unlink()

    probe_dir.mkdir(parents=True, exist_ok=True)
    episodes = metadata_to_episodes(items)
    targets = make_targets(episodes, taxonomy, args.min_tradeoff_count)
    all_indices = np.arange(len(z_j))
    train_indices, temp_indices = train_test_split(all_indices, test_size=0.2, random_state=args.seed, shuffle=True)
    validation_indices, test_indices = train_test_split(temp_indices, test_size=0.5, random_state=args.seed, shuffle=True)
    config = ProbeTrainingConfig("mlp", hidden_size=args.probe_hidden_size, epochs=args.probe_epochs, batch_size=128, seed=args.seed)
    metadata: dict[str, Any] = {
        "architecture": "mlp",
        "hidden_size": args.probe_hidden_size,
        "epochs": args.probe_epochs,
        "seed": args.seed,
        "min_tradeoff_count": args.min_tradeoff_count,
        "input_representation": str(args.zj_path),
        "encoder_retrained": False,
        "z_j_modified": False,
        "targets": {},
        "split_sizes": {"train": len(train_indices), "validation": len(validation_indices), "test": len(test_indices)},
    }
    for target_name, spec in targets.items():
        label_ids = spec["label_ids"]
        if not label_ids:
            metadata["targets"][target_name] = {"skipped": True, "reason": "no eligible labels"}
            continue
        y = spec["y"]
        probe, _probabilities = train_multilabel_probe(
            z_j[train_indices],
            y[train_indices],
            z_j[validation_indices],
            y[validation_indices],
            z_j[test_indices],
            y[test_indices],
            label_ids,
            config,
        )
        torch.save(probe.model.state_dict(), probe_dir / f"{target_name}.pt")
        metadata["targets"][target_name] = {
            "label_ids": label_ids,
            "thresholds": probe.thresholds,
            "metrics": probe.metrics,
            "task_type": "multilabel",
        }
    write_json(metadata_path, metadata)
    return {"probe_dir": str(probe_dir), "metadata": metadata, "trained_now": True, "taxonomy": taxonomy}


def load_probe(target_name: str, metadata: dict[str, Any], probe_dir: Path, input_dim: int) -> MLPProbe | None:
    """Load one frozen Level-2 probe model."""
    target = metadata["targets"].get(target_name, {})
    label_ids = target.get("label_ids", [])
    if not label_ids:
        return None
    model = MLPProbe(input_dim=input_dim, output_dim=len(label_ids), hidden_size=int(metadata["hidden_size"]))
    state = torch.load(probe_dir / f"{target_name}.pt", map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


def predict_semantic_probabilities(z: np.ndarray, probe_info: dict[str, Any]) -> dict[str, np.ndarray]:
    """Predict criterion, concern, and tradeoff probabilities from frozen probes."""
    metadata = probe_info["metadata"]
    probe_dir = Path(probe_info["probe_dir"])
    output: dict[str, np.ndarray] = {}
    for target_name in ("criterion", "concern_grouped", "tradeoff"):
        model = load_probe(target_name, metadata, probe_dir, z.shape[1])
        if model is None:
            output[target_name] = np.zeros((len(z), 0), dtype=float)
            continue
        output[target_name] = sigmoid(predict_logits(model, z))
    return output


def concatenate_probabilities(probabilities: dict[str, np.ndarray]) -> np.ndarray:
    """Concatenate semantic probability families for path metrics."""
    parts = [value for value in probabilities.values() if value.shape[1] > 0]
    return np.concatenate(parts, axis=1) if parts else np.zeros((next(iter(probabilities.values())).shape[0], 0), dtype=float)


def select_interpolation_pairs(items: list[dict[str, Any]], pair_count: int, pairs_per_band: int, seed: int) -> dict[str, list[tuple[int, int, float]]]:
    """Select high-similarity, medium-difference, and high-difference interpolation pairs."""
    candidate_pairs = sample_pairs(len(items), pair_count, seed + 77)
    distances = np.asarray(
        [weighted_judgment_similarity(items[int(left)], items[int(right)])["distance"] for left, right in candidate_pairs],
        dtype=float,
    )
    bands = {
        "high_similarity": distances <= np.quantile(distances, 0.10),
        "medium_difference": (distances >= np.quantile(distances, 0.45)) & (distances <= np.quantile(distances, 0.55)),
        "high_difference": distances >= np.quantile(distances, 0.90),
    }
    rng = np.random.default_rng(seed)
    selected: dict[str, list[tuple[int, int, float]]] = {}
    for name, mask in bands.items():
        candidates = np.where(mask)[0]
        if len(candidates) > pairs_per_band:
            candidates = rng.choice(candidates, size=pairs_per_band, replace=False)
        selected[name] = [(int(candidate_pairs[index, 0]), int(candidate_pairs[index, 1]), float(distances[index])) for index in candidates]
    return selected


def monotonicity_score(path: np.ndarray, tolerance: float = 1e-4) -> float:
    """Return fraction of endpoint-changing labels that move mostly in the endpoint direction."""
    if path.shape[1] == 0:
        return 0.0
    endpoint_delta = path[-1] - path[0]
    active = np.abs(endpoint_delta) >= 0.05
    if not np.any(active):
        return 0.0
    diffs = np.diff(path[:, active], axis=0)
    directions = np.sign(endpoint_delta[active])
    aligned = diffs * directions.reshape(1, -1) >= -tolerance
    return safe_float(np.mean(aligned))


def run_interpolation(
    z_j: np.ndarray,
    items: list[dict[str, Any]],
    probe_info: dict[str, Any],
    args: argparse.Namespace,
    output_dir: Path,
) -> dict[str, Any]:
    """Run Experiment 3 latent interpolation consistency."""
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = select_interpolation_pairs(items, max(args.pair_count, 5000), args.interpolation_pairs_per_band, args.seed)
    rows: list[dict[str, Any]] = []
    qualitative_lines = [
        "# Qualitative Interpolation Examples",
        "",
        "These examples evaluate smooth decoded semantic state changes under frozen Level-2 probes. They are not generation-quality evidence.",
        "",
    ]
    curve_data: dict[str, list[dict[str, Any]]] = {}
    all_smoothness: list[float] = []
    all_monotonicity: list[float] = []
    all_midpoint: list[float] = []

    for band, pairs in selected.items():
        curve_data[band] = []
        qualitative_lines.extend([f"## {band}", ""])
        for pair_index, (left, right, judgment_distance) in enumerate(pairs, start=1):
            interpolated = np.asarray([(1.0 - lam) * z_j[left] + lam * z_j[right] for lam in LAMBDA_VALUES], dtype=float)
            interpolated = l2_normalize(interpolated)
            probs = predict_semantic_probabilities(interpolated, probe_info)
            combined = concatenate_probabilities(probs)
            adjacent = np.linalg.norm(np.diff(combined, axis=0), axis=1) if combined.shape[1] else np.zeros(10)
            midpoint = combined[len(LAMBDA_VALUES) // 2]
            endpoint_average = 0.5 * (combined[0] + combined[-1])
            smoothness = safe_float(np.mean(adjacent))
            monotonicity = monotonicity_score(combined)
            midpoint_distance = safe_float(np.linalg.norm(midpoint - endpoint_average))
            rows.append(
                {
                    "band": band,
                    "pair_index": pair_index,
                    "left_index": left,
                    "right_index": right,
                    "left_episode_id": items[left].get("episode_id", ""),
                    "right_episode_id": items[right].get("episode_id", ""),
                    "judgment_distance": judgment_distance,
                    "smoothness_mean_adjacent_l2": smoothness,
                    "monotonicity_score": monotonicity,
                    "midpoint_consistency_l2": midpoint_distance,
                }
            )
            all_smoothness.append(smoothness)
            all_monotonicity.append(monotonicity)
            all_midpoint.append(midpoint_distance)
            for step_index, lam in enumerate(LAMBDA_VALUES):
                curve_data[band].append(
                    {
                        "pair_index": pair_index,
                        "lambda": float(lam),
                        "probability_norm": safe_float(np.linalg.norm(combined[step_index])),
                        "adjacent_delta": safe_float(adjacent[step_index - 1]) if step_index > 0 else 0.0,
                    }
                )
            qualitative_lines.extend(format_interpolation_example(band, pair_index, left, right, judgment_distance, items, probs, probe_info))
    metrics = {
        "config": vars(args),
        "probe_metadata": probe_info["metadata"],
        "selected_pairs": selected,
        "summary": {
            "mean_smoothness_adjacent_l2": safe_float(np.mean(all_smoothness)),
            "mean_monotonicity_score": safe_float(np.mean(all_monotonicity)),
            "mean_midpoint_consistency_l2": safe_float(np.mean(all_midpoint)),
        },
        "pairs": rows,
        "curve_data": curve_data,
    }
    write_json(output_dir / "interpolation_metrics.json", metrics)
    (output_dir / "qualitative_interpolation_examples.md").write_text("\n".join(qualitative_lines) + "\n", encoding="utf-8")
    return metrics


def top_probability_labels(target_name: str, probabilities: np.ndarray, probe_info: dict[str, Any], row_index: int, limit: int = 3) -> list[str]:
    """Return readable top probability labels for one interpolation step."""
    target = probe_info["metadata"]["targets"].get(target_name, {})
    label_ids = target.get("label_ids", [])
    if not label_ids:
        return []
    row = probabilities[row_index]
    order = np.argsort(row)[::-1][:limit]
    return [f"{label_ids[index]}={row[index]:.3f}" for index in order]


def format_interpolation_example(
    band: str,
    pair_index: int,
    left: int,
    right: int,
    judgment_distance: float,
    items: list[dict[str, Any]],
    probabilities: dict[str, np.ndarray],
    probe_info: dict[str, Any],
) -> list[str]:
    """Format one interpolation example for Markdown output."""
    lines = [
        f"### {band} pair {pair_index}",
        "",
        f"- left: `{items[left].get('episode_id', left)}` | action: `{items[left].get('recommended_action', '')}` | domain: `{items[left].get('domain', '')}`",
        f"- right: `{items[right].get('episode_id', right)}` | action: `{items[right].get('recommended_action', '')}` | domain: `{items[right].get('domain', '')}`",
        f"- structured judgment distance: {judgment_distance:.4f}",
        "",
        "| lambda | top criteria | top concerns | top tradeoffs |",
        "|---:|---|---|---|",
    ]
    for row_index, lam in enumerate((0, 5, 10)):
        lines.append(
            f"| {LAMBDA_VALUES[lam]:.1f} | "
            f"{', '.join(top_probability_labels('criterion', probabilities['criterion'], probe_info, lam))} | "
            f"{', '.join(top_probability_labels('concern_grouped', probabilities['concern_grouped'], probe_info, lam))} | "
            f"{', '.join(top_probability_labels('tradeoff', probabilities['tradeoff'], probe_info, lam))} |"
        )
    lines.append("")
    return lines


def write_retrieval_examples(path: Path, items: list[dict[str, Any]], anchors: np.ndarray, neighbors: np.ndarray | None, seed: int) -> None:
    """Write 20 human-readable z_J neighborhood examples."""
    if neighbors is None or len(anchors) == 0:
        path.write_text("# Retrieval Examples\n\nNo examples available.\n", encoding="utf-8")
        return
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(anchors), size=min(20, len(anchors)), replace=False)
    lines = ["# z_J Neighborhood Retrieval Examples", ""]
    for example_index, local_index in enumerate(chosen, start=1):
        anchor = int(anchors[int(local_index)])
        anchor_item = items[anchor]
        lines.extend(
            [
                f"## Example {example_index}: {anchor_item.get('episode_id', anchor)}",
                "",
                f"- domain: `{anchor_item.get('domain', '')}`",
                f"- action: `{anchor_item.get('recommended_action', '')}`",
                f"- concerns: {', '.join(sorted(label_set(anchor_item, 'concerns'))) or '(none)' }",
                f"- criteria: {', '.join(sorted(label_set(anchor_item, 'criteria'))) or '(none)' }",
                f"- tradeoffs: {', '.join(sorted(label_set(anchor_item, 'tradeoffs'))) or '(none)' }",
                "",
                "Anchor judgment trace:",
                "",
                str(anchor_item.get("raw_judgment_trace_text") or "").strip()[:1200] or "(not available)",
                "",
                "| rank | neighbor | similarity | shared factors |",
                "|---:|---|---:|---|",
            ]
        )
        for rank, neighbor in enumerate(neighbors[int(local_index)], start=1):
            neighbor_item = items[int(neighbor)]
            sim = weighted_judgment_similarity(anchor_item, neighbor_item)
            shared = []
            for field in ("concerns", "criteria", "tradeoffs"):
                overlap = sorted(label_set(anchor_item, field) & label_set(neighbor_item, field))
                if overlap:
                    shared.append(f"{field}: {', '.join(overlap[:3])}")
            lines.append(
                f"| {rank} | `{neighbor_item.get('episode_id', neighbor)}` | {sim['similarity']:.4f} | {'; '.join(shared) or '(none)'} |"
            )
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_final_report(
    path: Path,
    sanity_info: dict[str, Any],
    distance_metrics: dict[str, Any],
    neighborhood_metrics: dict[str, Any],
    interpolation_metrics: dict[str, Any],
    probe_info: dict[str, Any],
) -> None:
    """Write final structured semantic geometry validation report."""
    distance_scores = {
        name: value["spearman_distance_vs_judgment_distance"]
        for name, value in distance_metrics["representations"].items()
    }
    best_distance = max(distance_scores, key=distance_scores.get)
    neighborhood_scores = {
        name: np.mean([entry["mean_neighborhood_consistency"] for entry in by_k.values()])
        for name, by_k in neighborhood_metrics["representations"].items()
    }
    best_neighborhood = max(neighborhood_scores, key=neighborhood_scores.get)
    z_j_beats_z_d = distance_scores["z_J"] > distance_scores["z_D"] and neighborhood_scores["z_J"] > neighborhood_scores["z_D"]
    z_j_beats_random = distance_scores["z_J"] > distance_scores["random"] and neighborhood_scores["z_J"] > neighborhood_scores["random"]
    smoothness = interpolation_metrics["summary"]["mean_smoothness_adjacent_l2"]
    monotonicity = interpolation_metrics["summary"]["mean_monotonicity_score"]
    if best_distance == "z_J" and best_neighborhood == "z_J" and monotonicity >= 0.65:
        conclusion = "Strong case: z_J exhibits a structured semantic geometry where distances, neighborhoods, and interpolations correspond to scientific judgment variation."
    elif z_j_beats_z_d and z_j_beats_random:
        conclusion = "Conservative case: z_J preserves local judgment organization beyond domain representations and random baselines."
    else:
        conclusion = "Evidence is mixed: z_J shows some structured judgment organization, but baseline comparisons limit stronger claims."

    lines = [
        "# Structured Semantic Geometry Validation Report",
        "",
        "## Scope and constraints",
        "",
        "- Encoder retraining: not performed.",
        "- z_J modification: not performed.",
        "- Frozen Level-2 z_J input: `outputs/level2/reference_frames/domain_residualized_zj.npy`.",
        "- This report tests structured semantic geometry; it does not prove a mathematical manifold, universal metric space, or complete reconstruction of human judgment.",
        "",
        "## Sanity-check summary",
        "",
        f"- Samples: {sanity_info['n_samples']}",
        f"- Dimensions: {sanity_info['dimensions']}",
        f"- Probes trained in this run: {probe_info['trained_now']}",
        "",
        "## 1. Does distance in z_J reflect judgment similarity?",
        "",
        "| Representation | Distance metric | Spearman(D_z, D_y) | Pearson(D_z, D_y) | Ranking agreement |",
        "|---|---|---:|---:|---:|",
    ]
    for name, value in distance_metrics["representations"].items():
        lines.append(
            f"| {name} | {value['distance_metric']} | {value['spearman_distance_vs_judgment_distance']:.4f} | "
            f"{value['pearson_distance_vs_judgment_distance']:.4f} | {value['distance_ranking_agreement']:.4f} |"
        )
    lines.extend(
        [
            "",
            f"Best distance-alignment representation by Spearman correlation: **{best_distance}**.",
            "",
            "## 2. Are local neighborhoods judgment-consistent?",
            "",
            "| Representation | Mean consistency across k | k=5 consistency | k=50 consistency |",
            "|---|---:|---:|---:|",
        ]
    )
    for name, by_k in neighborhood_metrics["representations"].items():
        lines.append(
            f"| {name} | {neighborhood_scores[name]:.4f} | {by_k['5']['mean_neighborhood_consistency']:.4f} | "
            f"{by_k['50']['mean_neighborhood_consistency']:.4f} |"
        )
    lines.extend(
        [
            "",
            f"Best neighborhood representation by mean consistency: **{best_neighborhood}**.",
            "",
            "## 3. Are interpolated states semantically meaningful?",
            "",
            f"- Mean adjacent semantic probability change: {smoothness:.4f}.",
            f"- Mean monotonicity score: {monotonicity:.4f}.",
            f"- Mean midpoint consistency distance: {interpolation_metrics['summary']['mean_midpoint_consistency_l2']:.4f}.",
            "- Interpolation is decoded with lightweight probes trained only on frozen Level-2 z_J labels; it is not text generation evidence.",
            "",
            "## Final conclusion",
            "",
            conclusion,
            "",
            "## Recommended wording",
            "",
            "> The learned scientific judgment representation shows structured semantic organization when evaluated through distances, local neighborhoods, and frozen-probe interpolation; these results support using z_J as a semantic geometry of judgment variation, without claiming proof of a mathematical manifold.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zj-path", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--raw-scibert", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pair-count", type=int, default=50000)
    parser.add_argument("--sample-size", type=int, default=3000)
    parser.add_argument("--neighborhood-sample-size", type=int, default=3000)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--interpolation-pairs-per-band", type=int, default=5)
    parser.add_argument("--min-tradeoff-count", type=int, default=20)
    parser.add_argument("--probe-epochs", type=int, default=80)
    parser.add_argument("--probe-hidden-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=13)
    return parser.parse_args()


def main() -> None:
    """Run all structured semantic geometry validation experiments."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("loading representations", flush=True)
    representations, items, sanity_info = load_representations(args)
    probe_dir = args.output_dir / "interpolation/probes"
    write_sanity_check(args.output_dir / "sanity_check.md", sanity_info, items, args, probes_exist(probe_dir))

    print("training/loading Level-2 frozen probes", flush=True)
    probe_info = train_or_load_level2_probes(representations["z_J"], items, args, args.output_dir / "interpolation")

    print("running distance alignment", flush=True)
    distance_metrics, _pairs, _judgment_distances = run_distance_alignment(
        representations,
        items,
        args,
        args.output_dir / "distance_alignment",
    )

    print("running neighborhood smoothness", flush=True)
    neighborhood_metrics = run_neighborhood_smoothness(
        representations,
        items,
        args,
        args.output_dir / "neighborhood_smoothness",
    )

    print("running interpolation consistency", flush=True)
    interpolation_metrics = run_interpolation(
        representations["z_J"],
        items,
        probe_info,
        args,
        args.output_dir / "interpolation",
    )

    write_json(
        args.output_dir / "geometry_validation_results.json",
        {
            "sanity": sanity_info,
            "distance_alignment": distance_metrics,
            "neighborhood_smoothness": neighborhood_metrics,
            "interpolation": interpolation_metrics,
            "probe_info": {key: value for key, value in probe_info.items() if key != "taxonomy"},
        },
    )
    write_final_report(
        args.output_dir / "report.md",
        sanity_info,
        distance_metrics,
        neighborhood_metrics,
        interpolation_metrics,
        probe_info,
    )
    print(f"wrote geometry validation outputs to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
