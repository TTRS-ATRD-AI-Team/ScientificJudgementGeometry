# 用途：训练和评估 frozen judgment representation 上的轻量 scientific judgment probes。
"""Utilities for frozen scientific judgment decoder/probe experiments."""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from scientific_judgment_geometry.data.schema import ScientificJudgmentEpisode

CRITERION_LABELS = ["Clarity", "Evidence", "Methodology", "Novelty", "Impact", "Soundness", "Ethics"]
RAW_DIMENSION_KEYS = {"top_abs_dimensions", "dimension", "raw_coordinates"}


@dataclass(frozen=True)
class ProbeTrainingConfig:
    """Configuration for lightweight PyTorch probe training."""

    architecture: str = "linear"
    hidden_size: int = 128
    epochs: int = 80
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 13


@dataclass
class TrainedProbe:
    """Trained probe model and prediction metadata."""

    model: nn.Module
    architecture: str
    task_type: str
    label_ids: list[str]
    thresholds: list[float] | None
    metrics: dict[str, Any]


class LinearProbe(nn.Module):
    """Single linear head for frozen representation probing."""

    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.net = nn.Linear(input_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return probe logits."""
        return self.net(x)


class MLPProbe(nn.Module):
    """Small GELU MLP head for frozen representation probing."""

    def __init__(self, input_dim: int, output_dim: int, hidden_size: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden_size), nn.GELU(), nn.Linear(hidden_size, output_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return probe logits."""
        return self.net(x)


class NumpyJSONEncoder(json.JSONEncoder):
    """Convert numpy and torch scalar values to JSON-compatible values."""

    def default(self, obj: Any) -> Any:
        """Return a JSON-compatible representation."""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            value = float(obj)
            return value if math.isfinite(value) else None
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().tolist()
        return super().default(obj)


def read_json(path: Path) -> Any:
    """Read a UTF-8 JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    """Write a UTF-8 JSON file with stable formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, cls=NumpyJSONEncoder) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write UTF-8 JSONL rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, cls=NumpyJSONEncoder) + "\n")


def set_random_seed(seed: int) -> None:
    """Seed Python, numpy, and torch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def finite_float(value: Any, default: float = 0.0) -> float:
    """Return a finite float for reports."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def sigmoid(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable sigmoid probabilities."""
    logits = np.asarray(logits, dtype=float)
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))


def softmax(logits: np.ndarray) -> np.ndarray:
    """Compute row-wise softmax probabilities."""
    logits = np.asarray(logits, dtype=float)
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-12)


def build_multilabel_targets(
    episodes: list[ScientificJudgmentEpisode],
    label_ids: list[str],
    attribute: str,
) -> np.ndarray:
    """Build a multi-hot target matrix from an episode list attribute."""
    label_to_index = {label: index for index, label in enumerate(label_ids)}
    targets = np.zeros((len(episodes), len(label_ids)), dtype=np.float32)
    for row_index, episode in enumerate(episodes):
        for label in getattr(episode, attribute):
            index = label_to_index.get(label)
            if index is not None:
                targets[row_index, index] = 1.0
    return targets


def build_action_targets(
    episodes: list[ScientificJudgmentEpisode],
    action_labels: list[str],
) -> np.ndarray:
    """Build single-label action targets."""
    label_to_index = {label: index for index, label in enumerate(action_labels)}
    fallback = label_to_index.get("other_action", 0)
    return np.asarray(
        [label_to_index.get(episode.recommended_action or "other_action", fallback) for episode in episodes],
        dtype=np.int64,
    )


def concern_group_labels(taxonomy: dict[str, Any]) -> list[str]:
    """Return sorted high-level concern categories from the raw taxonomy."""
    return sorted(
        {
            str(data.get("category") or "Other")
            for label, data in taxonomy.items()
            if not str(label).startswith("_")
        }
    )


def build_grouped_concern_targets(
    episodes: list[ScientificJudgmentEpisode],
    taxonomy: dict[str, Any],
    group_labels: list[str] | None = None,
) -> tuple[list[str], np.ndarray]:
    """Build multi-hot concern category targets from raw concern labels."""
    labels = group_labels or concern_group_labels(taxonomy)
    label_to_index = {label: index for index, label in enumerate(labels)}
    targets = np.zeros((len(episodes), len(labels)), dtype=np.float32)
    for row_index, episode in enumerate(episodes):
        for concern in episode.concerns:
            category = str(taxonomy.get(concern, {}).get("category") or "Other")
            index = label_to_index.get(category)
            if index is not None:
                targets[row_index, index] = 1.0
    return labels, targets


def eligible_multilabels(
    episodes: list[ScientificJudgmentEpisode],
    attribute: str,
    min_count: int,
) -> list[str]:
    """Return labels with at least min_count occurrences."""
    counts = Counter(label for episode in episodes for label in getattr(episode, attribute))
    return sorted(label for label, count in counts.items() if count >= min_count)


def deterministic_random_embedding(n_rows: int, dimension: int, seed: int) -> np.ndarray:
    """Create deterministic Gaussian random embeddings for baseline comparison."""
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(n_rows, dimension)).astype(np.float32)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1e-12)


def expected_calibration_error(
    probabilities: np.ndarray,
    targets: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute binary expected calibration error over flattened probabilities."""
    probs = np.asarray(probabilities, dtype=float).reshape(-1)
    truth = np.asarray(targets, dtype=float).reshape(-1)
    if probs.size == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for index in range(n_bins):
        lower = bins[index]
        upper = bins[index + 1]
        if index == n_bins - 1:
            mask = (probs >= lower) & (probs <= upper)
        else:
            mask = (probs >= lower) & (probs < upper)
        if not np.any(mask):
            continue
        confidence = float(np.mean(probs[mask]))
        accuracy = float(np.mean(truth[mask]))
        ece += float(np.mean(mask)) * abs(confidence - accuracy)
    return finite_float(ece)


def _safe_binary_auroc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    return finite_float(roc_auc_score(y_true, scores))


def _safe_binary_auprc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    return finite_float(average_precision_score(y_true, scores))


def choose_thresholds(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    label_ids: list[str],
) -> list[float]:
    """Choose per-label F1 thresholds on validation data."""
    thresholds: list[float] = []
    grid = np.linspace(0.05, 0.95, 19)
    for index, _label in enumerate(label_ids):
        truth = y_true[:, index]
        if len(np.unique(truth)) < 2:
            thresholds.append(0.5)
            continue
        scores = probabilities[:, index]
        best_threshold = 0.5
        best_f1 = -1.0
        for threshold in grid:
            predicted = (scores >= threshold).astype(int)
            score = f1_score(truth, predicted, zero_division=0)
            if score > best_f1:
                best_f1 = float(score)
                best_threshold = float(threshold)
        thresholds.append(best_threshold)
    return thresholds


def multilabel_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    label_ids: list[str],
    thresholds: list[float] | None = None,
) -> dict[str, Any]:
    """Compute robust multi-label probe metrics."""
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    threshold_array = np.asarray(thresholds or [0.5] * len(label_ids), dtype=float)
    predictions = (probabilities >= threshold_array.reshape(1, -1)).astype(int)

    per_label: dict[str, dict[str, Any]] = {}
    aurocs: list[float] = []
    auprcs: list[float] = []
    f1_values: list[float] = []
    brier_values: list[float] = []
    for index, label in enumerate(label_ids):
        truth = y_true[:, index]
        pred = predictions[:, index]
        scores = probabilities[:, index]
        label_f1 = finite_float(f1_score(truth, pred, zero_division=0))
        label_precision = finite_float(precision_score(truth, pred, zero_division=0))
        label_recall = finite_float(recall_score(truth, pred, zero_division=0))
        label_auroc = _safe_binary_auroc(truth, scores)
        label_auprc = _safe_binary_auprc(truth, scores)
        label_brier = finite_float(brier_score_loss(truth, scores))
        if label_auroc is not None:
            aurocs.append(label_auroc)
        if label_auprc is not None:
            auprcs.append(label_auprc)
        f1_values.append(label_f1)
        brier_values.append(label_brier)
        per_label[label] = {
            "auprc": label_auprc,
            "auroc": label_auroc,
            "brier": label_brier,
            "f1": label_f1,
            "positive_rate": finite_float(np.mean(truth)),
            "precision": label_precision,
            "recall": label_recall,
            "threshold": float(threshold_array[index]),
        }

    return {
        "auprc_macro_valid": finite_float(np.mean(auprcs)) if auprcs else None,
        "auroc_macro_valid": finite_float(np.mean(aurocs)) if aurocs else None,
        "brier_macro": finite_float(np.mean(brier_values)) if brier_values else 0.0,
        "ece": expected_calibration_error(probabilities, y_true),
        "macro_f1": finite_float(np.mean(f1_values)) if f1_values else 0.0,
        "micro_f1": finite_float(f1_score(y_true.reshape(-1), predictions.reshape(-1), zero_division=0)),
        "per_label": per_label,
    }


def action_metrics(y_true: np.ndarray, probabilities: np.ndarray, label_ids: list[str]) -> dict[str, Any]:
    """Compute auxiliary action probe metrics."""
    predictions = np.argmax(probabilities, axis=1)
    per_class: dict[str, dict[str, float]] = {}
    for index, label in enumerate(label_ids):
        truth = (y_true == index).astype(int)
        pred = (predictions == index).astype(int)
        per_class[label] = {
            "f1": finite_float(f1_score(truth, pred, zero_division=0)),
            "precision": finite_float(precision_score(truth, pred, zero_division=0)),
            "recall": finite_float(recall_score(truth, pred, zero_division=0)),
            "support": int(np.sum(truth)),
        }
    correct_probabilities = probabilities[np.arange(len(y_true)), y_true]
    return {
        "accuracy": finite_float(accuracy_score(y_true, predictions)),
        "brier_mean_true_class": finite_float(np.mean((1.0 - correct_probabilities) ** 2)),
        "macro_f1": finite_float(f1_score(y_true, predictions, average="macro", zero_division=0)),
        "per_class": per_class,
    }


def _make_probe(input_dim: int, output_dim: int, config: ProbeTrainingConfig) -> nn.Module:
    if config.architecture == "linear":
        return LinearProbe(input_dim, output_dim)
    if config.architecture == "mlp":
        return MLPProbe(input_dim, output_dim, config.hidden_size)
    raise ValueError(f"Unsupported probe architecture: {config.architecture}")


def _train_loop(
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    config: ProbeTrainingConfig,
    task_type: str,
) -> nn.Module:
    set_random_seed(config.seed)
    model.train()
    x_tensor = torch.tensor(x_train, dtype=torch.float32)
    if task_type == "multilabel":
        y_tensor = torch.tensor(y_train, dtype=torch.float32)
        positive = y_tensor.sum(dim=0)
        negative = y_tensor.shape[0] - positive
        pos_weight = torch.clamp(negative / torch.clamp(positive, min=1.0), max=20.0)
        loss_fn: nn.Module = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    elif task_type == "action":
        y_tensor = torch.tensor(y_train, dtype=torch.long)
        loss_fn = nn.CrossEntropyLoss()
    else:
        raise ValueError(f"Unsupported task type: {task_type}")

    dataset = TensorDataset(x_tensor, y_tensor)
    generator = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, generator=generator)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    for _epoch in range(config.epochs):
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = loss_fn(logits, batch_y)
            loss.backward()
            optimizer.step()
    model.eval()
    return model


def predict_logits(model: nn.Module, x: np.ndarray, batch_size: int = 512) -> np.ndarray:
    """Run a trained probe and return logits."""
    model.eval()
    rows: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = torch.tensor(x[start : start + batch_size], dtype=torch.float32)
            rows.append(model(batch).detach().cpu().numpy())
    return np.vstack(rows) if rows else np.zeros((0, 0), dtype=float)


def train_multilabel_probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    label_ids: list[str],
    config: ProbeTrainingConfig,
) -> tuple[TrainedProbe, dict[str, np.ndarray]]:
    """Train a frozen-vector multi-label probe and evaluate validation/test splits."""
    if x_train.shape[1] <= 0:
        raise ValueError("Probe input dimension must be positive")
    model = _make_probe(x_train.shape[1], len(label_ids), config)
    model = _train_loop(model, x_train, y_train, config, task_type="multilabel")
    validation_probabilities = sigmoid(predict_logits(model, x_validation))
    thresholds = choose_thresholds(y_validation, validation_probabilities, label_ids)
    test_probabilities = sigmoid(predict_logits(model, x_test))
    metrics = {
        "validation": multilabel_metrics(y_validation, validation_probabilities, label_ids, thresholds),
        "test": multilabel_metrics(y_test, test_probabilities, label_ids, thresholds),
        "threshold_selection": "per-label validation F1 grid search over 0.05..0.95",
    }
    probe = TrainedProbe(model, config.architecture, "multilabel", label_ids, thresholds, metrics)
    return probe, {"validation": validation_probabilities, "test": test_probabilities}


def train_action_probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    label_ids: list[str],
    config: ProbeTrainingConfig,
) -> tuple[TrainedProbe, dict[str, np.ndarray]]:
    """Train a frozen-vector auxiliary action probe and evaluate validation/test splits."""
    model = _make_probe(x_train.shape[1], len(label_ids), config)
    model = _train_loop(model, x_train, y_train, config, task_type="action")
    validation_probabilities = softmax(predict_logits(model, x_validation))
    test_probabilities = softmax(predict_logits(model, x_test))
    metrics = {
        "validation": action_metrics(y_validation, validation_probabilities, label_ids),
        "test": action_metrics(y_test, test_probabilities, label_ids),
        "note": "Action decoder is auxiliary and is not the main scientific judgment claim.",
    }
    probe = TrainedProbe(model, config.architecture, "action", label_ids, None, metrics)
    return probe, {"validation": validation_probabilities, "test": test_probabilities}


def labels_from_probabilities(
    probabilities: np.ndarray,
    label_ids: list[str],
    thresholds: list[float] | None = None,
    max_labels: int | None = None,
) -> list[list[str]]:
    """Convert multi-label probabilities into label ID lists."""
    threshold_array = np.asarray(thresholds or [0.5] * len(label_ids), dtype=float)
    rows: list[list[str]] = []
    for row in probabilities:
        selected = [label for label, score, threshold in zip(label_ids, row, threshold_array, strict=True) if score >= threshold]
        if max_labels is not None and len(selected) > max_labels:
            order = np.argsort(row)[::-1]
            selected_set = set(selected)
            selected = [label_ids[index] for index in order if label_ids[index] in selected_set][:max_labels]
        rows.append(selected)
    return rows


def confidence_from_multilabel(probabilities: np.ndarray, thresholds: list[float] | None = None) -> np.ndarray:
    """Return a per-row confidence score from distance to decision thresholds."""
    threshold_array = np.asarray(thresholds or [0.5] * probabilities.shape[1], dtype=float)
    return np.mean(np.abs(probabilities - threshold_array.reshape(1, -1)), axis=1)


def make_multilabel_prediction_records(
    episodes: list[ScientificJudgmentEpisode],
    split: str,
    representation: str,
    architecture: str,
    target_name: str,
    label_ids: list[str],
    y_true: np.ndarray,
    probabilities: np.ndarray,
    thresholds: list[float] | None,
) -> list[dict[str, Any]]:
    """Serialize multi-label predictions for JSONL outputs."""
    predicted_labels = labels_from_probabilities(probabilities, label_ids, thresholds)
    confidence = confidence_from_multilabel(probabilities, thresholds)
    rows: list[dict[str, Any]] = []
    for index, episode in enumerate(episodes):
        rows.append(
            {
                "architecture": architecture,
                "confidence": float(confidence[index]),
                "episode_id": episode.episode_id,
                "ground_truth_labels": [label_ids[i] for i, value in enumerate(y_true[index]) if value >= 0.5],
                "predicted_labels": predicted_labels[index],
                "probabilities": {label: float(probabilities[index, i]) for i, label in enumerate(label_ids)},
                "representation": representation,
                "split": split,
                "target": target_name,
            }
        )
    return rows


def make_action_prediction_records(
    episodes: list[ScientificJudgmentEpisode],
    split: str,
    representation: str,
    architecture: str,
    label_ids: list[str],
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> list[dict[str, Any]]:
    """Serialize auxiliary action predictions for JSONL outputs."""
    predicted = np.argmax(probabilities, axis=1)
    rows: list[dict[str, Any]] = []
    for index, episode in enumerate(episodes):
        rows.append(
            {
                "architecture": architecture,
                "confidence": float(np.max(probabilities[index])),
                "episode_id": episode.episode_id,
                "ground_truth_labels": [label_ids[int(y_true[index])]],
                "predicted_labels": [label_ids[int(predicted[index])]],
                "probabilities": {label: float(probabilities[index, i]) for i, label in enumerate(label_ids)},
                "representation": representation,
                "split": split,
                "target": "action_auxiliary",
            }
        )
    return rows


def taxonomy_display_name(label_id: str, taxonomy: dict[str, Any]) -> str:
    """Return a readable taxonomy name for a label."""
    value = taxonomy.get(label_id, {})
    return str(value.get("name") or label_id).lower()


def semantic_interpretation(semantic_state: dict[str, Any]) -> str:
    """Create a short human-readable interpretation from decoded judgment state."""
    criteria = semantic_state.get("judgment_state", {}).get("criterion", {})
    concerns = semantic_state.get("dominant_concerns", [])
    top_criteria = sorted(criteria.items(), key=lambda item: item[1], reverse=True)[:2]
    if top_criteria and concerns:
        names = " and ".join(name.replace("_", " ") for name, _score in top_criteria)
        return f"This reviewer appears to prioritize {names}, with dominant concerns around {', '.join(concerns[:2])}."
    if top_criteria:
        names = " and ".join(name.replace("_", " ") for name, _score in top_criteria)
        return f"This reviewer appears to prioritize {names} in the scientific judgment."
    if concerns:
        return f"This reviewer expresses dominant concerns around {', '.join(concerns[:2])}."
    return "The decoded judgment state is low-confidence or diffuse across available labels."


def build_semantic_state(
    criterion_probabilities: dict[str, float],
    concern_probabilities: dict[str, float],
    tradeoff_probabilities: dict[str, float] | None,
    concern_taxonomy: dict[str, Any],
    top_k_concerns: int = 3,
) -> dict[str, Any]:
    """Build semantic judgment state without raw latent coordinates."""
    sorted_concerns = sorted(concern_probabilities.items(), key=lambda item: item[1], reverse=True)
    dominant = [taxonomy_display_name(label, concern_taxonomy) for label, score in sorted_concerns[:top_k_concerns] if score > 0.0]
    state = {
        "judgment_state": {
            "criterion": {label.lower(): round(float(score), 4) for label, score in criterion_probabilities.items()},
            "concerns": dominant,
            "tradeoffs": [
                label
                for label, score in sorted((tradeoff_probabilities or {}).items(), key=lambda item: item[1], reverse=True)[:3]
                if score > 0.0
            ],
        },
        "dominant_concerns": dominant,
    }
    state["evaluation_pattern"] = semantic_interpretation(state)
    return state


def assert_no_raw_dimensions(value: Any) -> None:
    """Raise if a semantic object exposes raw latent dimension keys."""
    if isinstance(value, dict):
        for key, child in value.items():
            if key in RAW_DIMENSION_KEYS or str(key).startswith("dim_"):
                raise ValueError(f"Raw latent dimension key is not allowed in semantic output: {key}")
            assert_no_raw_dimensions(child)
    elif isinstance(value, list):
        for child in value:
            assert_no_raw_dimensions(child)
