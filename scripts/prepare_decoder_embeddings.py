"""Encode original review text for the paper's frozen-decoder comparison."""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from decoder_common import (
    exact_episode_review_pairs,
    instantiate_model,
    read_episodes,
    read_jsonl,
    split_episodes,
)
from scientific_judgment_geometry.data.schema import ScientificJudgmentEpisode
from scientific_judgment_geometry.evaluation.judgment_probes import (
    CRITERION_LABELS,
    build_action_targets,
    build_grouped_concern_targets,
    build_multilabel_targets,
    eligible_multilabels,
    write_json,
)


REPRESENTATION_KEYS = ("z_j",)


def review_text_for_pair(
    episode: ScientificJudgmentEpisode,
    source: dict[str, Any],
) -> str:
    review_text = str((source or {}).get("review_text") or "").strip()
    if not review_text:
        raise ValueError(f"Empty review text for episode {episode.episode_id}")
    return review_text


def subset_episodes(
    episodes: list[ScientificJudgmentEpisode],
    max_episodes: int | None,
) -> list[ScientificJudgmentEpisode]:
    if max_episodes is None or max_episodes >= len(episodes):
        return episodes
    return episodes[:max_episodes]


def group_by_split(
    episodes: list[ScientificJudgmentEpisode],
    split_manifest: dict[str, Any],
    episode_to_group: dict[str, str],
) -> dict[str, list[int]]:
    rows: dict[str, list[int]] = defaultdict(list)
    for index, episode in enumerate(episodes):
        group = episode_to_group[episode.episode_id]
        rows[split_manifest["group_to_split"][group]].append(index)
    return rows


def encode_frozen_representations(
    pairs: list[tuple[ScientificJudgmentEpisode, dict[str, Any]]],
    checkpoint: dict[str, Any],
    batch_size: int,
) -> dict[str, np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = instantiate_model(checkpoint, device)
    texts = [review_text_for_pair(episode, source) for episode, source in pairs]
    arrays: dict[str, list[np.ndarray]] = {key: [] for key in REPRESENTATION_KEYS}
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            outputs = model(
                **model.tokenize(texts[start : start + batch_size], device=device)
            )
            for key in REPRESENTATION_KEYS:
                arrays[key].append(
                    outputs[key].detach().cpu().numpy().astype(np.float32)
                )
    return {key: np.vstack(chunks) for key, chunks in arrays.items()}


def cache_embeddings(
    output_dir: Path,
    representations: dict[str, np.ndarray],
    episodes: list[ScientificJudgmentEpisode],
    split_rows: dict[str, list[int]],
    episode_to_group: dict[str, str],
    metadata: dict[str, Any],
) -> None:
    embedding_dir = output_dir / "embeddings"
    embedding_dir.mkdir(parents=True, exist_ok=True)
    for split, indices in split_rows.items():
        index_array = np.asarray(indices, dtype=int)
        for key, matrix in representations.items():
            np.save(embedding_dir / f"{split}_{key}.npy", matrix[index_array])
        write_json(
            embedding_dir / f"{split}_episodes.json",
            [
                {
                    "episode_id": episodes[index].episode_id,
                    "domain": episodes[index].domain,
                    "research_object": episodes[index].research_object,
                    "source": episodes[index].source,
                    "paper_group_id": episode_to_group[
                        episodes[index].episode_id
                    ],
                }
                for index in indices
            ],
        )
    write_json(embedding_dir / "metadata.json", metadata)


def build_targets(
    split_episodes: dict[str, list[ScientificJudgmentEpisode]],
    taxonomy: dict[str, Any],
    action_labels: list[str],
    min_tradeoff_count: int,
) -> dict[str, dict[str, Any]]:
    """Build the exact targets used by the direct decoder table."""
    train_episodes = split_episodes["train"]
    raw_concern_labels = sorted(
        label for label in taxonomy if not str(label).startswith("_")
    )
    grouped_concern_labels, _ = build_grouped_concern_targets(
        train_episodes,
        taxonomy,
    )
    tradeoff_labels = eligible_multilabels(
        train_episodes,
        "tradeoffs",
        min_tradeoff_count,
    )
    targets: dict[str, dict[str, Any]] = {
        "criterion": {"task_type": "multilabel", "label_ids": CRITERION_LABELS},
        "concern_raw": {
            "task_type": "multilabel",
            "label_ids": raw_concern_labels,
        },
        "concern_grouped": {
            "task_type": "multilabel",
            "label_ids": grouped_concern_labels,
        },
        "action_auxiliary": {
            "task_type": "action",
            "label_ids": action_labels,
        },
    }
    if tradeoff_labels:
        targets["tradeoff"] = {
            "task_type": "multilabel",
            "label_ids": tradeoff_labels,
        }
    for name, spec in targets.items():
        spec["y"] = {}
        for split, rows in split_episodes.items():
            if name == "criterion":
                spec["y"][split] = build_multilabel_targets(
                    rows,
                    spec["label_ids"],
                    "evaluation_criteria",
                )
            elif name == "concern_raw":
                spec["y"][split] = build_multilabel_targets(
                    rows,
                    spec["label_ids"],
                    "concerns",
                )
            elif name == "concern_grouped":
                _, values = build_grouped_concern_targets(
                    rows,
                    taxonomy,
                    spec["label_ids"],
                )
                spec["y"][split] = values
            elif name == "tradeoff":
                spec["y"][split] = build_multilabel_targets(
                    rows,
                    spec["label_ids"],
                    "tradeoffs",
                )
            elif name == "action_auxiliary":
                spec["y"][split] = build_action_targets(
                    rows,
                    spec["label_ids"],
                )
    return targets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--raw-episodes", type=Path, required=True)
    parser.add_argument("--source-documents", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-episodes", type=int, default=None)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    episodes = subset_episodes(read_episodes(args.episodes), args.max_episodes)
    raw_episode_rows = read_jsonl(args.raw_episodes)
    source_rows = read_jsonl(args.source_documents)
    pairs, episode_to_group, pairing_audit = exact_episode_review_pairs(
        episodes,
        raw_episode_rows,
        source_rows,
    )
    split_manifest = split_episodes(
        episodes,
        args.seed,
        args.train_ratio,
        args.validation_ratio,
        episode_to_group,
    )
    split_rows = group_by_split(episodes, split_manifest, episode_to_group)
    missing = {
        split
        for split in ("train", "validation", "test")
        if split not in split_rows or not split_rows[split]
    }
    if missing:
        raise RuntimeError(f"Missing non-empty split(s): {sorted(missing)}")
    representations = encode_frozen_representations(
        pairs,
        checkpoint,
        args.batch_size,
    )
    cache_embeddings(
        args.output_dir,
        representations,
        episodes,
        split_rows,
        episode_to_group,
        {
            "checkpoint": str(args.checkpoint),
            "episode_count": len(episodes),
            "frozen_encoder": True,
            "pairing": pairing_audit,
            "representation_dimensions": {
                key: int(value.shape[1]) for key, value in representations.items()
            },
            "split": {
                key: value
                for key, value in split_manifest.items()
                if key != "group_to_split"
            },
        },
    )
    print(f"Wrote frozen decoder embeddings to {args.output_dir / 'embeddings'}")


if __name__ == "__main__":
    main()
