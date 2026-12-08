"""Reproduce the leave-one-domain-out linear-probe transfer table."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from representation_io import l2_normalize, read_embedding_bundle, write_json
from scientific_judgment_geometry.data.schema import ScientificJudgmentEpisode
from scientific_judgment_geometry.evaluation.judgment_probes import (
    CRITERION_LABELS,
    ProbeTrainingConfig,
    build_grouped_concern_targets,
    build_multilabel_targets,
    eligible_multilabels,
    train_multilabel_probe,
)


TARGETS = ("criterion", "concern_grouped", "tradeoff")


def label_set(item: dict[str, Any], field: str) -> set[str]:
    values = item.get(field, [])
    if values is None:
        return set()
    if isinstance(values, str):
        return {values} if values else set()
    return {str(value) for value in values if str(value)}


def metadata_to_episodes(
    items: list[dict[str, Any]],
) -> list[ScientificJudgmentEpisode]:
    episodes: list[ScientificJudgmentEpisode] = []
    for index, item in enumerate(items):
        episodes.append(
            ScientificJudgmentEpisode(
                episode_id=str(item.get("episode_id") or f"episode_{index}"),
                source=str(item.get("source") or ""),
                domain=str(item.get("domain") or ""),
                research_object=str(
                    item.get("source_document_id")
                    or item.get("research_object")
                    or index
                ),
                claim=str(item.get("claim") or ""),
                evidence=[],
                concerns=sorted(label_set(item, "concerns")),
                evaluation_criteria=sorted(label_set(item, "criteria")),
                tradeoffs=sorted(label_set(item, "tradeoffs")),
                recommended_action=str(item.get("recommended_action") or ""),
                decision=str(item.get("decision") or ""),
                confidence=float(item.get("confidence") or 0.0),
                source_group_id=str(
                    item.get("source_document_id")
                    or item.get("episode_id")
                    or index
                ),
            )
        )
    return episodes


def stable_group_key(episode: ScientificJudgmentEpisode) -> str:
    return episode.source_group_id or (
        f"{episode.source}:{episode.research_object}:{episode.episode_id}"
    )


def leave_domain_indices(
    episodes: list[ScientificJudgmentEpisode],
    domain: str,
    seed: int,
) -> dict[str, np.ndarray]:
    test = np.asarray(
        [index for index, episode in enumerate(episodes) if episode.domain == domain],
        dtype=int,
    )
    groups: dict[str, list[int]] = defaultdict(list)
    for index, episode in enumerate(episodes):
        if episode.domain != domain:
            groups[stable_group_key(episode)].append(index)
    ordered = sorted(
        groups,
        key=lambda key: hashlib.sha256(
            f"ldo:{seed}:{domain}:{key}".encode("utf-8")
        ).hexdigest(),
    )
    validation_count = max(1, int(len(ordered) * 0.10))
    validation_groups = set(ordered[:validation_count])
    train: list[int] = []
    validation: list[int] = []
    for group, rows in groups.items():
        (validation if group in validation_groups else train).extend(rows)
    return {
        "train": np.asarray(sorted(train), dtype=int),
        "validation": np.asarray(sorted(validation), dtype=int),
        "test": test,
    }


def build_targets(
    episodes: list[ScientificJudgmentEpisode],
    taxonomy: dict[str, Any],
    min_tradeoff_count: int,
) -> dict[str, dict[str, Any]]:
    grouped_labels, grouped_targets = build_grouped_concern_targets(
        episodes,
        taxonomy,
    )
    tradeoff_labels = eligible_multilabels(
        episodes,
        "tradeoffs",
        min_tradeoff_count,
    )
    return {
        "criterion": {
            "label_ids": CRITERION_LABELS,
            "y": build_multilabel_targets(
                episodes,
                CRITERION_LABELS,
                "evaluation_criteria",
            ),
        },
        "concern_grouped": {
            "label_ids": grouped_labels,
            "y": grouped_targets,
        },
        "tradeoff": {
            "label_ids": tradeoff_labels,
            "y": build_multilabel_targets(
                episodes,
                tradeoff_labels,
                "tradeoffs",
            ),
        },
    }


def finite_mean(values: list[float]) -> float | None:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    return float(np.mean(clean)) if clean else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--representation-dir", type=Path, required=True)
    parser.add_argument(
        "--taxonomy",
        type=Path,
        default=ROOT / "configs/concern_taxonomy.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--probe-epochs", type=int, default=60)
    parser.add_argument("--probe-hidden-size", type=int, default=128)
    parser.add_argument("--probe-batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--min-tradeoff-count", type=int, default=20)
    args = parser.parse_args()

    items, _raw_z_j, z_d = read_embedding_bundle(
        args.representation_dir / "episode_embeddings.jsonl"
    )
    z_j = np.load(
        args.representation_dir / "domain_residualized_zj.npy"
    ).astype(np.float32)
    raw_scibert = np.load(
        args.representation_dir / "raw_scibert.npy"
    ).astype(np.float32)
    if len({len(items), len(z_j), len(z_d), len(raw_scibert)}) != 1:
        raise ValueError("Representation rows are not aligned.")
    representations = {
        "z_J": l2_normalize(z_j).astype(np.float32),
        "z_D": l2_normalize(z_d).astype(np.float32),
        "raw_scibert": l2_normalize(raw_scibert).astype(np.float32),
    }
    episodes = metadata_to_episodes(items)
    taxonomy = json.loads(args.taxonomy.read_text(encoding="utf-8"))
    targets = build_targets(episodes, taxonomy, args.min_tradeoff_count)
    domain_counts = Counter(episode.domain for episode in episodes)
    domains = sorted(domain_counts, key=lambda value: (-domain_counts[value], value))
    config = ProbeTrainingConfig(
        architecture="linear",
        hidden_size=args.probe_hidden_size,
        epochs=args.probe_epochs,
        batch_size=args.probe_batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=args.seed,
    )

    rows: list[dict[str, Any]] = []
    for domain in domains:
        split = leave_domain_indices(episodes, domain, args.seed)
        for representation_name, matrix in representations.items():
            for target_name in TARGETS:
                spec = targets[target_name]
                probe, _ = train_multilabel_probe(
                    matrix[split["train"]],
                    spec["y"][split["train"]],
                    matrix[split["validation"]],
                    spec["y"][split["validation"]],
                    matrix[split["test"]],
                    spec["y"][split["test"]],
                    spec["label_ids"],
                    config,
                )
                rows.append(
                    {
                        "heldout_domain": domain,
                        "representation": representation_name,
                        "target": target_name,
                        "test_macro_f1": probe.metrics["test"]["macro_f1"],
                        "test_micro_f1": probe.metrics["test"]["micro_f1"],
                        "train_n": len(split["train"]),
                        "validation_n": len(split["validation"]),
                        "test_n": len(split["test"]),
                    }
                )
                print(
                    f"{domain}: {representation_name}/{target_name} complete",
                    flush=True,
                )

    by_target: dict[str, Any] = {}
    overall: dict[str, Any] = {}
    for representation_name in representations:
        target_entries: dict[str, Any] = {}
        for target_name in TARGETS:
            selected = [
                row
                for row in rows
                if row["representation"] == representation_name
                and row["target"] == target_name
            ]
            target_entries[target_name] = {
                "macro_f1": finite_mean(
                    [row["test_macro_f1"] for row in selected]
                ),
                "micro_f1": finite_mean(
                    [row["test_micro_f1"] for row in selected]
                ),
                "heldout_domains": len(selected),
            }
        by_target[representation_name] = target_entries
        overall[representation_name] = {
            "macro_f1": finite_mean(
                [target_entries[target]["macro_f1"] for target in TARGETS]
            ),
            "micro_f1": finite_mean(
                [target_entries[target]["micro_f1"] for target in TARGETS]
            ),
        }

    payload = {
        "protocol": "leave-one-domain-out linear probes",
        "domain_counts": dict(domain_counts.most_common()),
        "by_target": by_target,
        "paper_table_average_over_targets": overall,
        "per_domain_rows": rows,
    }
    write_json(args.output, payload)
    print(json.dumps(overall, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
