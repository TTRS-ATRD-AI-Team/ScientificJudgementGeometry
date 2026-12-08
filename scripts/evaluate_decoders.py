"""Evaluate linear and MLP readouts from raw-review z_J."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from decoder_common import read_episodes, read_json
from prepare_decoder_embeddings import build_targets, subset_episodes
from scientific_judgment_geometry.evaluation.judgment_probes import (
    ProbeTrainingConfig,
    train_action_probe,
    train_multilabel_probe,
    write_json,
)


def load_cached_embeddings(
    embedding_dir: Path,
) -> dict[str, dict[str, np.ndarray]]:
    arrays: dict[str, dict[str, np.ndarray]] = {"z_j": {}}
    for representation in arrays:
        for split in ("train", "validation", "test"):
            path = embedding_dir / f"{split}_{representation}.npy"
            if not path.exists():
                raise FileNotFoundError(
                    f"Missing {path}; run prepare_decoder_embeddings.py first."
                )
            arrays[representation][split] = np.load(path)
    return arrays


def load_split_episodes(
    embedding_dir: Path,
    episodes: list[Any],
) -> dict[str, list[Any]]:
    """Load episode order from the exact paper-disjoint embedding manifests."""
    by_id = {episode.episode_id: episode for episode in episodes}
    result: dict[str, list[Any]] = {}
    for split in ("train", "validation", "test"):
        rows = read_json(embedding_dir / f"{split}_episodes.json")
        ids = [str(row["episode_id"]) for row in rows]
        missing = [episode_id for episode_id in ids if episode_id not in by_id]
        if missing:
            raise ValueError(f"Missing episode IDs in {split}: {missing[:5]}")
        result[split] = [by_id[episode_id] for episode_id in ids]
    return result


def train_one_target(
    arrays: dict[str, np.ndarray],
    spec: dict[str, Any],
    config: ProbeTrainingConfig,
) -> dict[str, Any]:
    if spec["task_type"] == "multilabel":
        probe, _ = train_multilabel_probe(
            arrays["train"],
            spec["y"]["train"],
            arrays["validation"],
            spec["y"]["validation"],
            arrays["test"],
            spec["y"]["test"],
            spec["label_ids"],
            config,
        )
    else:
        probe, _ = train_action_probe(
            arrays["train"],
            spec["y"]["train"],
            arrays["validation"],
            spec["y"]["validation"],
            arrays["test"],
            spec["y"]["test"],
            spec["label_ids"],
            config,
        )
    return probe.metrics


def train_representation(
    name: str,
    arrays: dict[str, np.ndarray],
    targets: dict[str, dict[str, Any]],
    configs: list[ProbeTrainingConfig],
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "metadata": {
            "representation": name,
            "dimensions": {
                split: int(matrix.shape[1]) for split, matrix in arrays.items()
            },
        }
    }
    for config in configs:
        result[config.architecture] = {}
        for target_name, spec in targets.items():
            print(
                f"training {name}/{config.architecture}/{target_name}",
                flush=True,
            )
            result[config.architecture][target_name] = train_one_target(
                arrays,
                spec,
                config,
            )
    return result


def metric_value(
    metrics: dict[str, Any],
    target: str,
    architecture: str,
    key: str,
) -> float | None:
    value = (
        metrics.get(architecture, {})
        .get(target, {})
        .get("test", {})
        .get(key)
    )
    return float(value) if value is not None else None


def comparison_summary(results: dict[str, Any]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for architecture in ("linear", "mlp"):
        targets = sorted(
            {
                target
                for representation in results.values()
                for target in representation.get(architecture, {})
            }
        )
        for target in targets:
            metric = "accuracy" if target == "action_auxiliary" else "macro_f1"
            values = {
                name: metric_value(rep, target, architecture, metric)
                for name, rep in results.items()
            }
            valid = {name: value for name, value in values.items() if value is not None}
            if valid:
                rows.append(
                    {
                        "architecture": architecture,
                        "target": target,
                        "metric": metric,
                        "values": valid,
                        "best_representation": max(
                            valid,
                            key=lambda name: valid[name],
                        ),
                    }
                )
    return {"rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument(
        "--concern-taxonomy",
        type=Path,
        default=ROOT / "configs/concern_taxonomy.json",
    )
    parser.add_argument(
        "--action-map",
        type=Path,
        default=ROOT / "configs/action_normalization.json",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--probe-epochs", type=int, default=80)
    parser.add_argument("--probe-batch-size", type=int, default=128)
    parser.add_argument("--min-tradeoff-count", type=int, default=20)
    parser.add_argument("--max-episodes", type=int, default=None)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    episodes = subset_episodes(read_episodes(args.episodes), args.max_episodes)
    taxonomy = read_json(args.concern_taxonomy)
    action_labels = sorted(
        label
        for label in read_json(args.action_map)
        if not str(label).startswith("_")
    )
    embedding_dir = args.output_dir / "embeddings"
    episodes_by_split = load_split_episodes(embedding_dir, episodes)
    targets = build_targets(
        episodes_by_split,
        taxonomy,
        action_labels,
        args.min_tradeoff_count,
    )
    cached = load_cached_embeddings(embedding_dir)
    representations = {"z_j": cached["z_j"]}
    configs = [
        ProbeTrainingConfig(
            "linear",
            epochs=args.probe_epochs,
            batch_size=args.probe_batch_size,
            seed=args.seed,
        ),
        ProbeTrainingConfig(
            "mlp",
            epochs=args.probe_epochs,
            batch_size=args.probe_batch_size,
            seed=args.seed,
        ),
    ]
    comparison = {
        name: train_representation(name, arrays, targets, configs)
        for name, arrays in representations.items()
    }
    payload = {
        "comparison": comparison,
        "summary": comparison_summary(comparison),
    }
    output_path = args.output_dir / "decoder_readout.json"
    write_json(output_path, payload)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
