"""Shared data and model helpers for the frozen-decoder experiment."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scientific_judgment_geometry.data.schema import ScientificJudgmentEpisode
from scientific_judgment_geometry.models.encoder import EncoderConfig, ScientificJudgmentEncoder


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def read_episodes(path: Path) -> list[ScientificJudgmentEpisode]:
    return [ScientificJudgmentEpisode.from_dict(row) for row in read_jsonl(path)]


def stable_group_key(episode: ScientificJudgmentEpisode) -> str:
    """Return the deduplication-group key retained for corpus auditing."""
    return episode.source_group_id or f"{episode.source}:{episode.research_object}:{episode.episode_id}"


TITLE_NORMALIZER = re.compile(r"[^a-z0-9]+")
REVIEW_SUFFIX = re.compile(
    r"(?i)(#?review[_:\-]?[A-Za-z0-9_.-]+|"
    r"[_\-/]reviewer[_\-/]?[A-Za-z0-9_.-]+|"
    r"[_\-/]round[_\-/]?[A-Za-z0-9_.-]+)$"
)


def normalize_title(text: str) -> str:
    return TITLE_NORMALIZER.sub(" ", str(text or "").lower()).strip()


def strip_review_suffix(source_id: str) -> str:
    value = str(source_id or "").strip()
    if "#review" in value.lower():
        return re.split(r"(?i)#review", value, maxsplit=1)[0]
    previous = None
    current = value
    while previous != current:
        previous = current
        current = REVIEW_SUFFIX.sub("", current).strip("#_-/:")
    return current or value


def paper_group_key(
    source_row: dict[str, Any],
    episode: ScientificJudgmentEpisode,
) -> tuple[str, str]:
    """Resolve a paper/manuscript identifier without reviewer-level IDs."""
    source = str(source_row.get("source") or episode.source or "unknown")
    metadata = source_row.get("metadata") or {}
    for key in ("forum_id", "forum", "paper_id", "manuscript_id", "submission_id", "doi"):
        value = metadata.get(key)
        if str(value or "").strip():
            return f"{source}:{key}:{value}", key
    stripped = strip_review_suffix(str(source_row.get("source_id") or ""))
    if stripped:
        return f"{source}:source_id:{stripped}", "source_id_without_review_suffix"
    title = normalize_title(str(source_row.get("title") or episode.research_object))
    digest = hashlib.sha256(title.encode("utf-8")).hexdigest()[:24]
    return f"{source}:title:{digest}", "title_hash_fallback"


def episode_signature(row: dict[str, Any] | ScientificJudgmentEpisode) -> str:
    if isinstance(row, ScientificJudgmentEpisode):
        payload = {
            "claim": row.claim,
            "evidence": row.evidence,
            "concerns": row.concerns,
            "evaluation_criteria": row.evaluation_criteria,
            "tradeoffs": row.tradeoffs,
            "recommended_action": row.recommended_action,
        }
    else:
        payload = {
            "claim": row.get("claim"),
            "evidence": row.get("evidence") or [],
            "concerns": row.get("concerns") or [],
            "evaluation_criteria": row.get("evaluation_criteria") or [],
            "tradeoffs": row.get("tradeoffs") or [],
            "recommended_action": row.get("recommended_action"),
        }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def exact_episode_review_pairs(
    episodes: list[ScientificJudgmentEpisode],
    raw_episode_rows: list[dict[str, Any]],
    source_rows: list[dict[str, Any]],
) -> tuple[
    list[tuple[ScientificJudgmentEpisode, dict[str, Any]]],
    dict[str, str],
    dict[str, Any],
]:
    """Join cleaned episodes to original reviews through row-aligned raw episodes."""
    if len(raw_episode_rows) != len(source_rows):
        raise ValueError(
            "Raw episode/source row count mismatch: "
            f"{len(raw_episode_rows)} != {len(source_rows)}"
        )
    candidates: dict[
        str, list[tuple[dict[str, Any], dict[str, Any], int]]
    ] = defaultdict(list)
    for row_index, (episode_row, source_row) in enumerate(
        zip(raw_episode_rows, source_rows, strict=True)
    ):
        episode_id = str(episode_row.get("episode_id") or "")
        if not episode_id:
            raise ValueError(f"Raw episode row {row_index} has no episode_id")
        if str(episode_row.get("source") or "") != str(source_row.get("source") or ""):
            raise ValueError(f"Raw episode/source mismatch at row {row_index}")
        candidates[episode_id].append((episode_row, source_row, row_index))

    pairs: list[tuple[ScientificJudgmentEpisode, dict[str, Any]]] = []
    episode_to_paper: dict[str, str] = {}
    group_methods: Counter[str] = Counter()
    duplicate_resolved = 0
    for episode in episodes:
        rows = candidates.get(episode.episode_id, [])
        if not rows:
            raise ValueError(f"No raw source row for episode {episode.episode_id}")
        if len(rows) == 1:
            source_row = rows[0][1]
        else:
            signature = episode_signature(episode)
            matches = [
                source_row
                for raw_row, source_row, _ in rows
                if episode_signature(raw_row) == signature
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"Ambiguous raw source rows for episode {episode.episode_id}"
                )
            source_row = matches[0]
            duplicate_resolved += 1
        if not str(source_row.get("review_text") or "").strip():
            raise ValueError(f"Empty review text for episode {episode.episode_id}")
        group, method = paper_group_key(source_row, episode)
        episode_to_paper[episode.episode_id] = group
        group_methods[method] += 1
        pairs.append((episode, source_row))
    return pairs, episode_to_paper, {
        "episode_count": len(episodes),
        "matched_count": len(pairs),
        "missing_count": 0,
        "empty_review_text_count": 0,
        "structured_trace_fallback_count": 0,
        "duplicate_episode_ids_resolved": duplicate_resolved,
        "paper_group_method_counts": dict(group_methods),
    }


def split_episodes(
    episodes: list[ScientificJudgmentEpisode],
    seed: int,
    train_ratio: float,
    val_ratio: float,
    episode_to_group: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Create the deterministic paper-group-disjoint 80/10/10 split."""
    groups: dict[str, list[ScientificJudgmentEpisode]] = defaultdict(list)
    for episode in episodes:
        group = (
            episode_to_group[episode.episode_id]
            if episode_to_group is not None
            else stable_group_key(episode)
        )
        groups[group].append(episode)
    ordered_groups = sorted(
        groups,
        key=lambda key: hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest(),
    )
    train_cut = int(len(ordered_groups) * train_ratio)
    val_cut = int(len(ordered_groups) * (train_ratio + val_ratio))
    group_to_split: dict[str, str] = {}
    for index, group in enumerate(ordered_groups):
        if index < train_cut:
            split = "train"
        elif index < val_cut:
            split = "validation"
        else:
            split = "test"
        group_to_split[group] = split

    split_counts: Counter[str] = Counter()
    split_group_counts: Counter[str] = Counter()
    for group, items in groups.items():
        split = group_to_split[group]
        split_group_counts[split] += 1
        split_counts[split] += len(items)
    return {
        "strategy": "deterministic paper/manuscript-group-disjoint split",
        "seed": seed,
        "ratios": {
            "train": train_ratio,
            "validation": val_ratio,
            "test": 1.0 - train_ratio - val_ratio,
        },
        "episode_counts": dict(split_counts),
        "group_counts": dict(split_group_counts),
        "group_to_split": group_to_split,
    }


def instantiate_model(
    checkpoint: dict[str, Any],
    device: torch.device,
) -> ScientificJudgmentEncoder:
    """Load and freeze the trained encoder."""
    model = ScientificJudgmentEncoder(
        EncoderConfig(**checkpoint.get("config", {})),
        num_concern_types=int(checkpoint["num_concern_types"]),
        num_criterion_types=int(checkpoint["num_criterion_types"]),
        num_domain_labels=int(checkpoint["num_domain_labels"]),
        num_action_labels=int(checkpoint["num_action_labels"]),
        num_tradeoff_types=int(checkpoint["num_tradeoff_types"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model
