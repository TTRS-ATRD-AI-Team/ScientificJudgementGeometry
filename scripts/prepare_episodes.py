"""Apply the validity, exact-duplicate, and near-duplicate rules reported in the paper."""

from __future__ import annotations

import argparse
import json
import re
import string
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scientific_judgment_geometry.data.datasets import format_judgment_trace
from scientific_judgment_geometry.data.schema import ScientificJudgmentEpisode


PLACEHOLDERS = {
    "none provided",
    "none identified",
    "none applied",
    "none discussed",
    "no recommended action",
}
UNKNOWN_ACTIONS = {
    "",
    "unknown",
    "other_action",
    "no recommended action",
    "(no recommended action)",
}
TRACE_LABELS = {
    "research claim",
    "evidence considered",
    "reviewer concerns",
    "evaluation criteria",
    "tradeoffs",
    "trade offs",
    "recommended action",
}


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, value: int) -> int:
        if self.parent[value] != value:
            self.parent[value] = self.find(self.parent[value])
        return self.parent[value]

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


def normalize_text(text: Any) -> str:
    normalized = unicodedata.normalize("NFKC", str(text or "")).casefold()
    normalized = normalized.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", normalized).strip()


def normalized_trace_text(episode: ScientificJudgmentEpisode) -> str:
    return normalize_text(format_judgment_trace(episode=episode))


def has_judgment_information(episode: ScientificJudgmentEpisode) -> bool:
    return any(
        [
            bool(episode.claim.strip()),
            any(value.strip() for value in episode.evidence),
            bool(episode.concerns),
            bool(episode.evaluation_criteria),
            bool(episode.tradeoffs),
            normalize_text(episode.recommended_action) not in UNKNOWN_ACTIONS,
        ]
    )


def formatted_trace_is_placeholder_only(episode: ScientificJudgmentEpisode) -> bool:
    tokens = set(normalized_trace_text(episode).split())
    allowed: set[str] = set()
    for value in [*PLACEHOLDERS, *TRACE_LABELS]:
        allowed.update(normalize_text(value).split())
    return bool(tokens) and tokens.issubset(allowed)


def invalid_reasons(episode: ScientificJudgmentEpisode) -> list[str]:
    reasons: list[str] = []
    if not episode.claim.strip():
        reasons.append("claim_empty")
    if not any(value.strip() for value in episode.evidence):
        reasons.append("evidence_empty")
    if not episode.concerns and not episode.evaluation_criteria and not episode.tradeoffs:
        reasons.append("concerns_criteria_tradeoffs_empty")
    if formatted_trace_is_placeholder_only(episode):
        reasons.append("formatted_trace_placeholder_only")
    if (
        normalize_text(episode.recommended_action) in UNKNOWN_ACTIONS
        and not has_judgment_information(episode)
    ):
        reasons.append("unknown_action_without_judgment_information")
    return reasons


def semantic_duplicate_key(episode: ScientificJudgmentEpisode) -> str:
    payload = {
        "claim": normalize_text(episode.claim),
        "evidence": sorted(
            normalize_text(value) for value in episode.evidence if normalize_text(value)
        ),
        "concerns": sorted(str(value) for value in episode.concerns),
        "criteria": sorted(str(value) for value in episode.evaluation_criteria),
        "tradeoffs": sorted(str(value) for value in episode.tradeoffs),
        "action": normalize_text(episode.recommended_action),
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def canonical_index(
    indices: list[int],
    episodes: list[ScientificJudgmentEpisode],
) -> int:
    def populated_fields(episode: ScientificJudgmentEpisode) -> int:
        return sum(
            [
                bool(episode.claim.strip()),
                any(value.strip() for value in episode.evidence),
                bool(episode.concerns),
                bool(episode.evaluation_criteria),
                bool(episode.tradeoffs),
                bool(episode.recommended_action.strip()),
            ]
        )

    return sorted(
        indices,
        key=lambda index: (
            -float(episodes[index].confidence),
            -populated_fields(episodes[index]),
            episodes[index].episode_id,
        ),
    )[0]


def near_duplicate_groups(texts: list[str], threshold: float) -> list[list[int]]:
    non_empty = [(index, text) for index, text in enumerate(texts) if text]
    if len(non_empty) < 2:
        return []
    original_indices = [index for index, _ in non_empty]
    corpus = [text for _, text in non_empty]
    vectors = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(5, 8),
        min_df=2,
        max_features=150_000,
        dtype=np.float32,
    ).fit_transform(corpus)
    if vectors.shape[1] == 0:
        return []
    radius = max(0.0, 1.0 - threshold)
    model = NearestNeighbors(metric="cosine", algorithm="brute", n_jobs=1).fit(vectors)
    distances, indices = model.radius_neighbors(vectors, radius=radius, return_distance=True)
    components = UnionFind(len(corpus))
    for row, (row_distances, row_indices) in enumerate(zip(distances, indices, strict=True)):
        for distance, neighbor in zip(row_distances, row_indices, strict=True):
            if int(neighbor) != row and float(distance) <= radius:
                components.union(row, int(neighbor))
    grouped: dict[int, list[int]] = defaultdict(list)
    for local_index in range(len(corpus)):
        grouped[components.find(local_index)].append(original_indices[local_index])
    return [sorted(group) for group in grouped.values() if len(group) >= 2]


def source_document_id(
    record: dict[str, Any],
    episode: ScientificJudgmentEpisode,
) -> str:
    value = (
        record.get("source_document_id")
        or record.get("source_id")
        or episode.research_object
    )
    return str(value or "unknown")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--near-duplicate-threshold", type=float, default=0.92)
    args = parser.parse_args()

    records: list[dict[str, Any]] = []
    with args.episodes.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    episodes = [ScientificJudgmentEpisode.from_dict(record) for record in records]

    valid_records: list[dict[str, Any]] = []
    valid_episodes: list[ScientificJudgmentEpisode] = []
    invalid_entries: list[dict[str, Any]] = []
    for row, (record, episode) in enumerate(zip(records, episodes, strict=True)):
        reasons = invalid_reasons(episode)
        if reasons:
            invalid_entries.append(
                {"row_index": row, "episode_id": episode.episode_id, "reasons": reasons}
            )
        else:
            valid_records.append(record)
            valid_episodes.append(episode)

    buckets: dict[str, list[int]] = defaultdict(list)
    for index, episode in enumerate(valid_episodes):
        buckets[semantic_duplicate_key(episode)].append(index)
    removed_duplicate_ids: set[str] = set()
    source_group_ids: dict[str, str] = {}
    duplicate_groups = 0
    for indices in buckets.values():
        if len(indices) == 1:
            episode = valid_episodes[indices[0]]
            source_group_ids[episode.episode_id] = (
                f"source:{episode.research_object}:{episode.episode_id}"
            )
            continue
        duplicate_groups += 1
        canonical = canonical_index(indices, valid_episodes)
        canonical_id = valid_episodes[canonical].episode_id
        for index in indices:
            episode_id = valid_episodes[index].episode_id
            source_group_ids[episode_id] = f"exact:{canonical_id}"
            if index != canonical:
                removed_duplicate_ids.add(episode_id)

    kept_records: list[dict[str, Any]] = []
    kept_episodes: list[ScientificJudgmentEpisode] = []
    for record, episode in zip(valid_records, valid_episodes, strict=True):
        if episode.episode_id not in removed_duplicate_ids:
            kept_records.append(record)
            kept_episodes.append(episode)

    near_groups = near_duplicate_groups(
        [normalized_trace_text(episode) for episode in kept_episodes],
        args.near_duplicate_threshold,
    )
    near_ids = {
        kept_episodes[index].episode_id
        for group in near_groups
        for index in group
    }
    cleaned: list[dict[str, Any]] = []
    for record, episode in zip(kept_records, kept_episodes, strict=True):
        group_id = source_group_ids.get(
            episode.episode_id,
            f"source:{source_document_id(record, episode)}:{episode.episode_id}",
        )
        cleaned.append(
            replace(
                episode,
                source_group_id=group_id,
                is_near_duplicate=episode.episode_id in near_ids,
            ).to_dict()
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for record in cleaned:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    summary = {
        "input_episode_count": len(records),
        "invalid_removed_count": len(invalid_entries),
        "exact_duplicate_groups": duplicate_groups,
        "exact_duplicate_removed_count": len(removed_duplicate_ids),
        "cleaned_episode_count": len(cleaned),
        "near_duplicate_groups_retained": len(near_groups),
        "near_duplicate_episodes_flagged": len(near_ids),
        "unique_source_group_count": len(
            {record.get("source_group_id") for record in cleaned}
        ),
        "source_counts": dict(
            sorted(Counter(record.get("source", "unknown") for record in cleaned).items())
        ),
        "domain_count": len({record.get("domain", "") for record in cleaned}),
        "concern_count": len(
            {label for record in cleaned for label in record.get("concerns", [])}
        ),
        "criterion_count": len(
            {
                label
                for record in cleaned
                for label in record.get("evaluation_criteria", [])
            }
        ),
        "tradeoff_count": len(
            {label for record in cleaned for label in record.get("tradeoffs", [])}
        ),
        "action_count": len(
            {record.get("recommended_action", "") for record in cleaned}
        ),
        "invalid_reason_counts": dict(
            sorted(
                Counter(
                    reason
                    for entry in invalid_entries
                    for reason in entry["reasons"]
                ).items()
            )
        ),
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
