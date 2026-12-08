from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from scientific_judgment_geometry.data.criteria import (
    canonical_criteria_for_trace,
    criteria_from_concerns,
    taxonomy_categories as _taxonomy_categories,
)
from scientific_judgment_geometry.data.schema import ScientificJudgmentEpisode


class LabelVocabulary:
    def __init__(self, values: list[str]) -> None:
        counts = Counter(value or "unknown" for value in values)
        self.index_to_label = [label for label, _ in sorted(counts.items())]
        self.label_to_index = {label: idx for idx, label in enumerate(self.index_to_label)}

    def encode(self, value: str) -> int:
        return self.label_to_index.get(value or "unknown", self.label_to_index.get("unknown", 0))

    def __len__(self) -> int:
        return len(self.index_to_label)


class MultiLabelVocabulary:
    """Maps label IDs to multi-hot indices."""

    def __init__(self, label_ids: list[str]) -> None:
        self.ids = sorted(set(label_ids))
        self.id_to_index = {lid: idx for idx, lid in enumerate(self.ids)}

    def encode_multi_hot(self, labels: list[str]) -> torch.Tensor:
        vec = torch.zeros(len(self.ids), dtype=torch.float)
        for label in labels:
            idx = self.id_to_index.get(label)
            if idx is not None:
                vec[idx] = 1.0
        return vec

    def decode_multi_hot(self, vec: torch.Tensor, threshold: float = 0.5) -> list[str]:
        return [self.ids[i] for i, v in enumerate(vec) if v >= threshold]

    def __len__(self) -> int:
        return len(self.ids)

    @classmethod
    def from_taxonomy(cls, taxonomy_path: str | Path) -> "MultiLabelVocabulary":
        taxonomy = json.loads(Path(taxonomy_path).read_text(encoding="utf-8"))
        ids = [k for k in taxonomy if not k.startswith("_")]
        return cls(ids)

    @classmethod
    def from_taxonomy_categories(cls, taxonomy_path: str | Path) -> "MultiLabelVocabulary":
        taxonomy = json.loads(Path(taxonomy_path).read_text(encoding="utf-8"))
        return cls(_taxonomy_categories(taxonomy))


def _criteria_from_concerns(concern_ids: list[str], taxonomy: dict) -> list[str]:
    """Map concern IDs to their taxonomy categories (evaluation criteria)."""
    return criteria_from_concerns(concern_ids, taxonomy)


def _canonical_criteria_for_episode(
    episode: ScientificJudgmentEpisode,
    canonical_categories: set[str],
    taxonomy: dict,
) -> list[str]:
    """Prefer canonical criteria and derive from concerns only when needed."""
    del canonical_categories
    return canonical_criteria_for_trace(episode.evaluation_criteria, episode.concerns, taxonomy)


class ScientificJudgmentDataset(Dataset):
    def __init__(
        self,
        episodes: list[ScientificJudgmentEpisode],
        domain_vocab: LabelVocabulary | None = None,
        concern_vocab: MultiLabelVocabulary | None = None,
        criterion_vocab: MultiLabelVocabulary | None = None,
        tradeoff_vocab: MultiLabelVocabulary | None = None,
        action_vocab: LabelVocabulary | None = None,
        taxonomy: dict | None = None,
    ) -> None:
        self.episodes = episodes
        self.domain_vocab = domain_vocab or LabelVocabulary([ep.domain for ep in episodes])
        self.action_vocab = action_vocab or LabelVocabulary([ep.recommended_action or "unknown" for ep in episodes])
        self._taxonomy = taxonomy or {}
        taxonomy_ids = [k for k in self._taxonomy if not k.startswith("_")]
        taxonomy_categories = _taxonomy_categories(self._taxonomy)

        all_concerns = sorted(set(c for ep in episodes for c in ep.concerns))
        if concern_vocab is not None:
            self.concern_vocab = concern_vocab
        elif taxonomy_ids:
            self.concern_vocab = MultiLabelVocabulary(taxonomy_ids)
        else:
            self.concern_vocab = MultiLabelVocabulary(all_concerns)

        self._canonical_criteria = [
            _canonical_criteria_for_episode(ep, set(taxonomy_categories), self._taxonomy)
            for ep in episodes
        ]
        all_criteria = sorted(
            set(
                c
                for labels in self._canonical_criteria
                for c in labels
            )
            if taxonomy_categories
            else set(c for ep in episodes for c in ep.evaluation_criteria)
        )
        if criterion_vocab is not None:
            self.criterion_vocab = criterion_vocab
        elif taxonomy_categories:
            self.criterion_vocab = MultiLabelVocabulary(taxonomy_categories)
        else:
            self.criterion_vocab = MultiLabelVocabulary(all_criteria)

        all_tradeoffs = sorted(set(t for ep in episodes for t in ep.tradeoffs))
        self.tradeoff_vocab = tradeoff_vocab or MultiLabelVocabulary(all_tradeoffs)

        # --- Startup guards: refuse to train if normalization failed ---
        if len(self.tradeoff_vocab) > 50:
            raise RuntimeError(
                f"Tradeoff types ({len(self.tradeoff_vocab)}) > 50 — "
                f"normalization has failed. Raw free-text tradeoffs are leaking into labels. "
                f"Ensure build_judgment_episodes.py loads a valid configs/tradeoff_taxonomy.json. "
                f"Re-run episode building with: --tradeoff-map configs/tradeoff_taxonomy.json"
            )
        if len(self.action_vocab) > 30:
            raise RuntimeError(
                f"Action labels ({len(self.action_vocab)}) > 30 — "
                f"normalization has failed. Raw free-text actions are leaking into labels. "
                f"Ensure build_judgment_episodes.py loads a valid configs/action_normalization.json. "
                f"Re-run episode building with: --action-map configs/action_normalization.json"
            )
        if len(self.concern_vocab) > 50:
            raise RuntimeError(
                f"Concern labels ({len(self.concern_vocab)}) > 50 — "
                f"normalization has failed. Raw free-text concerns are leaking into labels. "
                f"Ensure training uses configs/concern_taxonomy.json."
            )
        if len(self.criterion_vocab) > 20:
            raise RuntimeError(
                f"Criterion labels ({len(self.criterion_vocab)}) > 20 — "
                f"normalization has failed. Raw free-text criteria are leaking into labels. "
                f"Ensure criteria are canonical taxonomy categories."
            )

    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, index: int) -> dict[str, Any]:
        episode = self.episodes[index]
        criteria = self._canonical_criteria[index] if self._taxonomy else episode.evaluation_criteria
        text = format_judgment_trace(episode=episode, criteria=criteria)
        domain_label = self.domain_vocab.encode(episode.domain)
        action_label = self.action_vocab.encode(episode.recommended_action or "unknown")
        concern_vec = self.concern_vocab.encode_multi_hot(episode.concerns)
        criterion_vec = self.criterion_vocab.encode_multi_hot(criteria)
        tradeoff_vec = self.tradeoff_vocab.encode_multi_hot(episode.tradeoffs)
        return {
            "episode_id": episode.episode_id,
            "input_text": text,
            "concern_labels": concern_vec,
            "criterion_labels": criterion_vec,
            "tradeoff_labels": tradeoff_vec,
            "domain_label": domain_label,
            "domain_name": episode.domain or "unknown",
            "action_label": action_label,
            "action_name": episode.recommended_action or "unknown",
            "source": episode.source,
            "source_group_id": episode.source_group_id,
            "is_near_duplicate": episode.is_near_duplicate,
        }


def format_judgment_trace(
    episode: ScientificJudgmentEpisode | None = None,
    *,
    claim: str = "",
    evidence: list[str] | None = None,
    concerns: list[str] | None = None,
    criteria: list[str] | None = None,
    tradeoffs: list[str] | None = None,
    action: str = "",
) -> str:
    """Format a judgment trace with the shared training/inference text template."""
    if episode is not None:
        claim = episode.claim
        evidence = episode.evidence
        concerns = episode.concerns
        criteria = episode.evaluation_criteria if criteria is None else criteria
        tradeoffs = episode.tradeoffs
        action = episode.recommended_action

    evidence_text = "; ".join(evidence or []) if evidence else "(none provided)"
    concerns_text = "; ".join(concerns or []) if concerns else "(none identified)"
    criteria_text = "; ".join(criteria or []) if criteria else "(none applied)"
    tradeoffs_text = "; ".join(tradeoffs or []) if tradeoffs else "(none discussed)"
    action_text = action or "(no recommended action)"

    return (
        f"Research Claim:\n{claim}\n\n"
        f"Evidence Considered:\n{evidence_text}\n\n"
        f"Reviewer Concerns:\n{concerns_text}\n\n"
        f"Evaluation Criteria:\n{criteria_text}\n\n"
        f"Trade-offs:\n{tradeoffs_text}\n\n"
        f"Recommended Action:\n{action_text}"
    )


_format_judgment_trace = format_judgment_trace
