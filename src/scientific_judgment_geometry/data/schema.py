from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class SourceDocument:
    """Normalized source-review record consumed by the episode extractor."""

    source: str
    source_url: str
    source_id: str
    title: str = ""
    abstract: str = ""
    authors: list[str] = field(default_factory=list)
    domain: str = ""
    domain_l1: str = ""
    domain_l2: str = ""
    timestamp: str = ""
    decision: str = ""
    review_text: str = ""
    discussion_text: str = ""
    review_id: str = ""
    scores: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def text_for_episode(self) -> str:
        parts = [self.title, self.abstract, self.review_text, self.discussion_text]
        return "\n\n".join(part for part in parts if part)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ScientificJudgmentEpisode:
    """Structured judgment trace; decision is audit metadata, not a training target."""

    episode_id: str
    source: str
    domain: str
    research_object: str
    claim: str
    evidence: list[str]
    concerns: list[str]
    evaluation_criteria: list[str]
    tradeoffs: list[str]
    recommended_action: str
    decision: str
    confidence: float
    source_group_id: str = ""
    is_near_duplicate: bool = False

    def validate(self) -> None:
        required = {
            "episode_id": self.episode_id,
            "source": self.source,
            "research_object": self.research_object,
        }
        missing = [name for name, value in required.items() if not str(value).strip()]
        if missing:
            raise ValueError(f"ScientificJudgmentEpisode missing required fields: {', '.join(missing)}")
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError("Confidence must be in [0, 1].")
        for text in self.evidence:
            if not text.strip():
                raise ValueError("Evidence entries must not be empty.")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ScientificJudgmentEpisode":
        episode = cls(
            episode_id=data["episode_id"],
            source=data["source"],
            domain=str(data.get("domain") or ""),
            research_object=str(data.get("research_object") or ""),
            claim=str(data.get("claim") or ""),
            evidence=list(data.get("evidence") or []),
            concerns=list(data.get("concerns") or []),
            evaluation_criteria=list(data.get("evaluation_criteria") or []),
            tradeoffs=list(data.get("tradeoffs") or []),
            recommended_action=str(data.get("recommended_action") or ""),
            decision=str(data.get("decision") or ""),
            confidence=float(data.get("confidence", 0.0)),
            source_group_id=str(data.get("source_group_id", "")),
            is_near_duplicate=bool(data.get("is_near_duplicate", False)),
        )
        episode.validate()
        return episode
