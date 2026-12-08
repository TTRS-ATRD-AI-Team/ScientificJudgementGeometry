"""Utilities for mapping free-text evaluation criteria to canonical categories."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

DEFAULT_CRITERION_TRIGGERS: dict[str, list[str]] = {
    "Methodology": [
        "experimental rigor",
        "methodological",
        "methodology",
        "method",
        "reproducibility",
        "protocol",
        "metric",
        "analysis",
        "design",
        "control",
        "confounding",
        "robustness",
        "sensitivity",
        "scalability",
        "computational efficiency",
        "transparency",
        "completeness",
    ],
    "Evidence": [
        "evidence",
        "empirical",
        "validation",
        "statistical significance",
        "sample",
        "data",
        "performance",
        "result",
        "support",
        "sufficiency",
        "consistency",
        "interpretation",
        "baseline",
        "comparison",
        "comparative",
    ],
    "Soundness": [
        "soundness",
        "logical",
        "logic",
        "validity",
        "scientific validity",
        "scientific accuracy",
        "accuracy",
        "correctness",
        "theoretical soundness",
        "theoretical consistency",
        "theoretical justification",
        "assumption",
    ],
    "Clarity": [
        "clarity",
        "presentation",
        "writing",
        "readability",
        "organization",
        "definition",
        "figure",
        "communication",
    ],
    "Impact": [
        "impact",
        "significance",
        "practical",
        "utility",
        "broader",
        "context",
        "scope",
        "applicability",
        "relevance",
        "importance",
        "contribution",
    ],
    "Novelty": [
        "novelty",
        "originality",
        "innovation",
        "incremental",
        "generalizability",
        "generalization",
    ],
    "Ethics": [
        "ethics",
        "ethical",
        "privacy",
        "consent",
        "bias",
        "fairness",
        "safety",
    ],
}


def taxonomy_categories(taxonomy: Mapping[str, Any]) -> list[str]:
    """Return canonical evaluation-criterion categories from the concern taxonomy."""
    categories = {
        value.get("category", "")
        for key, value in taxonomy.items()
        if not key.startswith("_") and isinstance(value, Mapping) and value.get("category", "")
    }
    return sorted(categories)


def criteria_from_concerns(concern_ids: list[str], taxonomy: Mapping[str, Any]) -> list[str]:
    """Map concern IDs to their taxonomy categories."""
    criteria: set[str] = set()
    for cid in concern_ids:
        entry = taxonomy.get(cid, {})
        if isinstance(entry, Mapping):
            category = entry.get("category", "")
            if category:
                criteria.add(str(category))
    return sorted(criteria)


def normalize_criteria(
    raw_criteria: list[str],
    taxonomy: Mapping[str, Any],
    unmapped_tracker: dict[str, int] | None = None,
) -> list[str]:
    """Map raw/free-text criteria strings to canonical taxonomy categories."""
    categories = taxonomy_categories(taxonomy)
    if not categories:
        return []

    by_lower = {category.lower(): category for category in categories}
    trigger_map = _criterion_trigger_map(categories)
    canonical: list[str] = []

    for raw in raw_criteria:
        if not isinstance(raw, str) or not raw.strip():
            continue
        lowered = raw.strip().lower()
        matched = by_lower.get(lowered)
        if matched is None:
            matched = _match_trigger(lowered, trigger_map)
        if matched is not None:
            if matched not in canonical:
                canonical.append(matched)
        elif unmapped_tracker is not None:
            unmapped_tracker[lowered] = unmapped_tracker.get(lowered, 0) + 1

    return sorted(canonical)


def canonical_criteria_for_trace(
    raw_criteria: list[str],
    concern_ids: list[str],
    taxonomy: Mapping[str, Any],
    unmapped_tracker: dict[str, int] | None = None,
) -> list[str]:
    """Prefer normalized extracted criteria and infer from concerns only when absent."""
    canonical = normalize_criteria(raw_criteria, taxonomy, unmapped_tracker)
    if canonical:
        return canonical
    return criteria_from_concerns(concern_ids, taxonomy)


def _criterion_trigger_map(categories: list[str]) -> dict[str, list[str]]:
    present = set(categories)
    return {
        category: [category.lower(), *DEFAULT_CRITERION_TRIGGERS.get(category, [])]
        for category in DEFAULT_CRITERION_TRIGGERS
        if category in present
    }


def _match_trigger(text: str, trigger_map: dict[str, list[str]]) -> str | None:
    for category, triggers in trigger_map.items():
        for trigger in triggers:
            if _fuzzy_match(text, trigger):
                return category
    return None


def _fuzzy_match(text: str, pattern: str) -> bool:
    if pattern in text:
        return True
    if " " in pattern:
        words = pattern.split()
        return all(word in text for word in words)
    return False
