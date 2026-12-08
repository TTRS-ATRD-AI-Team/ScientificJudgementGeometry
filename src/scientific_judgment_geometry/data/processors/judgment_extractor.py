from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from scientific_judgment_geometry.data.criteria import normalize_criteria
from scientific_judgment_geometry.data.schema import ScientificJudgmentEpisode, SourceDocument

JUDGMENT_EXTRACTION_PROMPT = """Analyze this peer review and extract the scientific judgment structure.

TAXONOMY OF CONCERNS (use these exact IDs):
{taxonomy}

REVIEW TEXT:
{review_text}

Extract the following elements from the review:

{{
  "claim": "What specific claim or finding is being evaluated?",
  "evidence": ["Evidence item 1 the reviewer considers relevant", "Evidence item 2", ...],
  "concerns": ["taxonomy_concern_id_1", "taxonomy_concern_id_2", ...],
  "evaluation_criteria": ["Criterion 1 applied", "Criterion 2 applied", ...],
  "tradeoffs": ["Tradeoff 1 considered", "Tradeoff 2 considered", ...],
  "recommended_action": "What action does the reviewer recommend?",
  "decision": "accept|reject|revision|uncertain",
  "confidence": 0.8
}}

Rules:
- "claim": Extract the core scientific claim the reviewer is evaluating. One sentence.
- "evidence": List the specific evidence items the reviewer discusses (1-3 items).
- "concerns": Select ONLY from the taxonomy IDs above. Use empty list [] if none apply.
- "evaluation_criteria": What standards does the reviewer apply? (e.g., "Experimental Rigor", "Novelty", "Clarity", "Reproducibility", "Impact", "Ethics")
- "tradeoffs": What conflicting considerations does the reviewer weigh? (e.g., "novelty vs rigor", "scope vs depth")
- "recommended_action": What should happen next? One sentence.
- "decision": The final recommendation: "accept", "reject", "revision", or "uncertain".
- "confidence": 0.0 to 1.0, how confident the reviewer is in their assessment.

IMPORTANT: Output ONLY a valid JSON object starting with {{ and ending with }}. Do NOT include any explanation, analysis, thinking process, or commentary outside the JSON. The first character of your response must be {{."""


class JudgmentExtractor:
    """Extract ScientificJudgmentEpisode from review text using LLM structured extraction."""

    def __init__(
        self,
        completion_fn: Any | None = None,
        taxonomy: dict | None = None,
        prompt_template: str = JUDGMENT_EXTRACTION_PROMPT,
        cache_dir: str | Path | None = None,
        decision_map: dict[str, str] | None = None,
        action_map: dict[str, str] | None = None,
        tradeoff_map: dict[str, dict] | None = None,
    ) -> None:
        self.completion_fn = completion_fn
        self.taxonomy = taxonomy or {}
        self.prompt_template = prompt_template
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.decision_map = decision_map or {}
        self.action_map = action_map or {}
        self.tradeoff_map = tradeoff_map or {}
        self.fallback_count = 0
        # Track unmapped raw values for inspection
        self._unmapped_actions: dict[str, int] = defaultdict(int)
        self._unmapped_tradeoffs: dict[str, int] = defaultdict(int)
        self._unmapped_criteria: dict[str, int] = defaultdict(int)
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _format_taxonomy(self) -> str:
        lines = []
        for cid, info in sorted(self.taxonomy.items()):
            if cid.startswith("_"):
                continue
            name = info.get("name", cid)
            category = info.get("category", "")
            lines.append(f"- {cid} ({category}): {name}")
        return "\n".join(lines)

    def _cache_path(self, review_hash: str) -> Path | None:
        if not self.cache_dir:
            return None
        return self.cache_dir / f"{review_hash}.json"

    def _load_cached(self, review_hash: str) -> dict | None:
        path = self._cache_path(review_hash)
        if path and path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return None

    def _save_cache(self, review_hash: str, result: dict) -> None:
        path = self._cache_path(review_hash)
        if path:
            path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")

    def extract(self, review_text: str) -> dict[str, Any]:
        review_hash = hashlib.sha256(review_text.encode("utf-8")).hexdigest()[:16]
        cached = self._load_cached(review_hash)
        if cached is not None:
            return cached

        if self.completion_fn is None:
            result = _keyword_fallback(review_text)
        else:
            taxonomy_formatted = self._format_taxonomy()
            prompt = self.prompt_template.replace("{taxonomy}", taxonomy_formatted).replace(
                "{review_text}", review_text[:4000]
            )
            try:
                response = self.completion_fn(prompt)
                result = _extract_json(response)
            except Exception as exc:
                result = _keyword_fallback(review_text)
                self.fallback_count += 1
                if self.fallback_count == 1:
                    print(f"[WARNING] LLM extraction failed: {exc}. "
                          "Falling back to keyword extraction. "
                          "Check your API endpoint and model output format. "
                          "Further fallback warnings suppressed.")

        self._save_cache(review_hash, result)
        return result

    def extract_episode(self, document: SourceDocument) -> ScientificJudgmentEpisode:
        review_text = document.review_text or document.discussion_text or document.abstract
        if len(review_text.strip()) < 50:
            raise ValueError("Review text too short for judgment extraction.")

        extracted = self.extract(review_text)

        episode_id = hashlib.sha256(
            f"{document.source}|{document.source_id}|{review_text[:200]}".encode("utf-8")
        ).hexdigest()[:16]

        concerns = extracted.get("concerns", [])
        if not isinstance(concerns, list):
            concerns = []

        evaluation_criteria = extracted.get("evaluation_criteria", [])
        if not isinstance(evaluation_criteria, list):
            evaluation_criteria = []
        evaluation_criteria = normalize_criteria(
            evaluation_criteria,
            self.taxonomy,
            self._unmapped_criteria,
        )

        decision_raw = extracted.get("decision", "").lower()
        decision = _normalize_decision(decision_raw, self.decision_map)

        action_raw = extracted.get("recommended_action", "")
        recommended_action = _normalize_action(action_raw, self.action_map, self._unmapped_actions)

        tradeoffs_raw = extracted.get("tradeoffs", [])
        if not isinstance(tradeoffs_raw, list):
            tradeoffs_raw = []
        tradeoffs = _normalize_tradeoffs(tradeoffs_raw, self.tradeoff_map, self._unmapped_tradeoffs)

        return ScientificJudgmentEpisode(
            episode_id=episode_id,
            source=document.source,
            domain=document.domain or document.domain_l1 or "unknown",
            research_object=document.title or document.source_id,
            claim=extracted.get("claim", ""),
            evidence=extracted.get("evidence", []) if isinstance(extracted.get("evidence"), list) else [],
            concerns=concerns,
            evaluation_criteria=evaluation_criteria,
            tradeoffs=tradeoffs,
            recommended_action=recommended_action,
            decision=decision,
            confidence=float(extracted.get("confidence", 0.5)),
        )

    def dump_unmapped(self) -> dict[str, list[tuple[str, int]]]:
        """Return unmapped action/tradeoff values for inspection."""
        return {
            "unmapped_actions": sorted(self._unmapped_actions.items(), key=lambda x: -x[1]),
            "unmapped_tradeoffs": sorted(self._unmapped_tradeoffs.items(), key=lambda x: -x[1]),
            "unmapped_criteria": sorted(self._unmapped_criteria.items(), key=lambda x: -x[1]),
        }


def _normalize_tradeoffs(
    raw_tradeoffs: list[str],
    tradeoff_map: dict[str, dict],
    unmapped_tracker: dict[str, int] | None = None,
) -> list[str]:
    """Map raw LLM tradeoff strings to canonical tradeoff IDs.

    Returns deduplicated list of canonical tradeoff IDs.
    Unmatched entries are mapped to "other_tradeoff" and logged.
    """
    if not tradeoff_map:
        return []

    canonical: list[str] = []
    for raw in raw_tradeoffs:
        if not isinstance(raw, str) or not raw.strip():
            continue
        lowered = raw.strip().lower()
        matched = False
        for tid, info in tradeoff_map.items():
            if tid.startswith("_"):
                continue
            triggers = info.get("triggers", [])
            for trigger in triggers:
                if _fuzzy_match(lowered, trigger.lower()):
                    if tid not in canonical:
                        canonical.append(tid)
                    matched = True
                    break
            if matched:
                break
        if not matched:
            if unmapped_tracker is not None:
                unmapped_tracker[lowered] += 1
            if "other_tradeoff" not in canonical:
                canonical.append("other_tradeoff")
    return canonical


def _normalize_action(
    action_text: str,
    action_map: dict[str, dict] | None = None,
    unmapped_tracker: dict[str, int] | None = None,
) -> str:
    """Map raw recommended_action to canonical action label.

    Returns the canonical action ID if matched, "other_action" otherwise.
    """
    if not action_text or not action_text.strip():
        return ""
    if not action_map:
        return ""
    lowered = action_text.strip().lower()
    for canonical_id, info in action_map.items():
        if canonical_id.startswith("_"):
            continue
        triggers = info.get("triggers", [])
        for trigger in triggers:
            if _fuzzy_match(lowered, trigger.lower()):
                return canonical_id
    # No match — log and return other_action
    if unmapped_tracker is not None:
        unmapped_tracker[lowered] += 1
    return "other_action"


def _fuzzy_match(text: str, pattern: str) -> bool:
    """Check if pattern appears as a substring or close variant in text."""
    if pattern in text:
        return True
    # Normalize whitespace for multi-word triggers
    if " " in pattern:
        words = pattern.split()
        if all(w in text for w in words):
            return True
    return False


def _normalize_decision(decision_text: str, decision_map: dict[str, str] | None = None) -> str:
    if decision_map:
        lowered = decision_text.lower()
        for normalized, tokens in decision_map.items():
            if normalized.startswith("_"):
                continue
            if any(t in lowered for t in tokens):
                return normalized
        return "uncertain"

    lowered = decision_text.lower()
    if any(t in lowered for t in ("accept", "accepted", "strong accept", "approved", "publish")):
        return "accept"
    if any(t in lowered for t in ("revision", "minor revision", "major revision", "borderline")):
        return "revision"
    if any(t in lowered for t in ("reject", "rejected", "weak reject", "strong reject")):
        return "reject"
    return "uncertain"


def _extract_json(response: str) -> dict[str, Any]:
    """Extract a JSON object from an LLM response that may contain reasoning text.

    Handles: markdown fences, `` prefixes, thinking/reasoning prefixes, and
    leading non-JSON text (e.g. "Thinking Process: ... {JSON}").
    """
    text = response.strip()

    # Strip markdown code fences
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:]).strip()

    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Extract from first "{" to last "}" — handles reasoning prefixes
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(text[start:end + 1])

    raise ValueError(f"No JSON object found in LLM response: {text[:200]}...")


def _keyword_fallback(review_text: str) -> dict[str, Any]:
    """Minimal fallback when no LLM is available."""
    lowered = review_text.lower()
    concern_keywords = {
        "evidence_insufficient_controls": ["ablation", "baseline", "control group", "control experiment"],
        "evidence_small_sample": ["small sample", "few samples", "limited data", "few datasets"],
        "evidence_no_error_bars": ["error bar", "standard deviation", "confidence interval"],
        "method_no_reproducibility": ["code", "reproduc", "not released", "not available"],
        "method_unclear_protocol": ["unclear", "not described", "not specified"],
        "novelty_incremental": ["incremental", "marginal", "not novel"],
        "clarity_poor_presentation": ["poorly written", "hard to follow", "confusing"],
    }
    concerns = [cid for cid, kws in concern_keywords.items() if any(kw in lowered for kw in kws)]

    return {
        "claim": "",
        "evidence": [],
        "concerns": concerns[:6],
        "evaluation_criteria": [],
        "tradeoffs": [],
        "recommended_action": "",
        "decision": "uncertain",
        "confidence": 0.3,
    }
