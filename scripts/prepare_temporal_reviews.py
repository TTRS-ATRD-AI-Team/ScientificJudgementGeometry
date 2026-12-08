"""Prepare normalized ICLR review corpus and fixed temporal samples."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from temporal_common import (
    decision_binary,
    english_word_count,
    get_paths,
    grouped,
    is_withdrawn_or_desk_rejected,
    load_config,
    read_jsonl,
    resolve_path,
    seeded_shuffle,
    stable_hash,
    stringify_value,
    strip_html,
    write_csv,
    write_json,
    write_jsonl,
)

PRIORITY_GROUPS = [
    ("Review summary", ["summary", "summary_of_the_paper", "summary_of_the_review", "paper_summary"]),
    ("Strengths", ["strengths"]),
    ("Weaknesses", ["weaknesses"]),
    ("Strengths and weaknesses", ["strengths_and_weaknesses", "strength_and_weaknesses"]),
    ("Questions and limitations", ["questions", "limitations"]),
    ("Soundness", ["soundness"]),
    ("Clarity", ["clarity"]),
    ("Novelty", ["novelty"]),
    ("Review", ["review", "review_text", "main_review", "comments"]),
    ("Final justification", ["final_justification"]),
    ("Claims and evidence", ["claims_and_evidence"]),
    ("Methods and evaluation criteria", ["methods_and_evaluation_criteria"]),
    ("Theoretical claims", ["theoretical_claims"]),
]

EXCLUDED_FIELD_FRAGMENTS = {
    "rating",
    "recommendation",
    "confidence",
    "decision",
    "accept",
    "reject",
    "reviewer",
    "identity",
    "ethics",
    "ethical",
    "code_of_conduct",
    "code of conduct",
    "format",
    "formatting",
    "summary_rating",
    "read_acknowledgement",
}


def normalize_key(key: str) -> str:
    """Normalize a review-form key."""
    return key.strip().lower().replace(" ", "_").replace("-", "_")


def is_excluded_field(key: str, value: Any) -> bool:
    """Return whether a field is metadata or non-review text."""
    lowered = normalize_key(key)
    if any(fragment in lowered for fragment in EXCLUDED_FIELD_FRAGMENTS):
        return True
    text = stringify_value(value).lower()
    if text in {"yes", "no", "n/a", "na", "none", "true", "false"}:
        return True
    if len(text) < 30:
        return True
    return False


def extract_text_field(content: dict[str, Any], keys: list[str]) -> tuple[str, list[str]]:
    """Extract and join a priority group of review text fields."""
    parts: list[str] = []
    used: list[str] = []
    normalized_map = {normalize_key(key): key for key in content}
    for key in keys:
        actual = normalized_map.get(normalize_key(key))
        if actual is None:
            continue
        value = strip_html(stringify_value(content.get(actual)))
        if value:
            parts.append(value)
            used.append(actual)
    return "\n\n".join(parts), used


def normalize_review_text(record: dict[str, Any]) -> dict[str, Any]:
    """Build normalized review text and form metadata."""
    content = record.get("review_content_raw") or {}
    if not isinstance(content, dict):
        content = {}
    sections: list[tuple[str, str]] = []
    used_fields: list[str] = []
    title = strip_html(str(record.get("paper_title") or ""))
    abstract = strip_html(str(record.get("paper_abstract") or ""))
    if title:
        sections.append(("Paper title", title))
    if abstract:
        sections.append(("Paper abstract", abstract))
    for section_title, keys in PRIORITY_GROUPS:
        text, used = extract_text_field(content, keys)
        if text:
            sections.append((section_title, text))
            used_fields.extend(used)
    used_normalized = {normalize_key(key) for key in used_fields}
    additional_fields: list[str] = []
    for key, value in content.items():
        if normalize_key(key) in used_normalized:
            continue
        if is_excluded_field(key, value):
            continue
        text = strip_html(stringify_value(value))
        if english_word_count(text) >= 20:
            sections.append((str(key).replace("_", " ").title(), text))
            additional_fields.append(key)
            used_fields.append(key)
    normalized = "\n\n".join(f"{heading}:\n{text}" for heading, text in sections if text.strip())
    signature = ";".join(sorted(normalize_key(key) for key in content.keys()))
    return {
        "normalized_review_text": normalized,
        "normalized_review_word_count": english_word_count(normalized),
        "number_of_text_fields": len(used_fields),
        "review_form_signature": signature,
        "normalized_text_hash": stable_hash(normalized, 24),
        "text_fields_used": ";".join(used_fields),
        "additional_text_fields_used": ";".join(additional_fields),
        "has_summary": any(normalize_key(key) in {"summary", "summary_of_the_paper", "paper_summary"} for key in used_fields),
        "has_strengths": any(normalize_key(key) == "strengths" for key in used_fields),
        "has_weaknesses": any(normalize_key(key) == "weaknesses" for key in used_fields),
    }


def read_raw_reviews(raw_dir: Path, years: list[int]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read raw yearly JSONL files and report missing files."""
    records: list[dict[str, Any]] = []
    missing: list[str] = []
    for year in years:
        path = raw_dir / f"iclr_{year}_reviews.jsonl"
        if not path.exists():
            missing.append(str(path))
            continue
        records.extend(read_jsonl(path))
    return records, {"missing_raw_files": missing, "raw_review_count": len(records)}


def build_valid_reviews(records: list[dict[str, Any]], min_words: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Normalize and filter raw reviews."""
    valid_candidates: list[dict[str, Any]] = []
    removal_counts: Counter[str] = Counter()
    seen_hashes: set[str] = set()
    for record in records:
        enriched = dict(record)
        enriched.update(normalize_review_text(record))
        if not enriched["normalized_review_text"].strip():
            removal_counts["empty_review"] += 1
            continue
        if enriched["normalized_review_word_count"] < min_words:
            removal_counts["short_review"] += 1
            continue
        if enriched["normalized_text_hash"] in seen_hashes:
            removal_counts["duplicate_text"] += 1
            continue
        if is_withdrawn_or_desk_rejected(enriched):
            removal_counts["withdrawn_or_desk_rejected"] += 1
            continue
        seen_hashes.add(enriched["normalized_text_hash"])
        enriched["decision_binary"] = decision_binary(str(enriched.get("decision_raw") or enriched.get("decision_binary") or ""))
        valid_candidates.append(enriched)
    papers = grouped(valid_candidates, "paper_id")
    valid_paper_ids = {paper_id for paper_id, rows in papers.items() if len(rows) >= 3}
    valid_reviews = [row for row in valid_candidates if row.get("paper_id") in valid_paper_ids]
    removal_counts["papers_with_fewer_than_3_valid_reviews"] = len(valid_candidates) - len(valid_reviews)
    return valid_reviews, {"removal_counts": dict(removal_counts), "valid_review_count": len(valid_reviews), "valid_paper_count": len(valid_paper_ids)}


def paper_inventory_rows(valid_reviews: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build one inventory row per paper."""
    rows = []
    for paper_id, reviews in sorted(grouped(valid_reviews, "paper_id").items()):
        first = reviews[0]
        lengths = [int(review.get("normalized_review_word_count", 0)) for review in reviews]
        rows.append(
            {
                "year": first.get("year"),
                "paper_id": paper_id,
                "forum_id": first.get("forum_id"),
                "paper_number": first.get("paper_number"),
                "paper_title": first.get("paper_title"),
                "decision_binary": first.get("decision_binary"),
                "decision_raw": first.get("decision_raw"),
                "valid_review_count": len(reviews),
                "mean_review_word_count": sum(lengths) / max(len(lengths), 1),
            }
        )
    return rows


def review_form_audit(valid_reviews: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarize review form signatures and missing sections by year."""
    rows: list[dict[str, Any]] = []
    for year, reviews in sorted(grouped(valid_reviews, "year").items()):
        signatures = Counter(str(review.get("review_form_signature") or "") for review in reviews)
        lengths = [int(review.get("normalized_review_word_count", 0)) for review in reviews]
        fields = [int(review.get("number_of_text_fields", 0)) for review in reviews]
        sorted_lengths = sorted(lengths)
        median = sorted_lengths[len(sorted_lengths) // 2] if sorted_lengths else 0
        for signature, count in signatures.most_common(10):
            rows.append(
                {
                    "year": year,
                    "review_form_signature": signature,
                    "signature_count": count,
                    "signature_fraction": count / max(len(reviews), 1),
                    "mean_text_field_count": sum(fields) / max(len(fields), 1),
                    "mean_review_word_count": sum(lengths) / max(len(lengths), 1),
                    "median_review_word_count": median,
                    "missing_summary_fraction": sum(1 for review in reviews if not review.get("has_summary")) / max(len(reviews), 1),
                    "missing_strengths_fraction": sum(1 for review in reviews if not review.get("has_strengths")) / max(len(reviews), 1),
                    "missing_weaknesses_fraction": sum(1 for review in reviews if not review.get("has_weaknesses")) / max(len(reviews), 1),
                }
            )
    return rows


def sample_reviews_for_mode(
    valid_reviews: list[dict[str, Any]],
    config: dict[str, Any],
    mode: str,
    output_path: Path,
    resume: bool,
) -> dict[str, Any]:
    """Create or reuse a fixed pilot/full sample."""
    if resume and output_path.exists():
        with output_path.open(encoding="utf-8", newline="") as handle:
            existing_count = sum(1 for _ in csv.DictReader(handle))
        if existing_count > 0:
            return {"sample": mode, "status": "reused", "rows": existing_count}
    sampling = config.get("sampling", {})
    seed = int(config.get("seed", 42))
    if mode == "pilot":
        papers_per_year = int(sampling.get("pilot_papers_per_year", 20))
        accept_target = int(sampling.get("pilot_accept_target", papers_per_year // 2))
        reject_target = int(sampling.get("pilot_reject_target", papers_per_year // 2))
    else:
        papers_per_year = int(sampling.get("full_papers_per_year", 200))
        accept_target = int(sampling.get("full_accept_target", papers_per_year // 2))
        reject_target = int(sampling.get("full_reject_target", papers_per_year // 2))
    reviews_per_paper = int(sampling.get("reviews_per_paper", 3))
    accept_only = bool(sampling.get("accept_only", False))
    sample_rows: list[dict[str, Any]] = []
    shortages: list[dict[str, Any]] = []
    paper_groups = grouped(valid_reviews, "paper_id")
    paper_rows = paper_inventory_rows(valid_reviews)
    papers_by_year = grouped(paper_rows, "year")
    for year, papers in sorted(papers_by_year.items()):
        accepts = [paper for paper in papers if paper.get("decision_binary") == "accept"]
        rejects = [paper for paper in papers if paper.get("decision_binary") == "reject"]
        unknowns = [paper for paper in papers if paper.get("decision_binary") not in {"accept", "reject"}]
        accepts = seeded_shuffle(accepts, seed + int(year) * 10 + 1)
        rejects = seeded_shuffle(rejects, seed + int(year) * 10 + 2)
        unknowns = seeded_shuffle(unknowns, seed + int(year) * 10 + 3)
        chosen = (
            accepts[:papers_per_year]
            if accept_only
            else accepts[:accept_target] + rejects[:reject_target]
        )
        shortages.append(
            {
                "year": year,
                "accept_available": len(accepts),
                "reject_available": len(rejects),
                "unknown_available": len(unknowns),
                "accept_selected": min(len(accepts), accept_target),
                "reject_selected": min(len(rejects), reject_target),
            }
        )
        if not accept_only and len(chosen) < papers_per_year:
            chosen_ids = {paper["paper_id"] for paper in chosen}
            extras = [paper for paper in accepts + rejects + unknowns if paper["paper_id"] not in chosen_ids]
            chosen.extend(extras[: papers_per_year - len(chosen)])
        chosen = chosen[:papers_per_year]
        for paper in chosen:
            reviews = seeded_shuffle(paper_groups[paper["paper_id"]], seed + int(year) * 1000 + len(sample_rows))
            for review in reviews[:reviews_per_paper]:
                sample_rows.append(
                    {
                        "sample": mode,
                        "year": review.get("year"),
                        "paper_id": review.get("paper_id"),
                        "forum_id": review.get("forum_id"),
                        "review_id": review.get("review_id"),
                        "decision_binary": review.get("decision_binary"),
                        "decision_raw": review.get("decision_raw"),
                        "rating_raw": review.get("rating_raw"),
                        "confidence_raw": review.get("confidence_raw"),
                        "normalized_review_word_count": review.get("normalized_review_word_count"),
                        "normalized_text_hash": review.get("normalized_text_hash"),
                    }
                )
    write_csv(output_path, sample_rows)
    return {"sample": mode, "status": "created", "rows": len(sample_rows), "shortages": shortages}


def main() -> None:
    """Prepare the temporal review corpus and samples."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/temporal_review_convergence.yaml")
    parser.add_argument("--raw-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config = load_config(resolve_path(args.config))
    paths = get_paths(config)
    raw_dir = resolve_path(args.raw_dir) if args.raw_dir else paths.raw_dir
    output_dir = resolve_path(args.output_dir) if args.output_dir else paths.prepared_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    years = [int(year) for year in config.get("years", [])]
    records, raw_report = read_raw_reviews(raw_dir, years)
    min_words = int(config.get("sampling", {}).get("min_review_words", 80))
    valid_reviews, filter_report = build_valid_reviews(records, min_words)
    write_jsonl(output_dir / "all_valid_reviews.jsonl", valid_reviews)
    inventory = paper_inventory_rows(valid_reviews)
    write_csv(output_dir / "paper_inventory.csv", inventory)
    form_rows = review_form_audit(valid_reviews)
    write_csv(output_dir / "review_form_by_year.csv", form_rows)
    pilot_summary = sample_reviews_for_mode(valid_reviews, config, "pilot", output_dir / "pilot_sample.csv", args.resume)
    full_summary = sample_reviews_for_mode(valid_reviews, config, "full", output_dir / "full_sample.csv", args.resume)
    report = {
        **raw_report,
        **filter_report,
        "years": years,
        "min_review_words": min_words,
        "paper_inventory_count": len(inventory),
        "review_form_rows": len(form_rows),
        "pilot_sample": pilot_summary,
        "full_sample": full_summary,
    }
    write_json(output_dir / "preparation_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
