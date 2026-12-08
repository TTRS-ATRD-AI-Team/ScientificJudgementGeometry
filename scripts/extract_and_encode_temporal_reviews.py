"""Extract judgment episodes and encode frozen review embeddings."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from temporal_common import (
    get_paths,
    l2_normalize,
    load_config,
    normalize_vector,
    read_csv,
    read_jsonl,
    resolve_path,
    stable_hash,
    write_csv,
    write_json,
    write_jsonl,
)

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


def import_extraction_modules() -> tuple[Any, Any, Any]:
    """Import project extraction modules lazily."""
    from scientific_judgment_geometry.data.processors.judgment_extractor import JudgmentExtractor
    from scientific_judgment_geometry.data.processors.llm_completion import create_completion_fn
    from scientific_judgment_geometry.data.schema import SourceDocument

    return JudgmentExtractor, create_completion_fn, SourceDocument


def import_encoding_modules() -> tuple[Any, Any, Any, Any, Any]:
    """Import project encoding modules lazily."""
    from scientific_judgment_geometry.data.datasets import MultiLabelVocabulary, ScientificJudgmentDataset
    from scientific_judgment_geometry.data.schema import ScientificJudgmentEpisode
    from scientific_judgment_geometry.models.encoder import EncoderConfig, ScientificJudgmentEncoder

    return MultiLabelVocabulary, ScientificJudgmentDataset, ScientificJudgmentEpisode, EncoderConfig, ScientificJudgmentEncoder


def encoder_config_kwargs(raw_config: dict[str, Any]) -> dict[str, Any]:
    """Filter checkpoint config to EncoderConfig fields."""
    _, _, _, EncoderConfig, _ = import_encoding_modules()
    allowed = set(EncoderConfig.__dataclass_fields__)
    return {key: value for key, value in raw_config.items() if key in allowed}


def load_taxonomy_bundle(config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Load concern taxonomy, action map, and tradeoff map."""
    extraction = config.get("extraction", {})
    taxonomy = json.loads(resolve_path(extraction.get("taxonomy", "configs/concern_taxonomy.json")).read_text(encoding="utf-8"))
    action_map = json.loads(resolve_path(extraction.get("action_map", "configs/action_normalization.json")).read_text(encoding="utf-8"))
    tradeoff_map = json.loads(resolve_path(extraction.get("tradeoff_map", "configs/tradeoff_taxonomy.json")).read_text(encoding="utf-8"))
    return taxonomy, action_map, tradeoff_map


def load_sample_records(config: dict[str, Any], sample: str) -> list[dict[str, Any]]:
    """Load sampled review rows and join normalized text from all_valid_reviews."""
    paths = get_paths(config)
    sample_path = paths.prepared_dir / f"{sample}_sample.csv"
    valid_path = paths.prepared_dir / "all_valid_reviews.jsonl"
    if not sample_path.exists():
        raise FileNotFoundError(f"Missing sample file: {sample_path}")
    if not valid_path.exists():
        raise FileNotFoundError(f"Missing valid review corpus: {valid_path}")
    valid_reviews = read_jsonl(valid_path)
    by_key = {(str(row.get("paper_id")), str(row.get("review_id"))): row for row in valid_reviews}
    records: list[dict[str, Any]] = []
    for sample_row in read_csv(sample_path):
        key = (str(sample_row.get("paper_id")), str(sample_row.get("review_id")))
        review = by_key.get(key)
        if review is None:
            continue
        merged = dict(review)
        merged.update(sample_row)
        records.append(merged)
    return records


def make_source_document(record: dict[str, Any], domain_label: str) -> Any:
    """Convert one prepared review into a SourceDocument."""
    _, _, SourceDocument = import_extraction_modules()
    scores: dict[str, float] = {}
    for key, target in (("rating_raw", "rating"), ("confidence_raw", "confidence")):
        raw = str(record.get(key) or "")
        for token in raw.replace(":", " ").split():
            try:
                scores[target] = float(token)
                break
            except ValueError:
                continue
    return SourceDocument(
        source="openreview_iclr_temporal",
        source_url=f"https://openreview.net/forum?id={record.get('forum_id', '')}",
        source_id=f"{record.get('paper_id', '')}#review{record.get('review_id', '')}",
        title=str(record.get("paper_title") or ""),
        abstract=str(record.get("paper_abstract") or ""),
        domain=domain_label,
        decision=str(record.get("decision_raw") or ""),
        review_text=str(record.get("normalized_review_text") or ""),
        review_id=str(record.get("review_id") or ""),
        scores=scores,
        metadata={
            "year": int(record.get("year")),
            "paper_id": record.get("paper_id"),
            "forum_id": record.get("forum_id"),
            "decision_binary": record.get("decision_binary"),
            "rating_raw": record.get("rating_raw"),
            "confidence_raw": record.get("confidence_raw"),
            "normalized_review_word_count": record.get("normalized_review_word_count"),
        },
    )


def is_placeholder_episode(episode: Any) -> bool:
    """Return whether an episode has no usable judgment content."""
    return not any(
        [
            episode.claim.strip(),
            episode.evidence,
            episode.concerns,
            episode.evaluation_criteria,
            episode.tradeoffs,
            episode.recommended_action.strip(),
        ]
    )


def extract_episodes(config: dict[str, Any], sample: str, resume: bool) -> dict[str, Any]:
    """Extract structured episodes for one fixed sample."""
    paths = get_paths(config)
    output_path = paths.extracted_dir / f"{sample}_episodes.jsonl"
    failure_path = paths.extracted_dir / f"{sample}_failures.jsonl"
    report_path = paths.extracted_dir / f"{sample}_extraction_report.json"
    if resume and output_path.exists() and report_path.exists():
        return json.loads(report_path.read_text(encoding="utf-8"))
    sample_records = load_sample_records(config, sample)
    if not sample_records:
        write_jsonl(output_path, [])
        write_jsonl(failure_path, [])
        report = {
            "sample": sample,
            "sample_reviews": 0,
            "episodes": 0,
            "reviews_with_episode": 0,
            "review_success_rate": 0.0,
            "failures": 0,
            "fallback_count": 0,
            "empty_counts": {"empty_claim": 0, "empty_evidence": 0, "empty_action": 0},
            "decision_action_leakage_hits": 0,
            "unmapped": {},
        }
        write_json(report_path, report)
        return report
    JudgmentExtractor, create_completion_fn, _ = import_extraction_modules()
    taxonomy, action_map, tradeoff_map = load_taxonomy_bundle(config)
    extraction_cfg = config.get("extraction", {})
    completion_fn = create_completion_fn(
        timeout=int(extraction_cfg.get("llm_timeout", 30)),
        max_retries=int(extraction_cfg.get("llm_max_retries", 3)),
    )
    extractor = JudgmentExtractor(
        completion_fn=completion_fn,
        taxonomy=taxonomy,
        cache_dir=resolve_path(extraction_cfg.get("cache_dir", "data/openreview_temporal/extracted/cache")),
        action_map=action_map,
        tradeoff_map=tradeoff_map,
    )
    domain_label = str(extraction_cfg.get("machine_learning_domain_label", "Machine Learning"))
    episodes: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    review_success: set[str] = set()
    for index, record in enumerate(sample_records, start=1):
        review_key = f"{record.get('paper_id')}#{record.get('review_id')}"
        try:
            document = make_source_document(record, domain_label)
            episode = extractor.extract_episode(document)
            if is_placeholder_episode(episode):
                raise ValueError("placeholder episode")
            episode_dict = episode.to_dict()
            episode_dict["source_group_id"] = review_key
            episode_dict["episode_id"] = stable_hash(f"{review_key}|{episode.episode_id}", 16)
            episode_dict["metadata"] = {
                "year": int(record.get("year")),
                "paper_id": record.get("paper_id"),
                "forum_id": record.get("forum_id"),
                "review_id": record.get("review_id"),
                "decision_binary": record.get("decision_binary"),
                "decision_raw": record.get("decision_raw"),
                "rating_raw": record.get("rating_raw"),
                "confidence_raw": record.get("confidence_raw"),
                "normalized_review_word_count": int(float(record.get("normalized_review_word_count") or 0)),
                "normalized_text_hash": record.get("normalized_text_hash"),
            }
            episodes.append(episode_dict)
            review_success.add(review_key)
        except Exception as exc:
            failures.append(
                {
                    "sample": sample,
                    "year": record.get("year"),
                    "paper_id": record.get("paper_id"),
                    "review_id": record.get("review_id"),
                    "reason": str(exc),
                }
            )
        if index % 50 == 0:
            print(f"extracted {index}/{len(sample_records)} reviews", flush=True)
    write_jsonl(output_path, episodes)
    write_jsonl(failure_path, failures)
    empty_counts = {
        "empty_claim": sum(1 for ep in episodes if not str(ep.get("claim", "")).strip()),
        "empty_evidence": sum(1 for ep in episodes if not ep.get("evidence")),
        "empty_action": sum(1 for ep in episodes if not str(ep.get("recommended_action", "")).strip()),
    }
    leakage_hits = 0
    for ep in episodes:
        action = str(ep.get("recommended_action") or "").lower()
        decision = str(ep.get("metadata", {}).get("decision_binary") or "").lower()
        if decision in {"accept", "reject"} and decision and decision in action:
            leakage_hits += 1
    report = {
        "sample": sample,
        "sample_reviews": len(sample_records),
        "episodes": len(episodes),
        "reviews_with_episode": len(review_success),
        "review_success_rate": len(review_success) / max(len(sample_records), 1),
        "failures": len(failures),
        "fallback_count": extractor.fallback_count,
        "empty_counts": empty_counts,
        "decision_action_leakage_hits": leakage_hits,
        "unmapped": extractor.dump_unmapped(),
    }
    write_json(report_path, report)
    return report


def episode_from_record(record: dict[str, Any]) -> Any:
    """Convert enriched episode JSONL record to schema object."""
    _, _, ScientificJudgmentEpisode, _, _ = import_encoding_modules()
    payload = {key: record.get(key) for key in ScientificJudgmentEpisode.__dataclass_fields__}
    return ScientificJudgmentEpisode.from_dict(payload)


def load_encoder_model(checkpoint_path: Path, device: Any) -> tuple[Any, dict[str, Any]]:
    """Load the frozen Scientific Judgment Encoder checkpoint."""
    if torch is None:
        raise ImportError("torch is required for frozen encoder inference")
    _, _, _, EncoderConfig, ScientificJudgmentEncoder = import_encoding_modules()
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = EncoderConfig(**encoder_config_kwargs(checkpoint.get("config", {})))
    model = ScientificJudgmentEncoder(
        config,
        num_concern_types=int(checkpoint.get("num_concern_types", 1)),
        num_criterion_types=int(checkpoint.get("num_criterion_types", 1)),
        num_domain_labels=int(checkpoint.get("num_domain_labels", 1)),
        num_action_labels=int(checkpoint.get("num_action_labels", 1)),
        num_tradeoff_types=int(checkpoint.get("num_tradeoff_types", 1)),
    )
    result = model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    model.to(device)
    model.eval()
    return model, {"missing_keys": list(result.missing_keys), "unexpected_keys": list(result.unexpected_keys), "config": asdict(config)}


def load_residualizer(path: Path) -> dict[str, Any]:
    """Load the fitted domain residualizer NPZ artifact."""
    bundle = np.load(path, allow_pickle=True)
    domain_ids = [str(value) for value in bundle["domain_ids"].tolist()]
    return {
        "coef": np.asarray(bundle["coef"], dtype=float),
        "intercept": np.asarray(bundle["intercept"], dtype=float),
        "domain_ids": domain_ids,
        "domain_to_index": {domain: index for index, domain in enumerate(domain_ids)},
        "n_features": int(np.asarray(bundle["n_features"]).ravel()[0]) if "n_features" in bundle else int(np.asarray(bundle["coef"]).shape[1]),
    }


def resolve_ml_domain(domain_ids: list[str], configured: str) -> tuple[str, bool]:
    """Find the exact ML domain label in a saved residualizer."""
    if configured in domain_ids:
        return configured, True
    lowered = {domain.lower(): domain for domain in domain_ids}
    for candidate in ("machine learning", "ml", "artificial intelligence"):
        if candidate in lowered:
            return lowered[candidate], True
    for domain in domain_ids:
        if "machine" in domain.lower() and "learning" in domain.lower():
            return domain, True
    return configured, False


def apply_residualizer(z_j: np.ndarray, domains: list[str], residualizer: dict[str, Any]) -> tuple[np.ndarray, int]:
    """Apply fitted residualizer without refitting and return unknown-domain count."""
    domain_to_index = residualizer["domain_to_index"]
    y = np.zeros((len(domains), len(domain_to_index)), dtype=float)
    unknown = 0
    for row_index, domain in enumerate(domains):
        if domain in domain_to_index:
            y[row_index, domain_to_index[domain]] = 1.0
        else:
            unknown += 1
    predicted = y @ residualizer["coef"] + residualizer["intercept"]
    return l2_normalize(z_j - predicted), unknown


def encode_episodes(config: dict[str, Any], sample: str, resume: bool) -> dict[str, Any]:
    """Encode extracted episodes and aggregate review embeddings."""
    paths = get_paths(config)
    episode_path = paths.extracted_dir / f"{sample}_episodes.jsonl"
    episode_npz = paths.embeddings_dir / f"{sample}_episode_embeddings.npz"
    review_npz = paths.embeddings_dir / f"{sample}_review_embeddings.npz"
    review_meta_path = paths.embeddings_dir / f"{sample}_review_metadata.csv"
    report_path = paths.embeddings_dir / f"{sample}_embedding_report.json"
    if resume and episode_npz.exists() and review_npz.exists() and report_path.exists():
        return json.loads(report_path.read_text(encoding="utf-8"))
    records = read_jsonl(episode_path)
    if not records:
        np.savez(
            episode_npz,
            episode_ids=np.asarray([], dtype=str),
            review_keys=np.asarray([], dtype=str),
            zJ_raw=np.empty((0, 0)),
            zD=np.empty((0, 0)),
            zJ_residualized=np.empty((0, 0)),
            scibert=np.empty((0, 0)),
        )
        np.savez(
            review_npz,
            review_keys=np.asarray([], dtype=str),
            review_zJ_raw=np.empty((0, 0)),
            review_zJ_residualized=np.empty((0, 0)),
            review_scibert=np.empty((0, 0)),
        )
        write_csv(
            review_meta_path,
            [],
            fieldnames=[
                "review_key",
                "year",
                "paper_id",
                "forum_id",
                "review_id",
                "decision_binary",
                "decision_raw",
                "rating_raw",
                "confidence_raw",
                "normalized_review_word_count",
                "episode_count",
                "concerns",
                "criteria",
                "tradeoffs",
            ],
        )
        report = {"sample": sample, "episodes": 0, "reviews": 0, "papers": 0, "checkpoint_loading_error": "no episodes"}
        write_json(report_path, report)
        return report
    MultiLabelVocabulary, ScientificJudgmentDataset, _, _, _ = import_encoding_modules()
    taxonomy, _, _ = load_taxonomy_bundle(config)
    episodes = [episode_from_record(record) for record in records]
    dataset = ScientificJudgmentDataset(
        episodes,
        concern_vocab=MultiLabelVocabulary.from_taxonomy(resolve_path(config["extraction"]["taxonomy"])),
        criterion_vocab=MultiLabelVocabulary.from_taxonomy_categories(resolve_path(config["extraction"]["taxonomy"])),
        taxonomy=taxonomy,
    )
    if torch is None:
        report = {"sample": sample, "episodes": len(records), "reviews": 0, "papers": 0, "checkpoint_loading_error": "torch is required for frozen encoder inference"}
        write_json(report_path, report)
        return report
    device_cfg = str(config.get("encoding", {}).get("device", "auto"))
    device = torch.device("cuda" if device_cfg == "auto" and torch.cuda.is_available() else ("cpu" if device_cfg == "auto" else device_cfg))
    checkpoint_path = resolve_path(config.get("encoding", {}).get("checkpoint"))
    residualizer_path = resolve_path(config.get("encoding", {}).get("residualizer"))
    try:
        model, load_report = load_encoder_model(checkpoint_path, device)
    except Exception as exc:
        report = {"sample": sample, "episodes": len(records), "reviews": 0, "papers": 0, "checkpoint_loading_error": str(exc)}
        write_json(report_path, report)
        return report
    batch_size = int(config.get("encoding", {}).get("batch_size", 32))
    z_j_chunks: list[np.ndarray] = []
    z_d_chunks: list[np.ndarray] = []
    hidden_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            batch = [dataset[index] for index in range(start, min(start + batch_size, len(dataset)))]
            tokens = model.tokenize([item["input_text"] for item in batch], device=device)
            outputs = model(**tokens)
            z_j_chunks.append(outputs["z_j"].detach().cpu().numpy())
            z_d_chunks.append(outputs["z_d"].detach().cpu().numpy())
            hidden_chunks.append(outputs["hidden"].detach().cpu().numpy())
    z_j_unnormalized = np.concatenate(z_j_chunks, axis=0)
    z_j_raw = l2_normalize(z_j_unnormalized)
    z_d = l2_normalize(np.concatenate(z_d_chunks, axis=0))
    scibert = l2_normalize(np.concatenate(hidden_chunks, axis=0))
    residualizer = load_residualizer(residualizer_path)
    configured_domain = str(config.get("extraction", {}).get("machine_learning_domain_label", "Machine Learning"))
    ml_domain, exact_domain_found = resolve_ml_domain(residualizer["domain_ids"], configured_domain)
    domains = [ml_domain for _ in records]
    z_j_residualized, unknown_domains = apply_residualizer(
        z_j_unnormalized,
        domains,
        residualizer,
    )
    episode_ids = np.asarray([record["episode_id"] for record in records], dtype=str)
    review_keys = np.asarray([record["source_group_id"] for record in records], dtype=str)
    np.savez(
        episode_npz,
        episode_ids=episode_ids,
        review_keys=review_keys,
        zJ_raw=z_j_raw,
        zD=z_d,
        zJ_residualized=z_j_residualized,
        scibert=scibert,
    )
    by_review: dict[str, list[int]] = defaultdict(list)
    for index, key in enumerate(review_keys):
        by_review[str(key)].append(index)
    review_rows: list[dict[str, Any]] = []
    review_zj_raw: list[np.ndarray] = []
    review_zj_resid: list[np.ndarray] = []
    review_scibert: list[np.ndarray] = []
    first_by_review: dict[str, dict[str, Any]] = {}
    for record in records:
        first_by_review.setdefault(record["source_group_id"], record)
    for review_key, indices in sorted(by_review.items()):
        first = first_by_review[review_key]
        meta = first.get("metadata", {})
        review_zj_raw.append(normalize_vector(z_j_raw[indices].mean(axis=0)))
        review_zj_resid.append(normalize_vector(z_j_residualized[indices].mean(axis=0)))
        review_scibert.append(normalize_vector(scibert[indices].mean(axis=0)))
        review_rows.append(
            {
                "review_key": review_key,
                "year": meta.get("year"),
                "paper_id": meta.get("paper_id"),
                "forum_id": meta.get("forum_id"),
                "review_id": meta.get("review_id"),
                "decision_binary": meta.get("decision_binary"),
                "decision_raw": meta.get("decision_raw"),
                "rating_raw": meta.get("rating_raw"),
                "confidence_raw": meta.get("confidence_raw"),
                "normalized_review_word_count": meta.get("normalized_review_word_count"),
                "episode_count": len(indices),
                "concerns": ";".join(sorted({label for idx in indices for label in records[idx].get("concerns", [])})),
                "criteria": ";".join(sorted({label for idx in indices for label in records[idx].get("evaluation_criteria", [])})),
                "tradeoffs": ";".join(sorted({label for idx in indices for label in records[idx].get("tradeoffs", [])})),
            }
        )
    paper_counts = Counter(row["paper_id"] for row in review_rows)
    keep_review_indices = [index for index, row in enumerate(review_rows) if paper_counts[row["paper_id"]] >= 3]
    review_rows = [review_rows[index] for index in keep_review_indices]
    review_zj_raw_arr = np.vstack([review_zj_raw[index] for index in keep_review_indices]) if keep_review_indices else np.empty((0, z_j_raw.shape[1]))
    review_zj_resid_arr = np.vstack([review_zj_resid[index] for index in keep_review_indices]) if keep_review_indices else np.empty((0, z_j_raw.shape[1]))
    review_scibert_arr = np.vstack([review_scibert[index] for index in keep_review_indices]) if keep_review_indices else np.empty((0, scibert.shape[1]))
    np.savez(
        review_npz,
        review_keys=np.asarray([row["review_key"] for row in review_rows], dtype=str),
        review_zJ_raw=review_zj_raw_arr,
        review_zJ_residualized=review_zj_resid_arr,
        review_scibert=review_scibert_arr,
    )
    write_csv(review_meta_path, review_rows)
    report = {
        "sample": sample,
        "episodes": len(records),
        "reviews_before_paper_filter": len(by_review),
        "reviews": len(review_rows),
        "papers": len(set(row["paper_id"] for row in review_rows)),
        "removed_reviews_from_papers_with_lt3_reviews": len(by_review) - len(review_rows),
        "checkpoint": str(checkpoint_path),
        "residualizer": str(residualizer_path),
        "checkpoint_load": load_report,
        "ml_domain_used": ml_domain,
        "exact_ml_domain_found": exact_domain_found,
        "unknown_domain_rows": unknown_domains,
    }
    write_json(report_path, report)
    return report


def build_pilot_gate(config: dict[str, Any], extraction_report: dict[str, Any], embedding_report: dict[str, Any]) -> dict[str, Any]:
    """Build and persist pilot gate status."""
    paths = get_paths(config)
    empty_counts = extraction_report.get("empty_counts", {})
    episodes = max(int(extraction_report.get("episodes", 0)), 1)
    checks = {
        "review_success_rate_at_least_90pct": float(extraction_report.get("review_success_rate", 0.0)) >= 0.9,
        "no_checkpoint_loading_error": not embedding_report.get("checkpoint_loading_error"),
        "no_obvious_action_decision_leakage": int(extraction_report.get("decision_action_leakage_hits", 0)) / episodes < 0.25,
        "no_placeholder_episode": sum(int(value) for value in empty_counts.values()) < episodes * 3,
        "paper_review_mapping_valid": int(embedding_report.get("reviews", 0)) >= int(embedding_report.get("papers", 0)) * 3 if embedding_report.get("papers") else False,
    }
    gate = {"sample": "pilot", "pass": all(checks.values()), "checks": checks, "extraction_report": extraction_report, "embedding_report": embedding_report}
    output_path = paths.output_dir / "pilot" / "pilot_gate.json"
    write_json(output_path, gate)
    return gate


def require_pilot_gate(config: dict[str, Any]) -> None:
    """Refuse full extraction unless pilot gate passed."""
    path = get_paths(config).output_dir / "pilot" / "pilot_gate.json"
    if not path.exists():
        raise SystemExit(f"Full extraction blocked: missing pilot gate {path}")
    gate = json.loads(path.read_text(encoding="utf-8"))
    if not gate.get("pass"):
        raise SystemExit(f"Full extraction blocked: pilot gate did not pass. See {path}")


def main() -> None:
    """Run extraction and frozen encoding for a temporal sample."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/temporal_review_convergence.yaml")
    parser.add_argument("--sample", choices=["pilot", "full"], required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-workers", type=int, default=1, help="Reserved for API-compatible CLI; extraction is sequential for cache safety.")
    args = parser.parse_args()

    config = load_config(resolve_path(args.config))
    if args.sample == "full":
        require_pilot_gate(config)
    extraction_report = extract_episodes(config, args.sample, args.resume)
    embedding_report = encode_episodes(config, args.sample, args.resume)
    if args.sample == "pilot":
        gate = build_pilot_gate(config, extraction_report, embedding_report)
        print(json.dumps(gate, ensure_ascii=False, indent=2, sort_keys=True), flush=True)
    else:
        print(json.dumps({"extraction": extraction_report, "embedding": embedding_report}, ensure_ascii=False, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
