"""Shared utilities for the temporal review convergence case study."""

from __future__ import annotations

import csv
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@dataclass(frozen=True)
class Paths:
    """Resolved project paths for temporal review convergence artifacts."""

    raw_dir: Path
    prepared_dir: Path
    extracted_dir: Path
    embeddings_dir: Path
    output_dir: Path


def now_iso() -> str:
    """Return an ISO timestamp in UTC."""
    return datetime.now(timezone.utc).isoformat()


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a UTF-8 YAML config file."""
    with Path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def resolve_path(path: str | Path) -> Path:
    """Resolve a project-relative or absolute path."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def get_paths(config: dict[str, Any]) -> Paths:
    """Return resolved temporal artifact paths from config."""
    paths = config.get("paths", {})
    return Paths(
        raw_dir=resolve_path(paths.get("raw_dir", "data/openreview_temporal/raw")),
        prepared_dir=resolve_path(paths.get("prepared_dir", "data/openreview_temporal/prepared")),
        extracted_dir=resolve_path(paths.get("extracted_dir", "data/openreview_temporal/extracted")),
        embeddings_dir=resolve_path(paths.get("embeddings_dir", "data/openreview_temporal/embeddings")),
        output_dir=resolve_path(paths.get("output_dir", "outputs/temporal_review_convergence")),
    )


def ensure_parent(path: Path) -> None:
    """Create a file parent directory if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)


def ensure_dirs(*paths: Path) -> None:
    """Create directories if needed."""
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL file with UTF-8 encoding."""
    records: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def append_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> int:
    """Append records to a JSONL file and return the number written."""
    path = Path(path)
    ensure_parent(path)
    count = 0
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> int:
    """Write records to a JSONL file and return the number written."""
    path = Path(path)
    ensure_parent(path)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    """Write a JSON object with UTF-8 encoding."""
    path = Path(path)
    ensure_parent(path)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: str | Path, rows: Iterable[dict[str, Any]], fieldnames: list[str] | None = None) -> int:
    """Write dictionaries to CSV and return row count."""
    rows = list(rows)
    if fieldnames is None:
        keys: list[str] = []
        seen: set[str] = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    keys.append(key)
        fieldnames = keys
    path = Path(path)
    ensure_parent(path)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return len(rows)


def read_csv(path: str | Path) -> list[dict[str, str]]:
    """Read a CSV file as dictionaries."""
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_years(value: str | None, default_years: list[int]) -> list[int]:
    """Parse a year list, single year, or inclusive range."""
    if not value:
        return list(default_years)
    years: list[int] = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            start, end = [int(piece) for piece in part.split(":", 1)]
            years.extend(range(start, end + 1))
        else:
            years.append(int(part))
    return sorted(dict.fromkeys(years))


def field_value(content: dict[str, Any], key: str) -> Any:
    """Return an OpenReview content field value across v1 and v2 shapes."""
    value = content.get(key)
    if isinstance(value, dict) and "value" in value:
        value = value.get("value")
    return value


def stringify_value(value: Any) -> str:
    """Convert a scalar or list OpenReview field to text."""
    if value is None:
        return ""
    if isinstance(value, dict) and "value" in value:
        return stringify_value(value.get("value"))
    if isinstance(value, list):
        return "\n".join(str(item).strip() for item in value if str(item).strip())
    return str(value).strip()


def strip_html(text: str) -> str:
    """Remove simple HTML markup without changing review semantics."""
    text = re.sub(r"<\s*br\s*/?\s*>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"</\s*p\s*>", "\n\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("&nbsp;", " ").replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    return re.sub(r"[ \t]+", " ", text).strip()


def english_word_count(text: str) -> int:
    """Count English-looking words in text."""
    return len(re.findall(r"[A-Za-z]+(?:[-'][A-Za-z]+)?", text))


def stable_hash(text: str, length: int = 16) -> str:
    """Return a stable SHA-256 prefix."""
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


def decision_binary(raw: str) -> str:
    """Map a raw decision string to accept, reject, or unknown."""
    lowered = (raw or "").lower()
    if any(token in lowered for token in ("accept", "accepted", "poster", "spotlight", "oral")) and "reject" not in lowered:
        return "accept"
    if any(token in lowered for token in ("reject", "rejected", "withdraw", "desk reject", "desk-reject")):
        return "reject"
    return "unknown"


def is_withdrawn_or_desk_rejected(record: dict[str, Any]) -> bool:
    """Detect withdrawn or desk-rejected submissions from metadata."""
    text = " ".join(
        str(record.get(key, ""))
        for key in ("decision_raw", "decision_binary", "paper_title", "paper_abstract", "decision_source")
    ).lower()
    content = record.get("review_content_raw", {})
    if isinstance(content, dict):
        text += " " + " ".join(str(key).lower() + " " + stringify_value(value).lower() for key, value in content.items())
    return any(token in text for token in ("withdrawn", "withdraw", "desk reject", "desk-reject"))


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Return row-wise L2-normalized vectors."""
    matrix = np.asarray(matrix, dtype=float)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    """Return one L2-normalized vector."""
    vector = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        return vector
    return vector / norm


def bootstrap_ci(values: list[float], iterations: int, seed: int) -> tuple[float, float]:
    """Compute a percentile bootstrap confidence interval for a mean."""
    clean = np.asarray([value for value in values if math.isfinite(value)], dtype=float)
    if len(clean) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(iterations):
        sample = rng.choice(clean, size=len(clean), replace=True)
        draws.append(float(np.mean(sample)))
    return (float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)))


def shannon_metrics(labels: list[str], rare_threshold: int = 2) -> dict[str, Any]:
    """Compute label diversity metrics from observed labels."""
    counts = Counter(label for label in labels if label)
    total = sum(counts.values())
    if total == 0:
        return {
            "label_count": 0,
            "shannon_entropy": 0.0,
            "normalized_entropy": 0.0,
            "effective_number_of_labels": 0.0,
            "unique_labels_observed": 0,
            "rare_label_coverage": 0.0,
        }
    entropy = -sum((count / total) * math.log(count / total) for count in counts.values())
    unique = len(counts)
    normalized = entropy / math.log(unique) if unique > 1 else 0.0
    rare = sum(count for count in counts.values() if count <= rare_threshold)
    return {
        "label_count": int(total),
        "shannon_entropy": float(entropy),
        "normalized_entropy": float(normalized),
        "effective_number_of_labels": float(math.exp(entropy)),
        "unique_labels_observed": int(unique),
        "rare_label_coverage": float(rare / total),
    }


def grouped(rows: Iterable[dict[str, Any]], key: str) -> dict[Any, list[dict[str, Any]]]:
    """Group dictionaries by one key."""
    result: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        result[row.get(key)].append(row)
    return dict(result)


def seeded_shuffle(items: list[Any], seed: int) -> list[Any]:
    """Return a shuffled copy using a stable seed."""
    rng = random.Random(seed)
    out = list(items)
    rng.shuffle(out)
    return out


def sleep_for_attempt(delays: list[int], attempt: int) -> None:
    """Sleep for the configured retry delay."""
    if attempt < len(delays):
        time.sleep(delays[attempt])


def has_env_credentials() -> bool:
    """Return whether OpenReview credentials were provided."""
    return bool(os.getenv("OPENREVIEW_USERNAME") and os.getenv("OPENREVIEW_PASSWORD"))
