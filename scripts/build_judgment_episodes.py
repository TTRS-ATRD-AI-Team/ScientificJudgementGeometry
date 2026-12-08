from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scientific_judgment_geometry.data.processors.judgment_extractor import JudgmentExtractor
from scientific_judgment_geometry.data.processors.llm_completion import create_completion_fn
from scientific_judgment_geometry.data.schema import SourceDocument


def read_source_documents(path: str) -> list[SourceDocument]:
    docs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                docs.append(SourceDocument(**json.loads(line)))
    return docs


def write_episodes_jsonl(episodes, output_path: str) -> None:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for ep in episodes:
            f.write(json.dumps(ep.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-documents", required=True, help="Path to source_documents.jsonl")
    parser.add_argument("--output", default="data/processed/judgment_episodes.jsonl")
    parser.add_argument("--taxonomy", default="configs/concern_taxonomy.json")
    parser.add_argument("--action-map", default="configs/action_normalization.json")
    parser.add_argument("--tradeoff-map", default="configs/tradeoff_taxonomy.json")
    parser.add_argument("--cache-dir", default="data/judgment_cache")
    parser.add_argument("--limit", type=int, default=0, help="Process only N documents (0 = all)")
    parser.add_argument("--keyword-only", action="store_true", help="Use keyword fallback only, no LLM")
    parser.add_argument("--model", default=None, help="LLM model override")
    args = parser.parse_args()

    documents = read_source_documents(args.source_documents)
    if args.limit > 0:
        documents = documents[: args.limit]
    print(f"Loaded {len(documents)} source documents")

    completion_fn = None if args.keyword_only else create_completion_fn(model=args.model)
    if completion_fn is not None:
        print("[LLM mode] Using LLM for judgment extraction")
    else:
        print("[WARNING] No LLM configured — using keyword fallback only.")
        print("  Set OPENAI_API_KEY or ANTHROPIC_API_KEY to enable structured judgment extraction.")
        print("  Keyword-fallback episodes will have empty claims, evidence, criteria, and tradeoffs.")
        print("  Use --keyword-only to suppress this warning.")

    taxonomy = {}
    if Path(args.taxonomy).exists():
        taxonomy = json.loads(Path(args.taxonomy).read_text(encoding="utf-8"))

    action_map = {}
    if Path(args.action_map).exists():
        action_map = json.loads(Path(args.action_map).read_text(encoding="utf-8"))

    tradeoff_map = {}
    if Path(args.tradeoff_map).exists():
        tradeoff_map = json.loads(Path(args.tradeoff_map).read_text(encoding="utf-8"))
        print(f"Loaded tradeoff taxonomy: {len([k for k in tradeoff_map if not k.startswith('_')])} categories")

    extractor = JudgmentExtractor(
        completion_fn=completion_fn,
        taxonomy=taxonomy,
        cache_dir=args.cache_dir,
        action_map=action_map,
        tradeoff_map=tradeoff_map,
    )

    episodes = []
    skipped = 0
    for i, doc in enumerate(documents):
        try:
            ep = extractor.extract_episode(doc)
            episodes.append(ep)
        except ValueError:
            skipped += 1
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(documents)} ({skipped} skipped, {extractor.fallback_count} LLM fallbacks)")

    write_episodes_jsonl(episodes, args.output)
    print(f"Built {len(episodes)} judgment episodes ({skipped} skipped) -> {args.output}")

    empty_claim = sum(1 for ep in episodes if not ep.claim)
    empty_evidence = sum(1 for ep in episodes if not ep.evidence)
    empty_criteria = sum(1 for ep in episodes if not ep.evaluation_criteria)
    empty_tradeoffs = sum(1 for ep in episodes if not ep.tradeoffs)
    empty_action = sum(1 for ep in episodes if not ep.recommended_action)

    print(f"\n--- Quality Report ---")
    print(f"  empty claim:      {empty_claim}/{len(episodes)} ({100*empty_claim/max(len(episodes),1):.1f}%)")
    print(f"  empty evidence:   {empty_evidence}/{len(episodes)} ({100*empty_evidence/max(len(episodes),1):.1f}%)")
    print(f"  empty criteria:   {empty_criteria}/{len(episodes)} ({100*empty_criteria/max(len(episodes),1):.1f}%)")
    print(f"  empty tradeoffs:  {empty_tradeoffs}/{len(episodes)} ({100*empty_tradeoffs/max(len(episodes),1):.1f}%)")
    print(f"  empty action:     {empty_action}/{len(episodes)} ({100*empty_action/max(len(episodes),1):.1f}%)")

    if empty_claim > 0.8 * len(episodes):
        print("[WARNING] >80% episodes have empty claims — likely keyword-fallback mode was used.")
        print("  Consider re-running with OPENAI_API_KEY or ANTHROPIC_API_KEY set for LLM extraction.")

    # Report unmapped label values for inspection
    unmapped = extractor.dump_unmapped()
    unmapped_actions = unmapped.get("unmapped_actions", [])
    unmapped_trades = unmapped.get("unmapped_tradeoffs", [])
    unmapped_criteria = unmapped.get("unmapped_criteria", [])
    if unmapped_actions:
        print(f"\n--- Unmapped recommended_actions (top 20) ---")
        print(f"  Total unmapped unique: {len(unmapped_actions)}")
        for val, cnt in unmapped_actions[:20]:
            print(f"  [{cnt:>4}] {val[:120]}")
    if unmapped_criteria:
        print(f"\n--- Unmapped evaluation_criteria (top 20) ---")
        print(f"  Total unmapped unique: {len(unmapped_criteria)}")
        for val, cnt in unmapped_criteria[:20]:
            print(f"  [{cnt:>4}] {val[:120]}")
    if unmapped_trades:
        print(f"\n--- Unmapped tradeoffs (top 20) ---")
        print(f"  Total unmapped unique: {len(unmapped_trades)}")
        for val, cnt in unmapped_trades[:20]:
            print(f"  [{cnt:>4}] {val[:120]}")

    domains = {}
    sources = {}
    actions = {}
    for ep in episodes:
        domains[ep.domain] = domains.get(ep.domain, 0) + 1
        sources[ep.source] = sources.get(ep.source, 0) + 1
        actions[ep.recommended_action] = actions.get(ep.recommended_action, 0) + 1
    print(f"Actions: {actions}")
    print(f"Sources: {sources}")
    top_domains = sorted(domains.items(), key=lambda x: -x[1])[:10]
    print(f"Top domains: {top_domains}")


if __name__ == "__main__":
    main()
