"""Export the exact frozen representations used by the paper evaluations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from representation_io import fit_domain_residualizer, apply_domain_residualizer, write_json
from scientific_judgment_geometry.data.datasets import MultiLabelVocabulary, ScientificJudgmentDataset
from scientific_judgment_geometry.data.schema import ScientificJudgmentEpisode
from scientific_judgment_geometry.models.encoder import EncoderConfig, ScientificJudgmentEncoder


def read_episodes(path: Path) -> list[ScientificJudgmentEpisode]:
    episodes: list[ScientificJudgmentEpisode] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                episodes.append(ScientificJudgmentEpisode.from_dict(json.loads(line)))
    return episodes


def encoder_config_kwargs(raw: dict[str, Any]) -> dict[str, Any]:
    allowed = set(EncoderConfig.__dataclass_fields__)
    return {key: value for key, value in raw.items() if key in allowed}


def create_dataset(
    episodes: list[ScientificJudgmentEpisode],
    taxonomy_path: Path,
) -> ScientificJudgmentDataset:
    taxonomy = json.loads(taxonomy_path.read_text(encoding="utf-8"))
    return ScientificJudgmentDataset(
        episodes,
        concern_vocab=MultiLabelVocabulary.from_taxonomy(taxonomy_path),
        criterion_vocab=MultiLabelVocabulary.from_taxonomy_categories(taxonomy_path),
        taxonomy=taxonomy,
    )


def load_trained_encoder(
    checkpoint: dict[str, Any],
    dataset: ScientificJudgmentDataset,
    device: torch.device,
) -> ScientificJudgmentEncoder:
    config = EncoderConfig(**encoder_config_kwargs(dict(checkpoint.get("config", {}))))
    model = ScientificJudgmentEncoder(
        config,
        num_concern_types=int(checkpoint.get("num_concern_types", len(dataset.concern_vocab))),
        num_criterion_types=int(checkpoint.get("num_criterion_types", len(dataset.criterion_vocab))),
        num_domain_labels=int(checkpoint.get("num_domain_labels", len(dataset.domain_vocab))),
        num_action_labels=int(checkpoint.get("num_action_labels", len(dataset.action_vocab))),
        num_tradeoff_types=int(checkpoint.get("num_tradeoff_types", len(dataset.tradeoff_vocab))),
    )
    result = model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(
            f"Checkpoint/model mismatch; missing={result.missing_keys}, "
            f"unexpected={result.unexpected_keys}"
        )
    model.to(device)
    model.eval()
    return model


def new_raw_scibert_encoder(
    checkpoint: dict[str, Any],
    dataset: ScientificJudgmentDataset,
    device: torch.device,
) -> ScientificJudgmentEncoder:
    """Instantiate the pretrained SciBERT backbone without learned paper weights."""
    config = EncoderConfig(**encoder_config_kwargs(dict(checkpoint.get("config", {}))))
    model = ScientificJudgmentEncoder(
        config,
        num_concern_types=len(dataset.concern_vocab),
        num_criterion_types=len(dataset.criterion_vocab),
        num_domain_labels=len(dataset.domain_vocab),
        num_action_labels=len(dataset.action_vocab),
        num_tradeoff_types=len(dataset.tradeoff_vocab),
    )
    model.to(device)
    model.eval()
    return model


def metadata_record(
    episode: ScientificJudgmentEpisode,
    dataset_item: dict[str, Any],
    dataset: ScientificJudgmentDataset,
    index: int,
) -> dict[str, Any]:
    return {
        "index": index,
        "episode_id": episode.episode_id,
        "source": episode.source,
        "domain": episode.domain,
        "source_document_id": episode.research_object,
        "source_group_id": episode.source_group_id,
        "concerns": dataset.concern_vocab.decode_multi_hot(dataset_item["concern_labels"]),
        "criteria": dataset.criterion_vocab.decode_multi_hot(dataset_item["criterion_labels"]),
        "tradeoffs": dataset.tradeoff_vocab.decode_multi_hot(dataset_item["tradeoff_labels"]),
        "recommended_action": dataset_item["action_name"],
        "raw_judgment_trace_text": dataset_item["input_text"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--taxonomy",
        type=Path,
        default=ROOT / "configs/concern_taxonomy.json",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--skip-raw-scibert",
        action="store_true",
        help="Use for ablation checkpoints; the raw baseline is exported once for the full model.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        args.device
        if args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    episodes = read_episodes(args.episodes)
    dataset = create_dataset(episodes, args.taxonomy)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    trained = load_trained_encoder(checkpoint, dataset, device)
    raw_scibert = (
        None
        if args.skip_raw_scibert
        else new_raw_scibert_encoder(checkpoint, dataset, device)
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda batch: batch,
    )

    bundle_path = args.output_dir / "episode_embeddings.jsonl"
    z_j_chunks: list[np.ndarray] = []
    z_d_chunks: list[np.ndarray] = []
    raw_chunks: list[np.ndarray] = []
    offset = 0
    with bundle_path.open("w", encoding="utf-8") as handle, torch.no_grad():
        for batch in loader:
            texts = [item["input_text"] for item in batch]
            trained_outputs = trained(**trained.tokenize(texts, device=device))
            z_j = trained_outputs["z_j"].detach().cpu().numpy().astype(np.float32)
            z_d = trained_outputs["z_d"].detach().cpu().numpy().astype(np.float32)
            z_j_chunks.append(z_j)
            z_d_chunks.append(z_d)
            if raw_scibert is not None:
                raw_outputs = raw_scibert(**raw_scibert.tokenize(texts, device=device))
                hidden = raw_outputs["hidden"].detach().cpu().numpy().astype(np.float32)
                raw_chunks.append(hidden)
            for local_index, dataset_item in enumerate(batch):
                record = metadata_record(
                    episodes[offset + local_index],
                    dataset_item,
                    dataset,
                    offset + local_index,
                )
                record["z_J"] = z_j[local_index].astype(float).tolist()
                record["z_D"] = z_d[local_index].astype(float).tolist()
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            offset += len(batch)

    z_j_all = np.concatenate(z_j_chunks, axis=0)
    z_d_all = np.concatenate(z_d_chunks, axis=0)
    raw_all = np.concatenate(raw_chunks, axis=0) if raw_chunks else None
    domains = [episode.domain for episode in episodes]
    residualizer = fit_domain_residualizer(z_j_all, domains, alpha=1.0)
    residualized = apply_domain_residualizer(z_j_all, domains, residualizer)

    np.save(args.output_dir / "domain_residualized_zj.npy", residualized.astype(np.float32))
    if raw_all is not None:
        np.save(args.output_dir / "raw_scibert.npy", raw_all)
    np.savez(
        args.output_dir / "domain_residualizer.npz",
        coef=np.asarray(residualizer["coef"], dtype=np.float32),
        intercept=np.asarray(residualizer["intercept"], dtype=np.float32),
        domain_ids=np.asarray(residualizer["domain_ids"], dtype=str),
        alpha=np.asarray([residualizer["alpha"]], dtype=np.float32),
    )
    write_json(
        args.output_dir / "representation_manifest.json",
        {
            "episodes": str(args.episodes),
            "checkpoint": str(args.checkpoint),
            "episode_count": len(episodes),
            "bundle": str(bundle_path),
            "raw_z_J_shape": list(z_j_all.shape),
            "z_D_shape": list(z_d_all.shape),
            "raw_scibert_shape": list(raw_all.shape) if raw_all is not None else None,
            "residualization": "Ridge(alpha=1.0) from sorted one-hot domains to raw z_J; subtract; row-L2 normalize",
        },
    )
    print(f"Wrote aligned representations to {args.output_dir}")


if __name__ == "__main__":
    main()
