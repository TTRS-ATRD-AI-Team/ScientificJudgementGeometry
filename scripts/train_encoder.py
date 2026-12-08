from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _check_numpy_compat() -> None:
    """Warn early if NumPy 2.x is installed but scipy was built for NumPy 1.x."""
    try:
        import numpy

        if int(numpy.__version__.split(".")[0]) >= 2:
            try:
                import scipy  # noqa: F401
            except ImportError as exc:
                if "numpy.core.multiarray" in str(exc):
                    print(
                        "[WARNING] NumPy 2.x detected but scipy is compiled for NumPy 1.x. "
                        "This will crash when importing transformers. "
                        "Fix: pip install 'numpy<2' or upgrade scipy/scikit-learn."
                    )
    except ImportError:
        pass

from scientific_judgment_geometry.data.datasets import MultiLabelVocabulary, ScientificJudgmentDataset
from scientific_judgment_geometry.data.schema import ScientificJudgmentEpisode
from scientific_judgment_geometry.models.encoder import EncoderConfig, ScientificJudgmentEncoder
from scientific_judgment_geometry.training.objectives import LossWeights, ScientificJudgmentObjective
from scientific_judgment_geometry.training.trainer import GeometryTrainer
from scientific_judgment_geometry.utils.config import load_yaml
from scientific_judgment_geometry.utils.seed import set_seed


def read_judgment_episodes_jsonl(path: str) -> list[ScientificJudgmentEpisode]:
    episodes = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                episodes.append(ScientificJudgmentEpisode.from_dict(json.loads(line)))
    return episodes


def main() -> None:
    _check_numpy_compat()

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to judgment_episodes.jsonl")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--concern-taxonomy", default="configs/concern_taxonomy.json")
    args = parser.parse_args()
    config = load_yaml(args.config)
    set_seed(int(config.get("seed", 13)))

    episodes = read_judgment_episodes_jsonl(args.data)
    print(f"Loaded {len(episodes)} judgment episodes")

    empty_claim = sum(1 for ep in episodes if not ep.claim)
    if empty_claim > 0.8 * len(episodes):
        print(
            "[WARNING] >80% episodes have empty claims, criteria, and tradeoffs — "
            "Check that the input follows the documented episode schema."
        )

    taxonomy = {}
    if Path(args.concern_taxonomy).exists():
        taxonomy = json.loads(Path(args.concern_taxonomy).read_text(encoding="utf-8"))

    concern_vocab = MultiLabelVocabulary.from_taxonomy(args.concern_taxonomy) if Path(args.concern_taxonomy).exists() else None
    criterion_vocab = MultiLabelVocabulary.from_taxonomy_categories(args.concern_taxonomy) if Path(args.concern_taxonomy).exists() else None

    dataset = ScientificJudgmentDataset(
        episodes,
        concern_vocab=concern_vocab,
        criterion_vocab=criterion_vocab,
        taxonomy=taxonomy,
    )

    model_config = config.get("model", {})
    if "num_concern_types" in model_config:
        del model_config["num_concern_types"]
    if "num_criterion_types" in model_config:
        del model_config["num_criterion_types"]
    if "num_tradeoff_types" in model_config:
        del model_config["num_tradeoff_types"]

    print(f"Concern types: {len(dataset.concern_vocab)}")
    print(f"Criterion types: {len(dataset.criterion_vocab)}")
    print(f"Tradeoff types: {len(dataset.tradeoff_vocab)}")
    print(f"Action labels: {len(dataset.action_vocab)}")
    print(f"Domain labels: {len(dataset.domain_vocab)}")

    if len(dataset.domain_vocab) < 2:
        print("[WARNING] Only 1 domain found. Domain CE loss skipped — consider multi-domain data.")
    if len(dataset.action_vocab) < 2:
        print("[WARNING] Only 1 action found. Action CE loss skipped.")

    model = ScientificJudgmentEncoder(
        EncoderConfig(**model_config),
        num_concern_types=len(dataset.concern_vocab),
        num_criterion_types=len(dataset.criterion_vocab),
        num_domain_labels=len(dataset.domain_vocab),
        num_action_labels=len(dataset.action_vocab),
        num_tradeoff_types=len(dataset.tradeoff_vocab),
    )

    loss_config = config.get("losses", {})
    objective = ScientificJudgmentObjective(LossWeights(**loss_config))

    training = config.get("training", {})
    trainer = GeometryTrainer(
        model=model,
        objective=objective,
        train_dataset=dataset,
        output_dir=training.get("output_dir", "checkpoints"),
        log_dir=training.get("log_dir", "logs"),
        batch_size=training.get("batch_size", 8),
        learning_rate=training.get("learning_rate", 2e-5),
        weight_decay=training.get("weight_decay", 0.01),
        mixed_precision=training.get("mixed_precision", "no"),
        num_workers=training.get("num_workers", 0),
        save_epoch_checkpoints=training.get("save_epoch_checkpoints", True),
    )
    latest = trainer.train(
        epochs=training.get("epochs", 3),
        resume_from=training.get("resume_from"),
    )
    print(f"Saved checkpoint to {latest}")


if __name__ == "__main__":
    main()
