from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

try:
    from accelerate import Accelerator
except ImportError:  # pragma: no cover
    Accelerator = None

from scientific_judgment_geometry.models.encoder import ScientificJudgmentEncoder
from scientific_judgment_geometry.training.objectives import ScientificJudgmentObjective
from scientific_judgment_geometry.training.samplers import PositivePairBatchSampler


class GeometryTrainer:
    def __init__(
        self,
        model: ScientificJudgmentEncoder,
        objective: ScientificJudgmentObjective,
        train_dataset,
        output_dir: str | Path,
        log_dir: str | Path,
        batch_size: int = 8,
        learning_rate: float = 2e-5,
        weight_decay: float = 0.01,
        mixed_precision: str = "no",
        num_workers: int = 0,
        save_epoch_checkpoints: bool = True,
    ) -> None:
        self.model = model
        self.objective = objective
        self.train_dataset = train_dataset
        self.output_dir = Path(output_dir)
        self.log_dir = Path(log_dir)
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.mixed_precision = mixed_precision
        self.num_workers = num_workers
        self.save_epoch_checkpoints = save_epoch_checkpoints

    def train(self, epochs: int, resume_from: str | None = None) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        accelerator = Accelerator(mixed_precision=self.mixed_precision) if Accelerator else None
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        sampler = None
        if self.batch_size >= 2 and hasattr(self.train_dataset, "episodes"):
            sampler = PositivePairBatchSampler(
                self.train_dataset,
                batch_size=self.batch_size,
                concern_weight=self.objective.weights.concern_sim_weight,
                criterion_weight=self.objective.weights.criterion_sim_weight,
                tradeoff_weight=self.objective.weights.tradeoff_sim_weight,
                similarity_threshold=self.objective.weights.judgment_similarity_threshold,
            )
            print(f"Contrastive sampler diagnostics: {sampler.diagnostics}")

        if sampler is not None:
            loader = DataLoader(
                self.train_dataset,
                batch_sampler=sampler,
                num_workers=self.num_workers,
                collate_fn=lambda batch: batch,
            )
        else:
            loader = DataLoader(
                self.train_dataset,
                batch_size=self.batch_size,
                shuffle=True,
                num_workers=self.num_workers,
                collate_fn=lambda batch: batch,
            )
        optimizer = AdamW(self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)

        start_epoch = 0
        if resume_from:
            start_epoch = self._load_checkpoint(Path(resume_from), optimizer)

        if accelerator:
            self.model, optimizer, loader = accelerator.prepare(self.model, optimizer, loader)
        else:
            self.model.to(device)

        metrics_path = self.log_dir / "train_metrics.jsonl"
        for epoch in range(start_epoch, epochs):
            self.model.train()
            progress = tqdm(loader, desc=f"epoch {epoch + 1}/{epochs}")
            for batch in progress:
                optimizer.zero_grad(set_to_none=True)
                loss, metrics = self._step(batch, accelerator.device if accelerator else device)
                if accelerator:
                    accelerator.backward(loss)
                else:
                    loss.backward()
                optimizer.step()
                progress.set_postfix({"loss": f"{metrics['loss']:.4f}"})
                with metrics_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"epoch": epoch, **metrics}, sort_keys=True) + "\n")
            if self.save_epoch_checkpoints:
                self._save_checkpoint(epoch + 1, optimizer, self.output_dir / f"epoch_{epoch + 1}.pt")
        latest = self.output_dir / "latest.pt"
        self._save_checkpoint(epochs, optimizer, latest)
        return latest

    def _step(self, batch: list[dict[str, Any]], device: torch.device) -> tuple[torch.Tensor, dict[str, float]]:
        texts = [item["input_text"] for item in batch]
        tokens = self.model.tokenize(texts, device=device)

        domain_labels = torch.tensor([item["domain_label"] for item in batch], device=device)
        action_labels = torch.tensor([item["action_label"] for item in batch], device=device, dtype=torch.long)

        concern_tensors = [item["concern_labels"] for item in batch]
        concern_labels = torch.stack([t if isinstance(t, torch.Tensor) else torch.tensor(t) for t in concern_tensors]).to(device)

        criterion_tensors = [item["criterion_labels"] for item in batch]
        criterion_labels = torch.stack([t if isinstance(t, torch.Tensor) else torch.tensor(t) for t in criterion_tensors]).to(device)

        tradeoff_tensors = [item["tradeoff_labels"] for item in batch]
        tradeoff_labels = torch.stack([t if isinstance(t, torch.Tensor) else torch.tensor(t) for t in tradeoff_tensors]).to(device)

        outputs = self.model(**tokens)
        return self.objective(outputs, domain_labels, concern_labels, criterion_labels, action_labels, tradeoff_labels)

    def _save_checkpoint(self, epoch: int, optimizer: torch.optim.Optimizer, path: Path) -> None:
        model = self.model.module if hasattr(self.model, "module") else self.model
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": model.config.__dict__,
                "num_concern_types": model.num_concern_types,
                "num_criterion_types": model.num_criterion_types,
                "num_tradeoff_types": model.num_tradeoff_types,
                "num_domain_labels": model.num_domain_labels,
                "num_action_labels": model.num_action_labels,
            },
            path,
        )

    def _load_checkpoint(self, path: Path, optimizer: torch.optim.Optimizer) -> int:
        checkpoint = torch.load(path, map_location="cpu")
        load_result = self.model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        if load_result.missing_keys:
            print(f"[WARNING] Missing checkpoint keys: {load_result.missing_keys}")
            if any(key.startswith("tradeoff_classifier") for key in load_result.missing_keys):
                print("[WARNING] This checkpoint has an untrained tradeoff head; tradeoff metrics are not meaningful.")
        if load_result.unexpected_keys:
            print(f"[WARNING] Unexpected checkpoint keys: {load_result.unexpected_keys}")
        try:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        except ValueError as exc:
            print(f"[WARNING] Could not restore optimizer state: {exc}")
        return int(checkpoint.get("epoch", 0))
