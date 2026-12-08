from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from scientific_judgment_geometry.models.projection_heads import ClassifierHead, ProjectionHead


@dataclass(frozen=True)
class EncoderConfig:
    backbone_name: str = "allenai/scibert_scivocab_uncased"
    max_length: int = 512
    projection_dim: int = 256
    dropout: float = 0.1
    freeze_backbone: bool = False


class ScientificJudgmentEncoder(nn.Module):
    """Scientific judgment representation learning encoder.

    SciBERT backbone -> shared hidden state h -> z_J (judgment) + z_D (domain)

    Heads on z_J: concern (BCE), criterion (BCE), tradeoff (BCE), recommendation (CE)
    Head on z_D:  domain (CE)
    """

    def __init__(
        self,
        config: EncoderConfig,
        num_concern_types: int,
        num_criterion_types: int,
        num_domain_labels: int,
        num_action_labels: int = 0,
        num_tradeoff_types: int = 0,
    ) -> None:
        super().__init__()
        self.config = config
        self.num_concern_types = num_concern_types
        self.num_criterion_types = num_criterion_types
        self.num_tradeoff_types = num_tradeoff_types
        self.num_domain_labels = num_domain_labels
        self.num_action_labels = num_action_labels

        try:
            from transformers import AutoModel, AutoTokenizer
        except Exception as exc:
            raise ImportError(
                "transformers is required for the SciBERT backbone. "
                "Install the dependencies listed in requirements.txt."
            ) from exc
        self.tokenizer = AutoTokenizer.from_pretrained(config.backbone_name)
        self.backbone = AutoModel.from_pretrained(config.backbone_name)

        hidden_size = self.backbone.config.hidden_size
        if config.freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False

        self.judgment_projection = ProjectionHead(hidden_size, config.projection_dim, config.dropout)
        self.domain_projection = ProjectionHead(hidden_size, config.projection_dim, config.dropout)

        self.concern_classifier = ClassifierHead(config.projection_dim, num_concern_types, config.dropout)
        self.criterion_classifier = ClassifierHead(config.projection_dim, num_criterion_types, config.dropout)
        self.tradeoff_classifier = ClassifierHead(config.projection_dim, num_tradeoff_types, config.dropout)
        self.recommendation_head = ClassifierHead(config.projection_dim, num_action_labels, config.dropout)
        self.domain_classifier = ClassifierHead(config.projection_dim, num_domain_labels, config.dropout)

    def tokenize(self, texts: list[str], device: torch.device | None = None) -> dict[str, torch.Tensor]:
        tokens = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.config.max_length,
            return_tensors="pt",
        )
        if device is not None:
            tokens = {key: value.to(device) for key, value in tokens.items()}
        return tokens

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        outputs = self.backbone(**kwargs)
        hidden = self._pool(outputs.last_hidden_state, attention_mask)

        z_j = self.judgment_projection(hidden)
        z_d = self.domain_projection(hidden)

        return {
            "hidden": hidden,
            "z_j": z_j,
            "z_d": z_d,
            "concern_logits": self.concern_classifier(z_j),
            "criterion_logits": self.criterion_classifier(z_j),
            "tradeoff_logits": self.tradeoff_classifier(z_j),
            "action_logits": self.recommendation_head(z_j),
            "domain_logits": self.domain_classifier(z_d),
        }

    @staticmethod
    def _pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
        summed = (last_hidden_state * mask).sum(dim=1)
        lengths = mask.sum(dim=1).clamp_min(1.0)
        return summed / lengths
