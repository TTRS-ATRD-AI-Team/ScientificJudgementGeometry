from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from scientific_judgment_geometry.models.losses import (
    covariance_penalty,
    judgment_trace_contrastive_loss,
)


def _safe_bce(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """BCE with logits, safe against zero feature dimensions."""
    if logits.shape[1] == 0:
        return logits.new_zeros(())
    return F.binary_cross_entropy_with_logits(logits, labels)


@dataclass(frozen=True)
class LossWeights:
    contrastive: float = 1.0
    concern: float = 1.0
    criterion: float = 1.0
    tradeoff: float = 1.0
    recommended_action: float = 0.1
    domain: float = 1.0
    separation: float = 0.1
    contrastive_temperature: float = 0.1
    concern_sim_weight: float = 1.0
    criterion_sim_weight: float = 1.0
    tradeoff_sim_weight: float = 1.5
    action_sim_weight: float = 0.0
    judgment_similarity_threshold: float = 0.3


class ScientificJudgmentObjective:
    """Composite objective for scientific judgment geometry learning.

    L_total = lambda1*L_contrastive + lambda2*L_concern + lambda3*L_criterion
            + lambda4*L_action + lambda5*L_domain + lambda6*L_sep
    """

    def __init__(self, weights: LossWeights) -> None:
        self.weights = weights

    def __call__(
        self,
        outputs: dict[str, torch.Tensor],
        domain_labels: torch.Tensor,
        concern_labels: torch.Tensor,
        criterion_labels: torch.Tensor,
        action_labels: torch.Tensor,
        tradeoff_labels: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        device = outputs["z_j"].device

        contrastive_loss, contrastive_diagnostics = judgment_trace_contrastive_loss(
            outputs["z_j"],
            concern_labels,
            criterion_labels,
            tradeoff_labels,
            action_labels,
            domain_labels,
            temperature=self.weights.contrastive_temperature,
            concern_weight=self.weights.concern_sim_weight,
            criterion_weight=self.weights.criterion_sim_weight,
            tradeoff_weight=self.weights.tradeoff_sim_weight,
            action_weight=self.weights.action_sim_weight,
            similarity_threshold=self.weights.judgment_similarity_threshold,
            return_diagnostics=True,
        )

        concern_loss = _safe_bce(outputs["concern_logits"], concern_labels)
        criterion_loss = _safe_bce(outputs["criterion_logits"], criterion_labels)
        tradeoff_loss = _safe_bce(outputs["tradeoff_logits"], tradeoff_labels)

        num_action_classes = outputs["action_logits"].shape[1]
        if num_action_classes >= 2:
            action_loss = F.cross_entropy(outputs["action_logits"], action_labels)
            action_weight = self.weights.recommended_action
        else:
            action_loss = outputs["action_logits"].new_zeros(())
            action_weight = 0.0

        num_domain_classes = outputs["domain_logits"].shape[1]
        if num_domain_classes >= 2:
            domain_loss = F.cross_entropy(outputs["domain_logits"], domain_labels)
            domain_weight = self.weights.domain
        else:
            domain_loss = outputs["domain_logits"].new_zeros(())
            domain_weight = 0.0

        sep_loss = covariance_penalty(outputs["z_j"], outputs["z_d"])

        total = (
            self.weights.contrastive * contrastive_loss
            + self.weights.concern * concern_loss
            + self.weights.criterion * criterion_loss
            + self.weights.tradeoff * tradeoff_loss
            + action_weight * action_loss
            + domain_weight * domain_loss
            + self.weights.separation * sep_loss
        )

        metrics: dict[str, float] = {
            "loss": float(total.detach().cpu()),
            "contrastive": float(contrastive_loss.detach().cpu()),
            "concern_bce": float(concern_loss.detach().cpu()),
            "criterion_bce": float(criterion_loss.detach().cpu()),
            "tradeoff_bce": float(tradeoff_loss.detach().cpu()),
            "action_ce": float(action_loss.detach().cpu()),
            "domain_ce": float(domain_loss.detach().cpu()),
            "separation": float(sep_loss.detach().cpu()),
            **contrastive_diagnostics,
        }

        return total, metrics
