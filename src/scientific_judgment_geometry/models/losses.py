from __future__ import annotations

import torch
import torch.nn.functional as F


def supervised_contrastive_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    domains: torch.Tensor | None = None,
    temperature: float = 0.1,
    cross_domain_only: bool = True,
) -> torch.Tensor:
    embeddings = F.normalize(embeddings, dim=-1)
    logits = embeddings @ embeddings.T / temperature
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()

    batch_size = embeddings.shape[0]
    eye = torch.eye(batch_size, dtype=torch.bool, device=embeddings.device)
    positive_mask = labels[:, None].eq(labels[None, :]) & ~eye
    if cross_domain_only and domains is not None:
        positive_mask = positive_mask & domains[:, None].ne(domains[None, :])

    exp_logits = torch.exp(logits) * (~eye)
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))
    positive_counts = positive_mask.sum(dim=1)
    valid = positive_counts > 0
    if not valid.any():
        return embeddings.new_zeros(())
    loss = -(log_prob * positive_mask).sum(dim=1)[valid] / positive_counts[valid]
    return loss.mean()


def _jaccard_similarity(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Jaccard similarity between two sets of multi-hot binary vectors.

    Returns (N, N) matrix where entry (i, j) is |a_i ∩ b_j| / |a_i ∪ b_j|.
    When both sets are empty, returns 0.0.
    """
    intersection = a @ b.T
    a_sum = a.sum(dim=1, keepdim=True)
    b_sum = b.sum(dim=1, keepdim=True)
    union = a_sum + b_sum.T - intersection
    return intersection / union.clamp_min(1e-8)


def judgment_trace_contrastive_loss(
    embeddings: torch.Tensor,
    concern_labels: torch.Tensor,
    criterion_labels: torch.Tensor,
    tradeoff_labels: torch.Tensor,
    action_labels: torch.Tensor,
    domain_labels: torch.Tensor,
    temperature: float = 0.1,
    concern_weight: float = 1.0,
    criterion_weight: float = 1.0,
    tradeoff_weight: float = 1.5,
    action_weight: float = 0.0,
    similarity_threshold: float = 0.3,
    return_diagnostics: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
    """Contrastive loss using weighted judgment trace similarity as positive criterion.

    Positive pairs: different domains AND judgment_trace_similarity > threshold.

    judgment_trace_similarity =
        w_c * Jaccard(concern) + w_k * Jaccard(criterion)
        + w_t * Jaccard(tradeoff)

    Action exact match is optional and disabled by default.

    Args:
        embeddings: (N, D) L2-normalized embeddings.
        concern_labels: (N, Cc) binary multi-hot concern labels.
        criterion_labels: (N, Ck) binary multi-hot criterion labels.
        tradeoff_labels: (N, Ct) binary multi-hot tradeoff labels.
        action_labels: (N,) integer action labels.
        domain_labels: (N,) integer domain labels.
        temperature: contrastive temperature.
        concern_weight: weight for concern Jaccard in similarity score.
        criterion_weight: weight for criterion Jaccard in similarity score.
        tradeoff_weight: weight for tradeoff Jaccard in similarity score.
        action_weight: optional weight for action exact match in similarity score.
        similarity_threshold: minimum similarity score for a positive pair.

    Returns:
        Scalar contrastive loss.
    """
    embeddings = F.normalize(embeddings, dim=-1)
    logits = embeddings @ embeddings.T / temperature
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()

    batch_size = embeddings.shape[0]
    eye = torch.eye(batch_size, dtype=torch.bool, device=embeddings.device)

    score = embeddings.new_zeros(batch_size, batch_size)

    if concern_labels.shape[1] > 0:
        score += concern_weight * _jaccard_similarity(concern_labels, concern_labels)
    if criterion_labels.shape[1] > 0:
        score += criterion_weight * _jaccard_similarity(criterion_labels, criterion_labels)
    if tradeoff_labels.shape[1] > 0:
        score += tradeoff_weight * _jaccard_similarity(tradeoff_labels, tradeoff_labels)
    if action_weight > 0.0 and action_labels.numel() > 0:
        score += action_weight * action_labels[:, None].eq(action_labels[None, :]).float()

    positive_mask = (score > similarity_threshold) & ~eye
    positive_mask = positive_mask & domain_labels[:, None].ne(domain_labels[None, :])

    exp_logits = torch.exp(logits) * (~eye)
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))
    positive_counts = positive_mask.sum(dim=1)
    valid = positive_counts > 0
    diagnostics = {
        "contrastive_zero_positive_ratio": float((~valid).float().mean().detach().cpu()),
        "contrastive_mean_positive_count": float(positive_counts.float().mean().detach().cpu()),
        "contrastive_num_positive_pairs": float(positive_mask.sum().detach().cpu()),
    }
    if not valid.any():
        loss = embeddings.new_zeros(())
        return (loss, diagnostics) if return_diagnostics else loss
    loss = -(log_prob * positive_mask).sum(dim=1)[valid] / positive_counts[valid]
    loss = loss.mean()
    return (loss, diagnostics) if return_diagnostics else loss


def covariance_penalty(z_j: torch.Tensor, z_d: torch.Tensor) -> torch.Tensor:
    z_j = z_j - z_j.mean(dim=0, keepdim=True)
    z_d = z_d - z_d.mean(dim=0, keepdim=True)
    cov = z_j.T @ z_d / max(z_j.shape[0] - 1, 1)
    return cov.pow(2).mean()
