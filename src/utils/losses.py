from __future__ import annotations

import torch
import torch.nn.functional as F


def class_balanced_alpha(pos: float, neg: float, beta: float) -> float:
    pos = float(pos)
    neg = float(neg)
    if pos <= 0 or neg <= 0:
        return 0.5
    beta = float(beta)
    w_pos = (1.0 - beta) / (1.0 - beta ** pos)
    w_neg = (1.0 - beta) / (1.0 - beta ** neg)
    alpha = w_pos / (w_pos + w_neg)
    return float(alpha)


def focal_loss_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = 2.0,
    alpha: float | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    p_t = probs * targets + (1 - probs) * (1 - targets)
    loss = bce * ((1 - p_t) ** gamma)
    if alpha is not None:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    return loss


def asymmetric_loss_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma_pos: float = 1.0,
    gamma_neg: float = 4.0,
    clip: float = 0.05,
    alpha: float | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    if clip and clip > 0:
        probs_neg = (probs - clip).clamp(min=0)
    else:
        probs_neg = probs

    eps = 1e-6
    log_p = torch.log(probs.clamp(min=eps))
    log_1_p = torch.log((1 - probs_neg).clamp(min=eps))

    loss_pos = targets * ((1 - probs) ** gamma_pos) * log_p
    loss_neg = (1 - targets) * (probs ** gamma_neg) * log_1_p
    loss = -(loss_pos + loss_neg)

    if alpha is not None:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss

    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    return loss


def ldam_margins(pos: float, neg: float, max_m: float = 0.5) -> tuple[float, float]:
    pos = float(pos)
    neg = float(neg)
    if pos <= 0 or neg <= 0:
        return 0.0, 0.0
    max_m = float(max_m)
    n_min = min(pos, neg)
    m_pos = max_m * (n_min / pos) ** 0.25
    m_neg = max_m * (n_min / neg) ** 0.25
    return float(m_pos), float(m_neg)


def ldam_loss_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    m_pos: float,
    m_neg: float,
    s: float = 1.0,
    alpha: float | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
    targets = targets.float()
    m_pos_t = torch.tensor(m_pos, device=logits.device, dtype=logits.dtype)
    m_neg_t = torch.tensor(m_neg, device=logits.device, dtype=logits.dtype)
    adj_logits = logits - m_pos_t * targets + m_neg_t * (1.0 - targets)
    if s is not None:
        adj_logits = adj_logits * float(s)
    loss = F.binary_cross_entropy_with_logits(adj_logits, targets, reduction="none")
    if alpha is not None:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    return loss
