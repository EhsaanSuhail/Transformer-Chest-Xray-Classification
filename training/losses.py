"""Multi-label losses. All take raw logits: sigmoid is applied inside the loss, never before it.

``bce``          plain BCEWithLogitsLoss - the baseline every model is trained with first.
``weighted_bce`` BCEWithLogitsLoss with per-finding pos_weight = negatives / positives,
                 computed from the TRAINING split only.
``focal``        sigmoid focal loss (Lin et al., 2017), down-weights easy examples.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

LOSS_NAMES = ("bce", "weighted_bce", "focal")


def compute_pos_weight(train_targets: np.ndarray, max_weight: float | None = None) -> torch.Tensor:
    """Per-finding negatives/positives ratio from a [N, K] 0/1 training-label matrix."""
    targets = np.asarray(train_targets, dtype=np.float64)
    positives = targets.sum(axis=0)
    negatives = targets.shape[0] - positives
    weight = negatives / np.clip(positives, 1.0, None)
    if max_weight is not None:
        weight = np.minimum(weight, float(max_weight))
    return torch.tensor(weight, dtype=torch.float32)


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, alpha: float | None = None):
        super().__init__()
        if alpha is not None and not 0.0 < alpha < 1.0:
            raise ValueError(f"focal alpha must be in (0, 1) or None, got {alpha}")
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p = torch.sigmoid(logits)
        p_t = p * targets + (1 - p) * (1 - targets)
        loss = bce * (1 - p_t).pow(self.gamma)
        if self.alpha is not None:
            loss = loss * (self.alpha * targets + (1 - self.alpha) * (1 - targets))
        return loss.mean()


def build_loss(cfg_loss: dict, train_targets: np.ndarray | None = None) -> nn.Module:
    name = cfg_loss["name"]
    if name == "bce":
        return nn.BCEWithLogitsLoss()
    if name == "weighted_bce":
        if train_targets is None:
            raise ValueError("weighted_bce needs the training labels to compute pos_weight")
        return nn.BCEWithLogitsLoss(pos_weight=compute_pos_weight(train_targets, cfg_loss.get("pos_weight_max")))
    if name == "focal":
        alpha = cfg_loss.get("focal_alpha")
        return FocalLoss(float(cfg_loss.get("focal_gamma", 2.0)), None if alpha is None else float(alpha))
    raise ValueError(f"unknown loss {name!r}; choose one of {LOSS_NAMES}")
