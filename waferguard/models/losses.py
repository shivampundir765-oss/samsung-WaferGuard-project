"""Focal Loss, Cost-Weighted Recall (CWR), masked reconstruction MSE, and joint loss."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn
import torch.nn.functional as nnf

from waferguard.data.wafer_maps import KNOWN_CLASSES

DEFAULT_COST_WEIGHTS: dict[str, float] = {
    "Scratch": 5.0,
    "Donut": 4.0,
    "Edge-Ring": 3.0,
    "Center": 3.0,
    "Loc": 2.0,
    "Edge-Loc": 2.0,
    "none": 1.0,
}


def compute_inverse_sqrt_alpha(
    class_counts: npt.NDArray[np.integer] | list[int],
) -> torch.Tensor:
    """Compute normalised per-class alpha_c = normalised (1 / sqrt(freq_c))."""
    counts = np.asarray(class_counts, dtype=np.float64)
    counts = np.maximum(counts, 1.0)
    inv_sqrt = 1.0 / np.sqrt(counts)
    normed = inv_sqrt / inv_sqrt.mean()
    return torch.from_numpy(normed.astype(np.float32))


class FocalLoss(nn.Module):
    """Multi-class Focal Loss: -alpha_t * (1 - p_t)^gamma * log(clamp(p_t, 1e-8))."""

    def __init__(
        self,
        alpha: torch.Tensor | None = None,
        gamma: float = 2.0,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.eps = float(eps)
        self.alpha: torch.Tensor | None
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = nnf.softmax(logits, dim=-1)
        p_t = probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
        p_t_clamped = p_t.clamp(min=self.eps, max=1.0)
        log_pt = torch.log(p_t_clamped)

        focal_weight = (1.0 - p_t_clamped) ** self.gamma
        if self.alpha is not None:
            alpha_t = self.alpha.to(logits.device)[targets]
            loss = -alpha_t * focal_weight * log_pt
        else:
            loss = -focal_weight * log_pt
        return loss.mean()


def per_sample_masked_recon_mse(
    recon: torch.Tensor,
    target: torch.Tensor,
    inside_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute e = (1 / |Omega|) * sum_{(i,j) in Omega} ||x_ij - xhat_ij||^2 per sample."""
    mask = (inside_mask > 0).float()
    if mask.ndim == 3:
        mask = mask.unsqueeze(1)
    sq_err = ((recon - target) ** 2) * mask
    omega = mask.sum(dim=(1, 2, 3)).clamp(min=1.0) * recon.shape[1]
    return sq_err.sum(dim=(1, 2, 3)) / omega


def masked_recon_mse(
    recon: torch.Tensor,
    target: torch.Tensor,
    inside_mask: torch.Tensor,
) -> torch.Tensor:
    """Batch mean of per-sample masked reconstruction MSE over inside-wafer pixels."""
    return per_sample_masked_recon_mse(recon, target, inside_mask).mean()


def cost_weighted_recall(
    y_true: npt.NDArray[np.integer] | list[int],
    y_pred: npt.NDArray[np.integer] | list[int],
    *,
    class_names: tuple[str, ...] = KNOWN_CLASSES,
    weights: dict[str, float] = DEFAULT_COST_WEIGHTS,
) -> float:
    """Compute CWR = sum_c (w_c * Recall_c) / sum_c w_c."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    num = 0.0
    den = 0.0
    for idx, name in enumerate(class_names):
        w_c = float(weights.get(name, 1.0))
        pos = yt == idx
        n_pos = int(pos.sum())
        if n_pos == 0:
            continue
        recall_c = float(((yp == idx) & pos).sum()) / n_pos
        num += w_c * recall_c
        den += w_c
    return num / den if den > 0.0 else 0.0


def joint_wafer_loss(
    *,
    logits: torch.Tensor,
    targets: torch.Tensor,
    recon: torch.Tensor,
    recon_target: torch.Tensor,
    inside_mask: torch.Tensor,
    pred_severity: torch.Tensor,
    true_severity: torch.Tensor,
    focal_loss_fn: FocalLoss,
    lambda_r: float = 1.0,
    lambda_s: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute L = FL + lambda_r * MSE_mask + lambda_s * Huber(severity)."""
    fl = focal_loss_fn(logits, targets)
    mse = masked_recon_mse(recon, recon_target, inside_mask)
    huber = nnf.huber_loss(pred_severity, true_severity, delta=5.0)
    total = fl + lambda_r * mse + lambda_s * huber
    parts = {
        "focal": float(fl.detach().item()),
        "recon_mse": float(mse.detach().item()),
        "severity_huber": float(huber.detach().item()),
        "total": float(total.detach().item()),
    }
    return total, parts
