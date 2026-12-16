"""Grad-CAM explainability over WaferNetHybrid's final residual block."""

from __future__ import annotations

import torch
import torch.nn.functional as nnf

from waferguard.models.network import WaferNetHybrid


def compute_gradcam(
    model: WaferNetHybrid,
    inputs: torch.Tensor,
    target_classes: torch.Tensor | None = None,
) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    """Compute [B, 64, 64] Grad-CAM heat-maps and (row, col) peak coordinates.

    alpha_k = (1/Z) * sum_{i,j} dy_c / dA^k_{ij}
    L_c = ReLU(sum_k alpha_k * A^k), upsampled 8x8 -> 64x64.
    """
    was_training = model.training
    model.eval()

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def _fwd_hook(_mod: torch.nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        activations.append(out)

    def _bwd_hook(
        _mod: torch.nn.Module,
        _grad_in: tuple[torch.Tensor | None, ...],
        grad_out: tuple[torch.Tensor | None, ...],
    ) -> None:
        if grad_out[0] is not None:
            gradients.append(grad_out[0])

    h_fwd = model.res3.register_forward_hook(_fwd_hook)
    h_bwd = model.res3.register_full_backward_hook(_bwd_hook)

    try:
        with torch.enable_grad():
            x = inputs.detach().clone().requires_grad_(True)
            out = model(x)
            logits = out.logits
            if target_classes is None:
                target_idx = logits.argmax(dim=-1)
            else:
                target_idx = target_classes.detach().clone()
            scores = logits.gather(dim=1, index=target_idx.unsqueeze(1)).sum()
            model.zero_grad(set_to_none=True)
            scores.backward()

        act = activations[0].detach()  # [B, 256, 8, 8]
        grad = gradients[0].detach()  # [B, 256, 8, 8]
        weights = grad.mean(dim=(2, 3), keepdim=True)  # [B, 256, 1, 1]
        cam = nnf.relu((weights * act).sum(dim=1, keepdim=True))  # [B, 1, 8, 8]
        cam_up = nnf.interpolate(cam, size=inputs.shape[2:], mode="bilinear", align_corners=False)
        cam_2d = cam_up.squeeze(1)

        # Normalise each map independently to [0, 1]
        b = cam_2d.shape[0]
        flat = cam_2d.view(b, -1)
        max_vals = flat.max(dim=1, keepdim=True).values.clamp(min=1e-8)
        cam_norm = (flat / max_vals).view_as(cam_2d)

        peaks: list[tuple[int, int]] = []
        w = inputs.shape[3]
        for idx in range(b):
            peak_flat = int(cam_norm[idx].argmax().item())
            peaks.append((peak_flat // w, peak_flat % w))

        return cam_norm.detach(), peaks
    finally:
        h_fwd.remove()
        h_bwd.remove()
        model.zero_grad(set_to_none=True)
        if was_training:
            model.train()


def gradcam_localisation_rate(
    heatmaps: torch.Tensor,
    fail_masks: torch.Tensor,
    *,
    radius: int = 4,
) -> float:
    """Share of maps whose Grad-CAM peak falls within one 8x8 block radius of a failing die."""
    hits = 0
    total = 0
    h, w = heatmaps.shape[1], heatmaps.shape[2]
    for i in range(heatmaps.shape[0]):
        fails = fail_masks[i] > 0.5
        if not bool(fails.any()):
            continue
        total += 1
        peak_flat = int(heatmaps[i].argmax().item())
        r, c = peak_flat // w, peak_flat % w
        r0, r1 = max(0, r - radius), min(h, r + radius + 1)
        c0, c1 = max(0, c - radius), min(w, c + radius + 1)
        if bool(fails[r0:r1, c0:c1].any()):
            hits += 1
    return hits / total if total > 0 else 0.0
