"""WaferNetHybrid multi-head vision + autoencoder + sensor-fusion network."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn

from waferguard.core.decorators import timed
from waferguard.data.wafer_maps import KNOWN_CLASSES
from waferguard.domain.descriptors import NoveltyVerdict, VisionSignature
from waferguard.features.polar import extract_polar_features
from waferguard.models.blocks import ResidualBlock, SpatialAttention
from waferguard.models.losses import per_sample_masked_recon_mse

if TYPE_CHECKING:
    from waferguard.models.novelty import NoveltyCalibrator


@dataclass(slots=True)
class WaferNetOutput:
    """Forward-pass outputs from WaferNetHybrid."""

    logits: torch.Tensor
    recon: torch.Tensor
    severity: torch.Tensor
    embedding: torch.Tensor
    last_feat_map: torch.Tensor


class WaferNetHybrid(nn.Module):
    """Residual CNN + SpatialAttention + 3 heads (Focal classifier, ConvTranspose decoder, fusion).

    Matches Section 5.2 exact layer sizing:
      stem Conv2d:      3 -> 32   (64 -> 64)
      ResidualBlock 1: 32 -> 64   (64 -> 32)
      ResidualBlock 2: 64 -> 128  (32 -> 16)
      SpatialAttention:128 -> 128 (16 -> 16)
      ResidualBlock 3: 128 -> 256 (16 -> 8)
      decoder x3:      256 -> 128 -> 64 -> 2 (8 -> 16 -> 32 -> 64)
    """

    def __init__(
        self,
        *,
        in_channels: int = 3,
        num_classes: int = len(KNOWN_CLASSES),
        sensor_dim: int = 48,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.res1 = ResidualBlock(32, 64, stride=2)
        self.res2 = ResidualBlock(64, 128, stride=2)
        self.attention: nn.Module = (
            SpatialAttention(kernel_size=7) if use_attention else nn.Identity()
        )
        self.res3 = ResidualBlock(128, 256, stride=2)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 2, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

        self.fusion = nn.Sequential(
            nn.Linear(256 + sensor_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

    def encode_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (last_feat_map [B, 256, 8, 8], embedding z [B, 256])."""
        h = self.stem(x)
        h = self.res1(h)
        h = self.res2(h)
        h = self.attention(h)
        feat_map = self.res3(h)
        z = self.pool(feat_map).flatten(1)
        return feat_map, z

    def forward(
        self,
        x: torch.Tensor,
        sensors: torch.Tensor | None = None,
    ) -> WaferNetOutput:
        feat_map, z = self.encode_features(x)
        logits = self.classifier(z)
        recon = self.decoder(feat_map)
        if sensors is None:
            sensors = torch.zeros((x.shape[0], 48), dtype=x.dtype, device=x.device)
        severity = self.fusion(torch.cat([z, sensors], dim=1)).squeeze(-1)
        return WaferNetOutput(
            logits=logits,
            recon=recon,
            severity=severity,
            embedding=z,
            last_feat_map=feat_map,
        )


class WaferVisionEngine:
    """Inference wrapper satisfying VisionModel protocol with < 30 ms CPU budget."""

    def __init__(
        self,
        model: WaferNetHybrid,
        *,
        device: str = "cpu",
        novelty_threshold: float = 0.9,
        model_version: str = "v1",
        calibrator: NoveltyCalibrator | None = None,
    ) -> None:
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.novelty_threshold = (
            calibrator.operating_threshold_ if calibrator is not None else novelty_threshold
        )
        self.model_version = model_version
        self.calibrator = calibrator

    @timed(budget_ms=30.0)
    def analyze(self, batch: torch.Tensor) -> list[VisionSignature]:
        """Score [B, 3, 64, 64] tensor under torch.inference_mode()."""
        from waferguard.models.gradcam import compute_gradcam

        x = batch.to(self.device)
        with torch.inference_mode():
            out = self.model(x)
            probs = torch.softmax(out.logits, dim=-1)
            pred_indices = probs.argmax(dim=-1)
            inside = (x[:, 2] > 0) | ((x[:, 0] + x[:, 1]) > 0)
            recon_mse = per_sample_masked_recon_mse(out.recon, x[:, :2], inside)

        _heatmaps, peaks = compute_gradcam(self.model, x, target_classes=pred_indices)

        uint8_maps = np.zeros((batch.shape[0], 3, batch.shape[2], batch.shape[3]), dtype=np.uint8)
        uint8_maps[:, 0] = (batch[:, 0].cpu().numpy() > 0.5).astype(np.uint8)
        uint8_maps[:, 1] = (batch[:, 1].cpu().numpy() > 0.5).astype(np.uint8)
        polar_df = extract_polar_features(uint8_maps)
        rad_cols = [f"radial_bin_{k}" for k in range(10)]
        rad_arr = polar_df[rad_cols].to_numpy(dtype=np.float64)
        edge_arr = polar_df["edge_ratio"].to_numpy(dtype=np.float64)
        lin_arr = polar_df["lineness"].to_numpy(dtype=np.float64)

        results: list[VisionSignature] = []
        probs_np = probs.cpu().numpy()
        mse_np = recon_mse.cpu().numpy().astype(np.float64)
        emb_np = out.embedding.cpu().numpy().astype(np.float64)
        sev_np = out.severity.cpu().numpy()

        if self.calibrator is not None:
            mahal_np = self.calibrator.mahalanobis_distance(emb_np)
            score_np = self.calibrator.score(emb_np, mse_np)
        else:
            mahal_np = np.zeros(len(mse_np), dtype=np.float64)
            score_np = np.minimum(1.0, mse_np * 5.0)

        for i in range(batch.shape[0]):
            cls_idx = int(pred_indices[i].item())
            cls_name = KNOWN_CLASSES[cls_idx]
            cls_probs = {
                name: round(float(probs_np[i, j]), 4) for j, name in enumerate(KNOWN_CLASSES)
            }
            mse_val = float(mse_np[i])
            mahal_val = float(mahal_np[i])
            novelty_score = float(score_np[i])
            verdict = NoveltyVerdict(
                recon_mse=round(mse_val, 5),
                mahalanobis=round(mahal_val, 4),
                score=round(novelty_score, 4),
                is_novel=novelty_score >= self.novelty_threshold,
            )
            radial_profile = tuple(round(float(v), 4) for v in rad_arr[i])
            results.append(
                VisionSignature(
                    wafer_id=f"WAFER-{i:04d}",
                    predicted_class=cls_name,
                    class_probs=cls_probs,
                    novelty=verdict,
                    radial_profile=radial_profile,
                    edge_ratio=round(float(edge_arr[i]), 4),
                    lineness=round(float(lin_arr[i]), 4),
                    gradcam_peak=peaks[i],
                    severity_yield_loss_pct=round(float(max(0.0, sev_np[i])), 2),
                )
            )
        return results
