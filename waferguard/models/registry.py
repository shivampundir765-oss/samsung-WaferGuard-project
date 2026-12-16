"""Versioned model registry under artifacts/models/v{n}/ + thresholds.yaml."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from waferguard.models.network import WaferNetHybrid
from waferguard.models.novelty import NoveltyCalibrator


def save_model_artifact(
    artifacts_dir: Path,
    *,
    version: str,
    model: WaferNetHybrid,
    calibrator: NoveltyCalibrator,
    metrics: dict[str, Any],
) -> Path:
    """Persist weights, novelty calibrator arrays, and metrics for a model version."""
    model_dir = artifacts_dir / "models" / version
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_dir / "weights.pt")

    np.savez(
        model_dir / "novelty_state.npz",
        mu=calibrator.mu_ if calibrator.mu_ is not None else np.array([]),
        inv_cov=calibrator.inv_cov_ if calibrator.inv_cov_ is not None else np.array([]),
        val_mse=calibrator.val_mse_ if calibrator.val_mse_ is not None else np.array([]),
        val_mahal=calibrator.val_mahal_ if calibrator.val_mahal_ is not None else np.array([]),
        val_scores=calibrator.val_scores_ if calibrator.val_scores_ is not None else np.array([]),
        operating_threshold=np.array([calibrator.operating_threshold_]),
    )
    with (model_dir / "metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(
            metrics, fh, indent=2, default=lambda o: asdict(o) if hasattr(o, "__dict__") else str(o)
        )

    thr_dir = artifacts_dir / "thresholds"
    thr_dir.mkdir(parents=True, exist_ok=True)
    with (thr_dir / f"{version}_thresholds.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(
            {
                "version": version,
                "operating_threshold": float(calibrator.operating_threshold_),
                "shrinkage_lambda": float(calibrator.shrinkage_lambda),
            },
            fh,
            sort_keys=False,
        )
    return model_dir


def load_model_artifact(
    model_dir: Path,
    *,
    device: str = "cpu",
    use_attention: bool = True,
) -> tuple[WaferNetHybrid, NoveltyCalibrator, dict[str, Any]]:
    """Load registered WaferNetHybrid weights, NoveltyCalibrator, and metadata."""
    model = WaferNetHybrid(use_attention=use_attention).to(device)
    state_dict = torch.load(model_dir / "weights.pt", map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    npz = np.load(model_dir / "novelty_state.npz")
    calibrator = NoveltyCalibrator()
    calibrator.mu_ = npz["mu"] if npz["mu"].size > 0 else None
    calibrator.inv_cov_ = npz["inv_cov"] if npz["inv_cov"].size > 0 else None
    calibrator.val_mse_ = npz["val_mse"] if npz["val_mse"].size > 0 else None
    calibrator.val_mahal_ = npz["val_mahal"] if npz["val_mahal"].size > 0 else None
    calibrator.val_scores_ = npz["val_scores"] if npz["val_scores"].size > 0 else None
    calibrator.operating_threshold_ = float(npz["operating_threshold"][0])

    with (model_dir / "metadata.json").open("r", encoding="utf-8") as fh:
        metrics: dict[str, Any] = json.load(fh)
    return model, calibrator, metrics
