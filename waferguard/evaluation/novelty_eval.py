"""Novelty detection evaluation comparing k-sigma, percentile, and BH-FDR Mahalanobis."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from waferguard.models.dataset import MemmapWaferDataset
from waferguard.models.losses import per_sample_masked_recon_mse
from waferguard.models.network import WaferNetHybrid
from waferguard.models.novelty import NoveltyCalibrator
from waferguard.models.registry import load_model_artifact


@torch.no_grad()
def _extract_emb_mse(
    model: WaferNetHybrid,
    loader: DataLoader[tuple[torch.Tensor, int, float, torch.Tensor]],
) -> tuple[np.ndarray, np.ndarray]:
    embs: list[np.ndarray] = []
    mses: list[np.ndarray] = []
    for x, _, _, sensors in loader:
        out = model(x, sensors)
        inside = (x[:, 2] > 0) | ((x[:, 0] + x[:, 1]) > 0)
        mse = per_sample_masked_recon_mse(out.recon, x[:, :2], inside)
        embs.append(out.embedding.numpy().astype(np.float64))
        mses.append(mse.numpy().astype(np.float64))
    if not embs:
        return np.empty((0, 256), dtype=np.float64), np.array([], dtype=np.float64)
    return np.vstack(embs), np.concatenate(mses)


def evaluate_novelty(
    *,
    memmap_path: Path,
    index_df: pd.DataFrame,
    model_dir: Path | None = None,
) -> dict[str, Any]:
    """Compare k-sigma, percentile, and fused BH-FDR novelty thresholding."""
    if model_dir is not None and (model_dir / "weights.pt").exists():
        model, calibrator, _ = load_model_artifact(model_dir, device="cpu")
    else:
        model = WaferNetHybrid().eval()
        val_df = index_df[index_df["split"] == "val"].reset_index(drop=True)
        val_ds = MemmapWaferDataset(memmap_path, val_df)
        val_emb, val_mse = _extract_emb_mse(model, DataLoader(val_ds, batch_size=64))
        calibrator = NoveltyCalibrator().fit(val_emb, val_mse, fdr_q=0.05)

    test_df = index_df[index_df["split"] == "test"].reset_index(drop=True)
    zd_df = index_df[index_df["split"] == "zero_day"].reset_index(drop=True)
    test_emb, test_mse = _extract_emb_mse(
        model, DataLoader(MemmapWaferDataset(memmap_path, test_df), batch_size=64)
    )
    zd_emb, zd_mse = _extract_emb_mse(
        model, DataLoader(MemmapWaferDataset(memmap_path, zd_df), batch_size=64)
    )
    if len(test_emb) == 0 or len(zd_emb) == 0:
        return {"comparisons": []}

    known_scores = calibrator.score(test_emb, test_mse)
    zd_scores = calibrator.score(zd_emb, zd_mse)
    comps = calibrator.compare_thresholds(known_scores, test_mse, zd_scores, zd_mse)
    return {"comparisons": [asdict(c) for c in comps]}


if __name__ == "__main__":
    from waferguard.config import Settings

    cfg = Settings()
    p_dir = cfg.resolve_path(cfg.processed_dir)
    a_dir = cfg.resolve_path(cfg.artifacts_dir) / "models"
    ver_dirs = sorted([d for d in a_dir.iterdir() if d.is_dir()]) if a_dir.exists() else []
    res = evaluate_novelty(
        memmap_path=p_dir / "wafer_maps.npy",
        index_df=pd.read_parquet(p_dir / "wafer_maps_index.parquet"),
        model_dir=ver_dirs[-1] if ver_dirs else None,
    )
    print(json.dumps(res, indent=2))
