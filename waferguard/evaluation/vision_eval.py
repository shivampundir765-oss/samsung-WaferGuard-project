"""Vision & SLA evaluation runner for WaferNetHybrid."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, recall_score
from torch.utils.data import DataLoader

from waferguard.data.wafer_maps import KNOWN_CLASSES
from waferguard.models.dataset import CLASS_TO_IDX, MemmapWaferDataset
from waferguard.models.gradcam import compute_gradcam, gradcam_localisation_rate
from waferguard.models.losses import cost_weighted_recall
from waferguard.models.network import WaferNetHybrid, WaferVisionEngine
from waferguard.models.registry import load_model_artifact


def evaluate_vision(
    *,
    memmap_path: Path,
    index_df: pd.DataFrame,
    model_dir: Path | None = None,
    sensor_summary_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Evaluate Macro-F1, Scratch/Donut recall, CWR, Grad-CAM localisation & CPU SLAs."""
    if model_dir is not None and (model_dir / "weights.pt").exists():
        model, _, _ = load_model_artifact(model_dir, device="cpu")
    else:
        model = WaferNetHybrid().eval()

    test_idx = index_df[index_df["split"] == "test"].reset_index(drop=True)
    if len(test_idx) == 0:
        test_idx = index_df.iloc[: min(64, len(index_df))].reset_index(drop=True)

    ds = MemmapWaferDataset(memmap_path, test_idx, sensor_summary_df, augment=False)
    loader = DataLoader(ds, batch_size=64, shuffle=False)

    preds_all: list[int] = []
    targets_all: list[int] = []
    sev_errs: list[float] = []
    loc_rates: list[float] = []

    with torch.inference_mode():
        for x, y, sev, sensors in loader:
            out = model(x, sensors)
            preds_all.extend(out.logits.argmax(dim=-1).tolist())
            targets_all.extend(y.tolist())
            sev_errs.extend(torch.abs(out.severity - sev.float()).tolist())

    # Grad-CAM check on up to 100 maps
    cam_subset = min(len(ds), 100)
    if cam_subset > 0:
        cam_x = torch.stack([ds[i][0] for i in range(cam_subset)], dim=0)
        heatmaps, _ = compute_gradcam(model, cam_x)
        loc_rates.append(gradcam_localisation_rate(heatmaps, cam_x[:, 1]))

    # CPU SLA timing: single wafer (warmed up) and 256 batch
    engine = WaferVisionEngine(model, device="cpu")
    single_x = torch.rand(1, 3, 64, 64)
    engine.analyze(single_x)
    single_times_ms: list[float] = []
    for _ in range(10):
        t0 = time.perf_counter()
        engine.analyze(single_x)
        single_times_ms.append((time.perf_counter() - t0) * 1000.0)

    batch_x = torch.rand(256, 3, 64, 64)
    t0 = time.perf_counter()
    with torch.inference_mode():
        model(batch_x)
    batch_256_s = time.perf_counter() - t0

    recalls = recall_score(
        targets_all,
        preds_all,
        labels=list(range(len(KNOWN_CLASSES))),
        average=None,
        zero_division=0,
    )
    return {
        "n_test": len(test_idx),
        "macro_f1": round(
            float(f1_score(targets_all, preds_all, average="macro", zero_division=0)), 4
        ),
        "cwr": round(cost_weighted_recall(targets_all, preds_all), 4),
        "scratch_recall": round(float(recalls[CLASS_TO_IDX["Scratch"]]), 4),
        "donut_recall": round(float(recalls[CLASS_TO_IDX["Donut"]]), 4),
        "severity_mae": round(float(np.mean(sev_errs)) if sev_errs else 0.0, 4),
        "gradcam_localisation": round(float(np.mean(loc_rates)) if loc_rates else 0.0, 4),
        "single_wafer_p95_ms": round(float(np.percentile(single_times_ms, 95)), 2),
        "batch_256_s": round(batch_256_s, 3),
    }


if __name__ == "__main__":
    from waferguard.config import Settings

    cfg = Settings()
    p_dir = cfg.resolve_path(cfg.processed_dir)
    a_dir = cfg.resolve_path(cfg.artifacts_dir) / "models"
    ver_dirs = sorted([d for d in a_dir.iterdir() if d.is_dir()]) if a_dir.exists() else []
    sensor_path = p_dir / "wafer_sensor_summary.parquet"
    res = evaluate_vision(
        memmap_path=p_dir / "wafer_maps.npy",
        index_df=pd.read_parquet(p_dir / "wafer_maps_index.parquet"),
        model_dir=ver_dirs[-1] if ver_dirs else None,
        sensor_summary_df=pd.read_parquet(sensor_path) if sensor_path.exists() else None,
    )
    print(json.dumps(res, indent=2))
