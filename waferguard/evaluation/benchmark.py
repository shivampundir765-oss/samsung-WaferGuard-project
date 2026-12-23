"""Benchmark runner generating SLA measurements and matplotlib figures in reports/figures/."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import psutil
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve
from torch.utils.data import DataLoader

from waferguard.core.concurrency import extract_memmap_parallel
from waferguard.data.wafer_maps import KNOWN_CLASSES, iter_wafer_batches
from waferguard.features.cohort import ParquetTelemetryStore
from waferguard.features.polar import extract_polar_features
from waferguard.models.dataset import MemmapWaferDataset
from waferguard.models.gradcam import compute_gradcam
from waferguard.models.losses import per_sample_masked_recon_mse
from waferguard.models.network import WaferNetHybrid, WaferVisionEngine
from waferguard.models.novelty import NoveltyCalibrator
from waferguard.models.registry import load_model_artifact
from waferguard.rag.index import HybridSOPIndex
from waferguard.rag.retriever import HybridSOPRetriever


def _percentile_ms(samples_ms: list[float]) -> dict[str, float]:
    return {
        "p50_ms": round(float(np.percentile(samples_ms, 50)), 2),
        "p95_ms": round(float(np.percentile(samples_ms, 95)), 2),
    }


def generate_figures(
    *,
    processed_dir: Path,
    model_dir: Path | None,
    figures_dir: Path,
) -> list[str]:
    """Generate Week 1-2 diagnostic figures (radial profiles & Grad-CAM grid)."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    index_df = pd.read_parquet(processed_dir / "wafer_maps_index.parquet")
    mm = np.lib.format.open_memmap(processed_dir / "wafer_maps.npy", mode="r")
    polar_df = extract_polar_features(np.asarray(mm))
    polar_df["failure_type"] = index_df["failure_type"].astype(str).to_numpy()

    # 1. Radial density profiles by defect class
    rad_cols = [f"radial_bin_{k}" for k in range(10)]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for cls_name in ("Center", "Donut", "Edge-Ring", "Scratch", "none"):
        sub = polar_df[polar_df["failure_type"] == cls_name]
        if len(sub) > 0:
            ax.plot(range(1, 11), sub[rad_cols].mean().to_numpy(), marker="o", label=cls_name)
    ax.set_xlabel("Radial Ring k (1=centre, 10=edge)")
    ax.set_ylabel("Normalised Failing-Die Density D(k)")
    ax.set_title("Polar Radial Profiles by Wafer Defect Signature")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    rad_path = figures_dir / "radial_profiles.png"
    fig.savefig(rad_path, dpi=150)
    plt.close(fig)
    generated.append(str(rad_path))

    # 2. Grad-CAM overlay grid (2 samples across key classes)
    if model_dir is not None and (model_dir / "weights.pt").exists():
        model, _, _ = load_model_artifact(model_dir, device="cpu")
    else:
        model = WaferNetHybrid().eval()

    sample_classes = ["Center", "Donut", "Edge-Ring", "Scratch"]
    fig, axes = plt.subplots(2, len(sample_classes), figsize=(11, 5.5))
    for col_idx, cls_name in enumerate(sample_classes):
        sub_rows = index_df.loc[index_df["failure_type"].astype(str) == cls_name, "row"].tolist()
        if not sub_rows:
            continue
        raw = np.asarray(mm[sub_rows[0]], dtype=np.float32)
        raw[2] /= 255.0
        x_t = torch.from_numpy(raw).unsqueeze(0)
        heatmaps, _ = compute_gradcam(model, x_t)
        wafer_img = raw[0] * 0.4 + raw[1] * 1.0
        axes[0, col_idx].imshow(wafer_img, cmap="viridis")
        axes[0, col_idx].set_title(f"{cls_name} (Map)")
        axes[0, col_idx].axis("off")

        axes[1, col_idx].imshow(wafer_img, cmap="gray")
        axes[1, col_idx].imshow(heatmaps[0].numpy(), cmap="jet", alpha=0.55)
        axes[1, col_idx].set_title(f"{cls_name} (Grad-CAM)")
        axes[1, col_idx].axis("off")

    fig.suptitle("WaferNet-Hybrid Grad-CAM Localisation Examples")
    fig.tight_layout()
    cam_path = figures_dir / "gradcam_grid.png"
    fig.savefig(cam_path, dpi=150)
    plt.close(fig)
    generated.append(str(cam_path))

    # 3. Confusion matrix on test split
    test_df = index_df[index_df["split"] == "test"].reset_index(drop=True)
    if len(test_df) == 0:
        test_df = index_df.iloc[: min(64, len(index_df))].reset_index(drop=True)
    test_ds = MemmapWaferDataset(processed_dir / "wafer_maps.npy", test_df)
    preds_all: list[int] = []
    targets_all: list[int] = []
    test_emb_list: list[np.ndarray] = []
    test_mse_list: list[np.ndarray] = []
    with torch.inference_mode():
        for bx, by, _, bs in DataLoader(test_ds, batch_size=64, shuffle=False):
            out = model(bx, bs)
            inside = (bx[:, 2] > 0) | ((bx[:, 0] + bx[:, 1]) > 0)
            mse = per_sample_masked_recon_mse(out.recon, bx[:, :2], inside)
            preds_all.extend(out.logits.argmax(dim=-1).tolist())
            targets_all.extend(by.tolist())
            test_emb_list.append(out.embedding.numpy().astype(np.float64))
            test_mse_list.append(mse.numpy().astype(np.float64))

    cm = confusion_matrix(targets_all, preds_all, labels=list(range(len(KNOWN_CLASSES))))
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(KNOWN_CLASSES)), labels=KNOWN_CLASSES, rotation=35, ha="right")
    ax.set_yticks(range(len(KNOWN_CLASSES)), labels=KNOWN_CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("WaferNet-Hybrid Confusion Matrix (Test Split)")
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            ax.text(c, r, str(cm[r, c]), ha="center", va="center", color="black", fontsize=8)
    fig.tight_layout()
    cm_path = figures_dir / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    generated.append(str(cm_path))

    # 4. Zero-day novelty ROC curve
    zd_df = index_df[index_df["split"] == "zero_day"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    if len(zd_df) > 0 and len(test_emb_list) > 0:
        zd_ds = MemmapWaferDataset(processed_dir / "wafer_maps.npy", zd_df)
        zd_emb_list: list[np.ndarray] = []
        zd_mse_list: list[np.ndarray] = []
        with torch.inference_mode():
            for bx, _, _, bs in DataLoader(zd_ds, batch_size=64, shuffle=False):
                out = model(bx, bs)
                inside = (bx[:, 2] > 0) | ((bx[:, 0] + bx[:, 1]) > 0)
                mse = per_sample_masked_recon_mse(out.recon, bx[:, :2], inside)
                zd_emb_list.append(out.embedding.numpy().astype(np.float64))
                zd_mse_list.append(mse.numpy().astype(np.float64))

        test_emb = np.vstack(test_emb_list)
        test_mse = np.concatenate(test_mse_list)
        zd_emb = np.vstack(zd_emb_list)
        zd_mse = np.concatenate(zd_mse_list)
        cal = NoveltyCalibrator().fit(test_emb, test_mse, fdr_q=0.05)
        y_nov = np.concatenate([np.zeros(len(test_mse)), np.ones(len(zd_mse))])
        s_nov = np.concatenate([cal.score(test_emb, test_mse), cal.score(zd_emb, zd_mse)])
        fpr, tpr, _ = roc_curve(y_nov, s_nov)
        ax.plot(fpr, tpr, lw=2, label="Fused MSE + Mahalanobis")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Zero-Day Novelty Detection ROC")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    roc_path = figures_dir / "roc_novelty.png"
    fig.savefig(roc_path, dpi=150)
    plt.close(fig)
    generated.append(str(roc_path))
    return generated


async def run_perf_benchmarks(
    *,
    processed_dir: Path,
    artifacts_dir: Path,
) -> dict[str, Any]:
    """Measure SLAs: vision single/batch, cohort query, RAG search, ProcessPool & peak RSS."""
    index_df = pd.read_parquet(processed_dir / "wafer_maps_index.parquet")
    lots_df = pd.read_parquet(processed_dir / "wafer_lots.parquet")
    routing_df = pd.read_parquet(processed_dir / "tool_routing_steps.parquet")
    telem_df = pd.read_parquet(processed_dir / "chamber_telemetry")
    pm_df = pd.read_parquet(processed_dir / "pm_maintenance_logs.parquet")
    memmap_path = processed_dir / "wafer_maps.npy"

    models_root = artifacts_dir / "models"
    ver_dirs = (
        sorted([d for d in models_root.iterdir() if d.is_dir()]) if models_root.exists() else []
    )
    if ver_dirs:
        model, _, _ = load_model_artifact(ver_dirs[-1], device="cpu")
    else:
        model = WaferNetHybrid().eval()

    # Vision single wafer (CPU)
    engine = WaferVisionEngine(model, device="cpu")
    x1 = torch.rand(1, 3, 64, 64)
    engine.analyze(x1)  # warmup
    single_ms: list[float] = []
    for _ in range(15):
        t0 = time.perf_counter()
        engine.analyze(x1)
        single_ms.append((time.perf_counter() - t0) * 1000.0)

    # Batch 256 scoring under torch.inference_mode()
    x256 = torch.rand(256, 3, 64, 64)
    t0 = time.perf_counter()
    with torch.inference_mode():
        model(x256)
    batch_256_s = round(time.perf_counter() - t0, 4)

    # Cohort query SLA
    store = ParquetTelemetryStore(lots_df, routing_df, telem_df, pm_df)
    sample_step = routing_df.iloc[0]
    cohort_ms: list[float] = []
    for _ in range(10):
        t0 = time.perf_counter()
        await store.cohort(
            str(sample_step["chamber_id"]),
            pd.Timestamp(str(sample_step["track_out_ts"])).floor("us").to_pydatetime(),
            timedelta(hours=4),
        )
        cohort_ms.append((time.perf_counter() - t0) * 1000.0)

    # RAG search SLA
    rag_idx = HybridSOPIndex.load(artifacts_dir / "index")
    retriever = HybridSOPRetriever(rag_idx)
    rag_ms: list[float] = []
    for _ in range(10):
        t0 = time.perf_counter()
        retriever.retrieve("Edge-Ring etch RF instability", module="ETCH", k=4)
        rag_ms.append((time.perf_counter() - t0) * 1000.0)

    # Polar single-process vs ProcessPool speed-up
    mm = np.lib.format.open_memmap(memmap_path, mode="r")
    t0 = time.perf_counter()
    _ = extract_polar_features(np.asarray(mm))
    polar_single_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = extract_memmap_parallel(
        memmap_path, n_rows=len(index_df), extractor_fn=extract_polar_features, chunk=256
    )
    polar_pool_s = time.perf_counter() - t0

    # Peak & delta RSS during memmap batch streaming
    proc = psutil.Process()
    rss_before_mb = proc.memory_info().rss / (1024 * 1024)
    peak_rss_mb = rss_before_mb
    for _bx, _lbl, _wid in iter_wafer_batches(memmap_path, index_df, batch_size=256):
        rss_mb = proc.memory_info().rss / (1024 * 1024)
        peak_rss_mb = max(peak_rss_mb, rss_mb)
    streaming_delta_rss_mb = max(0.0, peak_rss_mb - rss_before_mb)

    return {
        "vision_single_cpu": _percentile_ms(single_ms),
        "vision_batch_256_s": batch_256_s,
        "cohort_query": _percentile_ms(cohort_ms),
        "rag_search": _percentile_ms(rag_ms),
        "polar_single_s": round(polar_single_s, 3),
        "polar_pool_s": round(polar_pool_s, 3),
        "peak_rss_mb": round(peak_rss_mb, 1),
        "streaming_delta_rss_mb": round(streaming_delta_rss_mb, 1),
    }


if __name__ == "__main__":
    from waferguard.config import Settings

    cfg = Settings()
    p_dir = cfg.resolve_path(cfg.processed_dir)
    a_dir = cfg.resolve_path(cfg.artifacts_dir)
    models_root = a_dir / "models"
    ver_dirs = (
        sorted([d for d in models_root.iterdir() if d.is_dir()]) if models_root.exists() else []
    )
    figs = generate_figures(
        processed_dir=p_dir,
        model_dir=ver_dirs[-1] if ver_dirs else None,
        figures_dir=cfg.resolve_path(Path("reports/figures")),
    )
    perf = asyncio.run(run_perf_benchmarks(processed_dir=p_dir, artifacts_dir=a_dir))
    print(json.dumps({"figures": figs, "perf": perf}, indent=2))
