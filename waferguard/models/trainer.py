"""Training pipeline, LightGBM polar baseline, and evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader

from waferguard.data.wafer_maps import KNOWN_CLASSES
from waferguard.models.dataset import (
    CLASS_TO_IDX,
    MemmapWaferDataset,
    make_class_balanced_sampler,
)
from waferguard.models.losses import (
    FocalLoss,
    compute_inverse_sqrt_alpha,
    cost_weighted_recall,
    joint_wafer_loss,
    per_sample_masked_recon_mse,
)
from waferguard.models.network import WaferNetHybrid
from waferguard.models.novelty import NoveltyCalibrator
from waferguard.models.registry import save_model_artifact


@dataclass(slots=True, frozen=True)
class TrainSummary:
    """Summary metrics from training WaferNetHybrid."""

    best_val_macro_f1: float
    best_val_cwr: float
    test_macro_f1: float
    scratch_recall: float
    donut_recall: float
    zero_day_auroc: float
    false_alarm_rate: float
    severity_mae: float


def train_polar_baseline(
    polar_df: pd.DataFrame,
    index_df: pd.DataFrame,
) -> dict[str, float]:
    """Train LightGBM baseline on polar features using train/val splits."""
    merged = index_df[["row", "failure_type", "split"]].merge(polar_df, on="row", how="inner")
    feat_cols = [c for c in polar_df.columns if c not in {"row", "wafer_id"}]
    train_df = merged[merged["split"] == "train"]
    test_df = merged[merged["split"] == "test"]
    if len(train_df) == 0 or len(test_df) == 0:
        return {"baseline_macro_f1": 0.0, "baseline_cwr": 0.0}

    y_train = train_df["failure_type"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    y_test = test_df["failure_type"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)

    clf = lgb.LGBMClassifier(
        n_estimators=120,
        learning_rate=0.05,
        random_state=2026,
        class_weight="balanced",
        verbose=-1,
    )
    clf.fit(train_df[feat_cols].to_numpy(dtype=np.float32), y_train)
    preds = np.asarray(clf.predict(test_df[feat_cols].to_numpy(dtype=np.float32)), dtype=np.int64)

    macro_f1 = float(f1_score(y_test, preds, average="macro", zero_division=0))
    cwr = cost_weighted_recall(y_test, preds)
    return {"baseline_macro_f1": macro_f1, "baseline_cwr": cwr}


@torch.no_grad()
def _collect_predictions(
    model: WaferNetHybrid,
    loader: DataLoader[tuple[torch.Tensor, int, float, torch.Tensor]],
    device: torch.device,
) -> dict[str, npt.NDArray[Any]]:
    model.eval()
    all_preds: list[npt.NDArray[np.int64]] = []
    all_targets: list[npt.NDArray[np.int64]] = []
    all_emb: list[npt.NDArray[np.float64]] = []
    all_mse: list[npt.NDArray[np.float64]] = []
    all_sev_pred: list[npt.NDArray[np.float64]] = []
    all_sev_true: list[npt.NDArray[np.float64]] = []

    for x, y, sev, sensors in loader:
        x_dev = x.to(device)
        sensors_dev = sensors.to(device)
        out = model(x_dev, sensors_dev)
        inside = (x_dev[:, 2] > 0) | ((x_dev[:, 0] + x_dev[:, 1]) > 0)
        mse = per_sample_masked_recon_mse(out.recon, x_dev[:, :2], inside)

        all_preds.append(out.logits.argmax(dim=-1).cpu().numpy())
        all_targets.append(y.numpy())
        all_emb.append(out.embedding.cpu().numpy().astype(np.float64))
        all_mse.append(mse.cpu().numpy().astype(np.float64))
        all_sev_pred.append(out.severity.cpu().numpy().astype(np.float64))
        all_sev_true.append(sev.numpy().astype(np.float64))

    return {
        "preds": np.concatenate(all_preds) if all_preds else np.array([], dtype=np.int64),
        "targets": np.concatenate(all_targets) if all_targets else np.array([], dtype=np.int64),
        "emb": np.vstack(all_emb) if all_emb else np.empty((0, 256), dtype=np.float64),
        "mse": np.concatenate(all_mse) if all_mse else np.array([], dtype=np.float64),
        "sev_pred": np.concatenate(all_sev_pred)
        if all_sev_pred
        else np.array([], dtype=np.float64),
        "sev_true": np.concatenate(all_sev_true)
        if all_sev_true
        else np.array([], dtype=np.float64),
    }


def train_wafernet(
    *,
    memmap_path: Path,
    index_df: pd.DataFrame,
    sensor_summary_df: pd.DataFrame | None = None,
    artifacts_dir: Path | None = None,
    version: str = "v1",
    epochs: int = 10,
    batch_size: int = 64,
    lr: float = 1e-3,
    gamma: float = 2.0,
    lambda_r: float = 1.0,
    lambda_s: float = 0.25,
    use_attention: bool = True,
    augment: bool = True,
    seed: int = 2026,
    device_str: str | None = None,
) -> tuple[WaferNetHybrid, NoveltyCalibrator, TrainSummary]:
    """Train WaferNetHybrid with CosineAnnealingLR, early stopping, and novelty calibration."""
    torch.manual_seed(seed)
    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))

    train_idx = index_df[index_df["split"] == "train"].reset_index(drop=True)
    val_idx = index_df[index_df["split"] == "val"].reset_index(drop=True)
    test_idx = index_df[index_df["split"] == "test"].reset_index(drop=True)
    zd_idx = index_df[index_df["split"] == "zero_day"].reset_index(drop=True)

    train_ds = MemmapWaferDataset(
        memmap_path, train_idx, sensor_summary_df, augment=augment, seed=seed
    )
    val_ds = MemmapWaferDataset(memmap_path, val_idx, sensor_summary_df, augment=False)
    test_ds = MemmapWaferDataset(memmap_path, test_idx, sensor_summary_df, augment=False)
    zd_ds = MemmapWaferDataset(memmap_path, zd_idx, sensor_summary_df, augment=False)

    sampler = make_class_balanced_sampler(train_ds.labels)
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    zd_loader = DataLoader(zd_ds, batch_size=batch_size, shuffle=False)

    counts = np.bincount(
        [lbl for lbl in train_ds.labels if lbl >= 0],
        minlength=len(KNOWN_CLASSES),
    )
    alpha = compute_inverse_sqrt_alpha(counts)
    focal_fn = FocalLoss(alpha=alpha, gamma=gamma).to(device)

    model = WaferNetHybrid(use_attention=use_attention).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    best_score = (-1.0, -1.0)
    best_state: dict[str, torch.Tensor] | None = None

    for _epoch in range(epochs):
        model.train()
        for x, y, sev, sensors in train_loader:
            x_dev = x.to(device)
            y_dev = y.to(device, dtype=torch.long)
            sev_dev = sev.to(device, dtype=torch.float32)
            sensors_dev = sensors.to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(x_dev, sensors_dev)
            inside = (x_dev[:, 2] > 0) | ((x_dev[:, 0] + x_dev[:, 1]) > 0)
            loss, _ = joint_wafer_loss(
                logits=out.logits,
                targets=y_dev,
                recon=out.recon,
                recon_target=x_dev[:, :2],
                inside_mask=inside,
                pred_severity=out.severity,
                true_severity=sev_dev,
                focal_loss_fn=focal_fn,
                lambda_r=lambda_r,
                lambda_s=lambda_s,
            )
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
        scheduler.step()

        if len(val_ds) > 0:
            val_out = _collect_predictions(model, val_loader, device)
            val_f1 = float(
                f1_score(val_out["targets"], val_out["preds"], average="macro", zero_division=0)
            )
            val_cwr = cost_weighted_recall(val_out["targets"], val_out["preds"])
            score_pair = (round(val_f1, 4), val_cwr)
            if score_pair > best_score:
                best_score = score_pair
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    val_out = (
        _collect_predictions(model, val_loader, device)
        if len(val_ds)
        else _collect_predictions(model, train_loader, device)
    )
    calibrator = NoveltyCalibrator().fit(val_out["emb"], val_out["mse"], fdr_q=0.05)

    test_out = _collect_predictions(model, test_loader, device) if len(test_ds) else val_out
    test_f1 = float(
        f1_score(test_out["targets"], test_out["preds"], average="macro", zero_division=0)
    )
    per_cls_recall = recall_score(
        test_out["targets"],
        test_out["preds"],
        labels=list(range(len(KNOWN_CLASSES))),
        average=None,
        zero_division=0,
    )
    scratch_rec = float(per_cls_recall[CLASS_TO_IDX["Scratch"]])
    donut_rec = float(per_cls_recall[CLASS_TO_IDX["Donut"]])
    severity_mae = float(np.mean(np.abs(test_out["sev_pred"] - test_out["sev_true"])))

    known_scores = calibrator.score(test_out["emb"], test_out["mse"])
    none_mask = test_out["targets"] == CLASS_TO_IDX["none"]
    far = (
        float(np.mean(known_scores[none_mask] > calibrator.operating_threshold_))
        if bool(np.any(none_mask))
        else float(np.mean(known_scores > calibrator.operating_threshold_))
    )

    if len(zd_ds) > 0:
        zd_out = _collect_predictions(model, zd_loader, device)
        zd_scores = calibrator.score(zd_out["emb"], zd_out["mse"])
        y_nov = np.concatenate([np.zeros(len(known_scores)), np.ones(len(zd_scores))])
        s_nov = np.concatenate([known_scores, zd_scores])
        zd_auroc = float(roc_auc_score(y_nov, s_nov))
    else:
        zd_auroc = 0.0

    summary = TrainSummary(
        best_val_macro_f1=max(best_score[0], 0.0),
        best_val_cwr=max(best_score[1], 0.0),
        test_macro_f1=test_f1,
        scratch_recall=scratch_rec,
        donut_recall=donut_rec,
        zero_day_auroc=zd_auroc,
        false_alarm_rate=far,
        severity_mae=severity_mae,
    )

    if artifacts_dir is not None:
        save_model_artifact(
            artifacts_dir,
            version=version,
            model=model,
            calibrator=calibrator,
            metrics={
                "best_val_macro_f1": summary.best_val_macro_f1,
                "best_val_cwr": summary.best_val_cwr,
                "test_macro_f1": summary.test_macro_f1,
                "scratch_recall": summary.scratch_recall,
                "donut_recall": summary.donut_recall,
                "zero_day_auroc": summary.zero_day_auroc,
                "false_alarm_rate": summary.false_alarm_rate,
                "severity_mae": summary.severity_mae,
            },
        )

    return model, calibrator, summary


if __name__ == "__main__":
    from waferguard.config import Settings

    settings = Settings()
    p_dir = settings.resolve_path(settings.processed_dir)
    a_dir = settings.resolve_path(settings.artifacts_dir)
    idx_df = pd.read_parquet(p_dir / "wafer_maps_index.parquet")
    sensor_path = p_dir / "wafer_sensor_summary.parquet"
    sensor_df = pd.read_parquet(sensor_path) if sensor_path.exists() else None
    _model, _cal, res = train_wafernet(
        memmap_path=p_dir / "wafer_maps.npy",
        index_df=idx_df,
        sensor_summary_df=sensor_df,
        artifacts_dir=a_dir,
        epochs=15,
    )
    print(res)
