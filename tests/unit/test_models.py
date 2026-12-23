"""Unit tests for WaferNetHybrid, FocalLoss, masked MSE, Grad-CAM, NoveltyCalibrator & Registry."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as nnf

from waferguard.data.fab_context import generate_synthetic_wafer_df
from waferguard.data.wafer_maps import build_wafer_memmap, encode_wafer_channels
from waferguard.features.polar import extract_polar_features
from waferguard.models.blocks import conv_out, conv_transpose_out
from waferguard.models.dataset import MemmapWaferDataset, augment_wafer_tensor
from waferguard.models.gradcam import compute_gradcam, gradcam_localisation_rate
from waferguard.models.losses import (
    FocalLoss,
    compute_inverse_sqrt_alpha,
    cost_weighted_recall,
    masked_recon_mse,
)
from waferguard.models.network import WaferNetHybrid, WaferVisionEngine
from waferguard.models.novelty import NoveltyCalibrator
from waferguard.models.registry import load_model_artifact, save_model_artifact
from waferguard.models.trainer import train_polar_baseline, train_wafernet


def test_section_5_2_conv_shape_table_and_real_module_shapes() -> None:
    # Formula checks for every row of Section 5.2
    assert conv_out(64, 3, 1, 1) == 64  # stem Conv2d
    assert conv_out(64, 3, 2, 1) == 32  # ResidualBlock 1
    assert conv_out(32, 3, 2, 1) == 16  # ResidualBlock 2
    assert conv_out(16, 7, 1, 3) == 16  # SpatialAttention
    assert conv_out(16, 3, 2, 1) == 8  # ResidualBlock 3
    assert conv_transpose_out(8, 4, 2, 1) == 16
    assert conv_transpose_out(16, 4, 2, 1) == 32
    assert conv_transpose_out(32, 4, 2, 1) == 64

    model = WaferNetHybrid()
    x = torch.randn(2, 3, 64, 64)
    h = model.stem(x)
    assert h.shape == (2, 32, 64, 64)
    h = model.res1(h)
    assert h.shape == (2, 64, 32, 32)
    h = model.res2(h)
    assert h.shape == (2, 128, 16, 16)
    h = model.attention(h)
    assert h.shape == (2, 128, 16, 16)
    h = model.res3(h)
    assert h.shape == (2, 256, 8, 8)
    out = model(x)
    assert out.logits.shape == (2, 7)
    assert out.recon.shape == (2, 2, 64, 64)
    assert out.severity.shape == (2,)
    assert out.embedding.shape == (2, 256)


def test_focal_loss_equivalence_clamping_and_gradient_ratio() -> None:
    logits = torch.tensor([[4.0, 0.0, 0.0], [0.1, 2.0, 0.0]], dtype=torch.float32)
    targets = torch.tensor([0, 0], dtype=torch.long)

    fl_g0 = FocalLoss(alpha=None, gamma=0.0)
    ce = nnf.cross_entropy(logits, targets)
    assert torch.allclose(fl_g0(logits, targets), ce, atol=1e-6)

    # Extreme confidence mismatch -> finite at p <= 1e-8
    extreme_logits = torch.tensor([[-50.0, 50.0, 0.0]], dtype=torch.float32)
    extreme_targets = torch.tensor([0], dtype=torch.long)
    loss_extreme = FocalLoss(gamma=2.0)(extreme_logits, extreme_targets)
    assert torch.isfinite(loss_extreme)

    # Gradient magnitude on easy example (p_t ~ 0.95) < hard example (p_t ~ 0.20)
    fl_g2 = FocalLoss(gamma=2.0)
    easy_logit = torch.tensor([[3.0, 0.0]], dtype=torch.float32, requires_grad=True)
    hard_logit = torch.tensor([[0.0, 1.4]], dtype=torch.float32, requires_grad=True)
    fl_g2(easy_logit, torch.tensor([0])).backward()
    fl_g2(hard_logit, torch.tensor([0])).backward()
    assert easy_logit.grad is not None and hard_logit.grad is not None
    assert float(easy_logit.grad.abs().sum()) < float(hard_logit.grad.abs().sum())

    alpha = compute_inverse_sqrt_alpha([1000, 100, 25])
    assert alpha[2] > alpha[1] > alpha[0]
    assert np.isclose(cost_weighted_recall([0, 5], [0, 5]), 1.0)


def test_masked_recon_mse_ignores_outside_wafer_pixels() -> None:
    inside_mask = torch.zeros((1, 1, 64, 64), dtype=torch.float32)
    inside_mask[:, :, 16:48, 16:48] = 1.0

    target = torch.zeros((1, 2, 64, 64), dtype=torch.float32)
    recon_a = torch.zeros((1, 2, 64, 64), dtype=torch.float32)
    recon_b = torch.zeros((1, 2, 64, 64), dtype=torch.float32)
    # Huge error strictly outside wafer circle
    recon_b[:, :, 0:10, 0:10] = 100.0

    loss_a = masked_recon_mse(recon_a, target, inside_mask)
    loss_b = masked_recon_mse(recon_b, target, inside_mask)
    assert torch.allclose(loss_a, loss_b, atol=1e-7)
    assert float(loss_a) == 0.0


def test_one_batch_overfit_and_gradcam_quadrant_focus() -> None:
    torch.manual_seed(2026)
    model = WaferNetHybrid()

    # Build a synthetic map with failing dies concentrated in top-left quadrant
    raw = np.ones((64, 64), dtype=np.uint8)
    raw[6:18, 6:18] = 2
    tensor_tl = torch.from_numpy(encode_wafer_channels(raw).astype(np.float32))
    tensor_tl[2] /= 255.0

    raw_br = np.ones((64, 64), dtype=np.uint8)
    raw_br[46:58, 46:58] = 2
    tensor_br = torch.from_numpy(encode_wafer_channels(raw_br).astype(np.float32))
    tensor_br[2] /= 255.0

    x_batch = torch.stack([tensor_tl, tensor_br], dim=0)
    y_batch = torch.tensor([4, 2], dtype=torch.long)

    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    losses: list[float] = []
    for _ in range(25):
        opt.zero_grad()
        out = model(x_batch)
        loss = nnf.cross_entropy(out.logits, y_batch)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0] * 0.25

    heatmaps, peaks = compute_gradcam(model, x_batch, target_classes=y_batch)
    assert heatmaps.shape == (2, 64, 64)
    assert len(peaks) == 2
    loc_rate = gradcam_localisation_rate(heatmaps, x_batch[:, 1])
    assert 0.0 <= loc_rate <= 1.0

    # Rotation-equivariance sanity check on Grad-CAM: rotating wafer shifts peak region
    x_rot = torch.rot90(x_batch[:1], k=2, dims=(2, 3))
    _, peaks_rot = compute_gradcam(model, x_rot, target_classes=y_batch[:1])
    assert peaks_rot[0] != peaks[0]


def test_novelty_calibrator_and_model_registry_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    val_emb = rng.normal(0.0, 0.2, size=(120, 16))
    val_mse = rng.uniform(0.005, 0.02, size=120)

    cal = NoveltyCalibrator().fit(val_emb, val_mse, fdr_q=0.05)
    known_emb = rng.normal(0.0, 0.2, size=(40, 16))
    known_mse = rng.uniform(0.005, 0.02, size=40)
    zd_emb = rng.normal(2.5, 0.3, size=(40, 16))
    zd_mse = rng.uniform(0.15, 0.30, size=40)

    known_scores = cal.score(known_emb, known_mse)
    zd_scores = cal.score(zd_emb, zd_mse)
    comparisons = cal.compare_thresholds(known_scores, known_mse, zd_scores, zd_mse)
    assert any(c.method == "fused_bh_fdr_0.05" and c.zero_day_auroc > 0.95 for c in comparisons)

    model = WaferNetHybrid()
    model_dir = save_model_artifact(
        tmp_path,
        version="v1",
        model=model,
        calibrator=cal,
        metrics={"test_macro_f1": 0.91},
    )
    loaded_model, loaded_cal, meta = load_model_artifact(model_dir)
    assert meta["test_macro_f1"] == 0.91
    assert np.isclose(loaded_cal.operating_threshold_, cal.operating_threshold_)

    engine = WaferVisionEngine(loaded_model)
    batch = torch.rand(4, 3, 64, 64)
    sigs = engine.analyze(batch)
    assert len(sigs) == 4
    assert all(s.novelty.mahalanobis == 0.0 for s in sigs)

    # When calibrator is provided, real Mahalanobis distances are computed
    cal_full = NoveltyCalibrator().fit(
        rng.normal(0.0, 0.2, size=(120, 256)),
        rng.uniform(0.005, 0.02, size=120),
        fdr_q=0.05,
    )
    engine_cal = WaferVisionEngine(loaded_model, calibrator=cal_full)
    sigs_cal = engine_cal.analyze(batch)
    assert len(sigs_cal) == 4
    assert all(s.novelty.mahalanobis > 0.0 for s in sigs_cal)


def test_train_pipeline_and_polar_baseline_end_to_end(tmp_path: Path) -> None:
    raw_df = generate_synthetic_wafer_df(n_lots=36, wafers_per_lot=3, seed=2026)
    memmap_path, index_path = build_wafer_memmap(
        raw_df, tmp_path / "processed", target_size=64, seed=2026, export_npz=False
    )
    index_df = pd.read_parquet(index_path)

    # Test augmentation & dataset
    ds = MemmapWaferDataset(memmap_path, index_df, augment=True)
    x0, _, _, s0 = ds[0]
    assert x0.shape == (3, 64, 64)
    assert s0.shape == (48,)
    aug_x = augment_wafer_tensor(x0, np.random.default_rng(1))
    assert aug_x.shape == (3, 64, 64)

    mm = np.lib.format.open_memmap(memmap_path, mode="r")
    polar_df = extract_polar_features(np.asarray(mm))
    polar_df["row"] = np.arange(len(index_df), dtype=np.int32)
    base_metrics = train_polar_baseline(polar_df, index_df)
    assert "baseline_macro_f1" in base_metrics

    _, _, summary = train_wafernet(
        memmap_path=memmap_path,
        index_df=index_df,
        artifacts_dir=tmp_path / "artifacts",
        version="v_test",
        epochs=2,
        batch_size=16,
        device_str="cpu",
    )
    assert 0.0 <= summary.test_macro_f1 <= 1.0
    assert (tmp_path / "artifacts" / "models" / "v_test" / "weights.pt").exists()
