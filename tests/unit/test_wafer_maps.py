"""Unit tests for wafer map resizing, memmap encoding, lot-disjoint splits, and streaming."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from waferguard.data.validation import WaferMapsIndexSchema
from waferguard.data.wafer_maps import (
    ZERO_DAY_CLASSES,
    build_wafer_memmap,
    encode_wafer_channels,
    iter_wafer_batches,
    resize_wafer_map_nn,
)


def test_resize_preserves_discrete_die_states() -> None:
    raw = np.array([[0, 1, 2], [1, 2, 1], [2, 1, 0]], dtype=np.uint8)
    resized = resize_wafer_map_nn(raw, target_size=64)
    assert resized.shape == (64, 64)
    assert set(np.unique(resized).tolist()).issubset({0, 1, 2})


def test_encode_channels_masks_outside_wafer_zero() -> None:
    resized = np.zeros((64, 64), dtype=np.uint8)
    resized[16:48, 16:48] = 1
    resized[30:34, 30:34] = 2
    encoded = encode_wafer_channels(resized)
    assert encoded.shape == (3, 64, 64)
    assert encoded.dtype == np.uint8
    assert encoded[2, 0, 0] == 0  # outside wafer
    assert encoded[0, 20, 20] == 1  # pass
    assert encoded[1, 31, 31] == 1  # fail


def test_build_wafer_memmap_lot_disjoint_and_zero_day(
    synthetic_wafer_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    memmap_path, index_path = build_wafer_memmap(
        synthetic_wafer_df,
        tmp_path,
        target_size=64,
        seed=2026,
        export_npz=True,
    )
    assert memmap_path.exists()
    assert (tmp_path / "wafer_maps.npz").exists()

    index_df = pd.read_parquet(index_path)
    WaferMapsIndexSchema.validate(index_df)

    # Zero-day classes must never appear in train/val/test
    non_zd = index_df[index_df["split"].isin(["train", "val", "test"])]
    assert not non_zd["failure_type"].isin(ZERO_DAY_CLASSES).any()

    zd = index_df[index_df["split"] == "zero_day"]
    assert zd["failure_type"].isin(ZERO_DAY_CLASSES).all()

    # No lot may leak across train / val / test
    train_lots = set(index_df.loc[index_df["split"] == "train", "lot_id"])
    val_lots = set(index_df.loc[index_df["split"] == "val", "lot_id"])
    test_lots = set(index_df.loc[index_df["split"] == "test", "lot_id"])
    assert train_lots.isdisjoint(val_lots)
    assert train_lots.isdisjoint(test_lots)
    assert val_lots.isdisjoint(test_lots)

    # Streaming batches
    batches = list(iter_wafer_batches(memmap_path, index_df, batch_size=32))
    total_streamed = sum(bx.shape[0] for bx, _, _ in batches)
    assert total_streamed == len(index_df)
    assert batches[0][0].dtype == np.float32
    assert batches[0][0].shape[1:] == (3, 64, 64)
