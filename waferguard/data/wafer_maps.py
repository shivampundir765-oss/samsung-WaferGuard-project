"""Wafer-map resizing, 3-channel uint8 encoding, memmap builder, and batch streaming."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from waferguard.features.polar import compute_polar_grid

KNOWN_CLASSES: tuple[str, ...] = (
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Scratch",
    "none",
)
ZERO_DAY_CLASSES: tuple[str, ...] = ("Near-full", "Random")


def resize_wafer_map_nn(
    raw_map: npt.NDArray[np.integer],
    target_size: int = 64,
) -> npt.NDArray[np.uint8]:
    """Vectorised nearest-neighbour resize keeping die states strictly in {0, 1, 2}."""
    arr = np.asarray(raw_map, dtype=np.uint8)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D wafer map, got shape {arr.shape}")
    h, w = arr.shape
    row_idx = np.clip(
        np.floor((np.arange(target_size) + 0.5) * h / target_size).astype(np.intp),
        0,
        h - 1,
    )
    col_idx = np.clip(
        np.floor((np.arange(target_size) + 0.5) * w / target_size).astype(np.intp),
        0,
        w - 1,
    )
    return arr[np.ix_(row_idx, col_idx)]


def encode_wafer_channels(resized_map: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    """Encode 2D {0,1,2} wafer map into [3, H, W] uint8 channels.

    Ch 0: pass dies (1)
    Ch 1: fail dies (1)
    Ch 2: radial mask round(r_hat * 255) inside wafer, 0 outside
    """
    h, w = resized_map.shape
    r_hat, _, _ = compute_polar_grid(h, w)
    inside = resized_map > 0
    ch0 = (resized_map == 1).astype(np.uint8)
    ch1 = (resized_map == 2).astype(np.uint8)
    ch2 = np.where(inside, np.rint(r_hat * 255.0).astype(np.uint8), np.uint8(0))
    return np.stack([ch0, ch1, ch2], axis=0)


def assign_lot_disjoint_splits(
    df: pd.DataFrame,
    seed: int = 2026,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> pd.Series:
    """Assign train / val / test (lot-disjoint) and zero_day splits without lot leakage."""
    rng = np.random.default_rng(seed)
    splits = pd.Series(index=df.index, data="unlabelled", dtype="object")

    is_zero_day = df["failure_type"].isin(ZERO_DAY_CLASSES)
    splits.loc[is_zero_day] = "zero_day"

    is_known = df["failure_type"].isin(KNOWN_CLASSES)
    known_lots = df.loc[is_known, "lot_id"].dropna().unique()
    shuffled_lots = np.array(known_lots, copy=True)
    rng.shuffle(shuffled_lots)

    n_lots = len(shuffled_lots)
    n_train = round(n_lots * train_frac)
    n_val = round(n_lots * val_frac)
    train_lots = set(shuffled_lots[:n_train])
    val_lots = set(shuffled_lots[n_train : n_train + n_val])

    lot_series = df["lot_id"]
    splits.loc[is_known & lot_series.isin(train_lots)] = "train"
    splits.loc[is_known & lot_series.isin(val_lots)] = "val"
    splits.loc[is_known & ~lot_series.isin(train_lots) & ~lot_series.isin(val_lots)] = "test"
    return splits.astype("category")


def build_wafer_memmap(
    raw_df: pd.DataFrame,
    out_dir: Path,
    *,
    target_size: int = 64,
    seed: int = 2026,
    export_npz: bool = True,
) -> tuple[Path, Path]:
    """Write wafer_maps.npy memmap and wafer_maps_index.parquet from raw wafer records.

    Required raw_df columns: waferMap, lotName, waferIndex, failureType.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(raw_df)
    memmap_path = out_dir / "wafer_maps.npy"
    index_path = out_dir / "wafer_maps_index.parquet"

    mm = np.lib.format.open_memmap(
        memmap_path,
        mode="w+",
        dtype=np.uint8,
        shape=(n, 3, target_size, target_size),
    )

    wafer_ids: list[str] = []
    lot_ids: list[str] = []
    failure_types: list[str | None] = []
    die_counts = np.empty(n, dtype=np.int32)
    fail_ratios = np.empty(n, dtype=np.float32)
    orig_h = np.empty(n, dtype=np.int16)
    orig_w = np.empty(n, dtype=np.int16)

    for row_idx, (raw_map, lot_name, wafer_idx, failure_type) in enumerate(
        zip(
            raw_df["waferMap"].tolist(),
            raw_df["lotName"].tolist(),
            raw_df["waferIndex"].tolist(),
            raw_df["failureType"].tolist(),
            strict=True,
        )
    ):
        arr = np.asarray(raw_map, dtype=np.uint8)
        orig_h[row_idx] = np.int16(arr.shape[0])
        orig_w[row_idx] = np.int16(arr.shape[1])

        inside = arr > 0
        n_dies = int(inside.sum())
        n_fails = int((arr == 2).sum())
        die_counts[row_idx] = np.int32(n_dies)
        fail_ratios[row_idx] = np.float32(n_fails / n_dies if n_dies > 0 else 0.0)

        resized = resize_wafer_map_nn(arr, target_size=target_size)
        mm[row_idx] = encode_wafer_channels(resized)

        lot_str = str(lot_name)
        wafer_ids.append(f"{lot_str}-W{int(wafer_idx):02d}")
        lot_ids.append(lot_str)
        failure_types.append(str(failure_type) if failure_type is not None else None)

    mm.flush()

    index_df = pd.DataFrame(
        {
            "wafer_id": wafer_ids,
            "lot_id": pd.Series(lot_ids, dtype="category"),
            "row": np.arange(n, dtype=np.int32),
            "failure_type": pd.Series(failure_types, dtype="category"),
            "die_count": die_counts,
            "fail_ratio": fail_ratios,
            "orig_h": orig_h,
            "orig_w": orig_w,
        }
    )
    index_df["split"] = assign_lot_disjoint_splits(index_df, seed=seed)
    index_df.to_parquet(index_path, index=False)

    if export_npz:
        mm_ro = np.lib.format.open_memmap(memmap_path, mode="r")
        np.savez_compressed(
            out_dir / "wafer_maps.npz",
            X=np.asarray(mm_ro),
            y=index_df["failure_type"].astype(str).to_numpy(),
            wafer_id=index_df["wafer_id"].to_numpy(),
        )

    return memmap_path, index_path


def iter_wafer_batches(
    memmap_path: Path,
    index_df: pd.DataFrame,
    batch_size: int = 256,
) -> Iterator[tuple[npt.NDArray[np.float32], list[str | None], list[str]]]:
    """Stream batches from read-only memmap converting only the active batch to float32."""
    mm = np.lib.format.open_memmap(memmap_path, mode="r")
    rows = index_df["row"].to_numpy(dtype=np.intp)
    labels = index_df["failure_type"].tolist()
    wafer_ids = index_df["wafer_id"].tolist()

    for start in range(0, len(rows), batch_size):
        end = min(start + batch_size, len(rows))
        batch_rows = rows[start:end]
        batch_x = np.asarray(mm[batch_rows], dtype=np.float32)
        # Normalise radial mask channel [0, 255] -> [0, 1] on the active batch only
        batch_x[:, 2, :, :] /= 255.0
        yield batch_x, labels[start:end], wafer_ids[start:end]
