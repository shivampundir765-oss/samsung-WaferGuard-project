"""Raw dataset downloaders and profilers for WM-811K (LSWMD.pkl) and UCI SECOM."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import numpy.typing as npt
import pandas as pd

SECOM_DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/secom/secom.data"
SECOM_LABELS_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/secom/secom_labels.data"
)


@dataclass(slots=True, frozen=True)
class DatasetProfile:
    """Summary profile for WM-811K or SECOM raw dataset."""

    n_rows: int
    details: dict[str, object]


def download_secom(raw_dir: Path, timeout_s: float = 30.0) -> tuple[Path, Path]:
    """Download UCI SECOM data and labels files into raw_dir if missing."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    data_path = raw_dir / "secom.data"
    labels_path = raw_dir / "secom_labels.data"

    with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
        if not data_path.exists():
            resp = client.get(SECOM_DATA_URL)
            resp.raise_for_status()
            data_path.write_bytes(resp.content)
        if not labels_path.exists():
            resp = client.get(SECOM_LABELS_URL)
            resp.raise_for_status()
            labels_path.write_bytes(resp.content)

    return data_path, labels_path


def load_secom(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, DatasetProfile]:
    """Load SECOM matrix + labels, profile NaNs/constant columns, and select top populated cols."""
    data_path = raw_dir / "secom.data"
    labels_path = raw_dir / "secom_labels.data"
    if not data_path.exists() or not labels_path.exists():
        raise FileNotFoundError(
            f"SECOM files not found in {raw_dir}. Run download_secom(raw_dir) first."
        )

    x_df = pd.read_csv(data_path, sep=r"\s+", header=None, na_values=["NaN"])
    labels = pd.read_csv(
        labels_path,
        sep=r"\s+",
        header=None,
        names=["label", "timestamp"],
    )

    nan_frac = x_df.isna().mean()
    std_vals = x_df.std(skipna=True).fillna(0.0)
    constant_cols = int((std_vals == 0.0).sum())
    good_cols = [
        int(c) for c in x_df.columns if float(nan_frac[c]) < 0.05 and float(std_vals[c]) > 1e-6
    ]
    profile = DatasetProfile(
        n_rows=len(x_df),
        details={
            "n_features": x_df.shape[1],
            "n_fails": int((labels["label"] == 1).sum()),
            "constant_columns": constant_cols,
            "high_nan_columns_gt_50pct": int((nan_frac > 0.5).sum()),
            "well_populated_columns": len(good_cols),
        },
    )
    return x_df, labels, profile


def _unwrap_wm811k_label(val: Any) -> str | None:
    """Unwrap nested numpy arrays in LSWMD.pkl trianTestLabel / failureType fields."""
    arr = np.asarray(val)
    if arr.size == 0:
        return None
    flat = arr.ravel()[0]
    text = str(flat).strip()
    return text if text and text != "[]" else None


def load_wm811k(raw_dir: Path, max_rows: int | None = None) -> tuple[pd.DataFrame, DatasetProfile]:
    """Load WM-811K LSWMD.pkl and normalise nested label fields."""
    pkl_path = raw_dir / "LSWMD.pkl"
    if not pkl_path.exists():
        raise FileNotFoundError(
            f"WM-811K LSWMD.pkl not found at {pkl_path}. "
            "Download from https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map"
        )

    df = pd.read_pickle(pkl_path)
    if max_rows is not None:
        df = df.iloc[:max_rows].copy()

    df = df.copy()
    df["failureType"] = [_unwrap_wm811k_label(v) for v in df["failureType"].tolist()]
    if "trianTestLabel" in df.columns:
        df["trianTestLabel"] = [_unwrap_wm811k_label(v) for v in df["trianTestLabel"].tolist()]

    class_counts = df["failureType"].value_counts(dropna=False).to_dict()
    sizes: list[tuple[int, int]] = [
        (int(np.asarray(m).shape[0]), int(np.asarray(m).shape[1])) for m in df["waferMap"].tolist()
    ]
    profile = DatasetProfile(
        n_rows=len(df),
        details={
            "n_lots": int(df["lotName"].nunique()),
            "class_counts": {str(k): int(v) for k, v in class_counts.items()},
            "min_dim": min(min(h, w) for h, w in sizes) if sizes else 0,
            "max_dim": max(max(h, w) for h, w in sizes) if sizes else 0,
        },
    )
    return df, profile


def select_secom_standardised(
    secom_x: pd.DataFrame,
    n_cols: int = 14,
) -> npt.NDArray[np.float64]:
    """Pick the top-n_cols best-populated non-constant SECOM columns and standardise."""
    nan_frac = secom_x.isna().mean()
    stds = secom_x.std(skipna=True).fillna(0.0)
    candidates = [
        int(c) for c in secom_x.columns if float(stds[c]) > 1e-6 and float(nan_frac[c]) < 0.15
    ]
    candidates.sort(key=lambda c: float(nan_frac[c]))
    chosen = candidates[:n_cols]
    sub = secom_x[chosen].to_numpy(dtype=np.float64)
    col_means = np.nanmean(sub, axis=0)
    col_stds = np.nanstd(sub, axis=0)
    col_stds = np.where(col_stds > 1e-6, col_stds, 1.0)
    result: npt.NDArray[np.float64] = np.asarray((sub - col_means) / col_stds, dtype=np.float64)
    return result
