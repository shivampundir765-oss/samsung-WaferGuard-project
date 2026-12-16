"""PyTorch MemmapWaferDataset, wafer-preserving augmentations, and balanced sampling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as tvf

from waferguard.data.wafer_maps import KNOWN_CLASSES

CLASS_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(KNOWN_CLASSES)}
IDX_TO_CLASS: dict[int, str] = {idx: name for idx, name in enumerate(KNOWN_CLASSES)}


def augment_wafer_tensor(
    img: torch.Tensor,
    rng: np.random.Generator,
    *,
    max_angle_deg: float = 15.0,
    pass_dropout_p: float = 0.02,
) -> torch.Tensor:
    """Apply wafer-preserving augmentations on [3, H, W] float32 tensor.

    - Random k*90 deg rotation + H/V flips
    - Small +/-15 deg rotation with nearest-neighbour interpolation (keeps pass/fail discrete)
    - Small passing-die dropout on channel 0 only
    """
    out = img.clone()

    k = int(rng.integers(0, 4))
    if k > 0:
        out = torch.rot90(out, k=k, dims=(1, 2))
    if bool(rng.integers(0, 2)):
        out = torch.flip(out, dims=(2,))
    if bool(rng.integers(0, 2)):
        out = torch.flip(out, dims=(1,))

    angle = float(rng.uniform(-max_angle_deg, max_angle_deg))
    if abs(angle) > 0.5:
        out = tvf.rotate(out, angle=angle, interpolation=InterpolationMode.NEAREST)

    if pass_dropout_p > 0.0:
        drop_mask = torch.from_numpy(
            (rng.random(out.shape[1:]) < pass_dropout_p).astype(np.float32)
        )
        out[0] = out[0] * (1.0 - drop_mask)

    return out


class MemmapWaferDataset(Dataset[tuple[torch.Tensor, int, float, torch.Tensor]]):
    """Stream individual wafer samples from wafer_maps.npy read-only memmap."""

    def __init__(
        self,
        memmap_path: Path,
        index_df: pd.DataFrame,
        sensor_summary_df: pd.DataFrame | None = None,
        *,
        augment: bool = False,
        seed: int = 2026,
        sensor_dim: int = 48,
    ) -> None:
        self.memmap_path = str(memmap_path)
        self._memmap: npt.NDArray[np.uint8] | None = None
        self.rows = index_df["row"].to_numpy(dtype=np.intp)
        self.labels = [CLASS_TO_IDX.get(str(lbl), -1) for lbl in index_df["failure_type"].tolist()]
        self.severities = (index_df["fail_ratio"].to_numpy(dtype=np.float32) * 100.0).tolist()
        self.augment = augment
        self.rng = np.random.default_rng(seed)

        if sensor_summary_df is not None and len(sensor_summary_df) > 0:
            merged = index_df[["wafer_id"]].merge(sensor_summary_df, on="wafer_id", how="left")
            exclude = {"wafer_id", "lot_id", "severity_yield_loss_pct"}
            feat_cols = [c for c in merged.columns if c not in exclude][:sensor_dim]
            mat = merged[feat_cols].fillna(0.0).to_numpy(dtype=np.float32)
            if mat.shape[1] < sensor_dim:
                pad = np.zeros((len(mat), sensor_dim - mat.shape[1]), dtype=np.float32)
                mat = np.hstack([mat, pad])
            self.sensors = mat
        else:
            self.sensors = np.zeros((len(self.rows), sensor_dim), dtype=np.float32)

    def _get_memmap(self) -> npt.NDArray[np.uint8]:
        if self._memmap is None:
            self._memmap = np.lib.format.open_memmap(self.memmap_path, mode="r")
        return self._memmap

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, float, torch.Tensor]:
        mm = self._get_memmap()
        raw = np.asarray(mm[self.rows[idx]], dtype=np.float32)
        raw[2] /= 255.0
        tensor = torch.from_numpy(raw)
        if self.augment:
            tensor = augment_wafer_tensor(tensor, self.rng)
        sensor_vec = torch.from_numpy(self.sensors[idx].copy())
        return tensor, self.labels[idx], float(self.severities[idx]), sensor_vec


def make_class_balanced_sampler(labels: list[int]) -> WeightedRandomSampler:
    """Create WeightedRandomSampler inversely proportional to class frequency."""
    arr = np.asarray(labels, dtype=np.int64)
    valid = arr >= 0
    counts = np.bincount(arr[valid], minlength=len(KNOWN_CLASSES)).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    class_weights = 1.0 / counts
    sample_weights = np.where(valid, class_weights[np.maximum(arr, 0)], 0.0)
    return WeightedRandomSampler(
        weights=sample_weights.tolist(),
        num_samples=len(arr),
        replacement=True,
    )
