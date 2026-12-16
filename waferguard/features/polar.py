"""Vectorised polar wafer geometry, histograms, and line-ness FeatureExtractors."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import numpy.typing as npt
import pandas as pd

from waferguard.core.protocols import FeatureExtractor

N_RADIAL_BINS = 10
N_ANGULAR_SECTORS = 16


@lru_cache(maxsize=16)
def compute_polar_grid(
    height: int = 64,
    width: int = 64,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Precompute normalised radius r_hat, angle theta in (-pi, pi], and centred (x, y).

    Even-sized grids place the centre between dies at ((w - 1) / 2, (h - 1) / 2).
    """
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    cols = np.arange(width, dtype=np.float64)[None, :]
    rows = np.arange(height, dtype=np.float64)[:, None]
    x = cols - cx
    y = cy - rows  # positive y points up
    r = np.hypot(x, y)
    r_max = max(min(cx, cy), 1.0)
    r_hat = np.clip(r / r_max, 0.0, 1.0)
    theta = np.arctan2(y, x)  # (-pi, pi]; atan2(0, -1) == +pi, atan2(0, 0) == 0
    return r_hat, theta, r


def _validate_maps(maps: npt.NDArray[np.uint8]) -> None:
    if maps.ndim != 4 or maps.shape[1] < 2:
        raise ValueError(f"Expected maps of shape [N, 3, H, W], got {maps.shape}")


class RadialDensityExtractor:
    """Compute normalised radial failing-die density D(k) across 10 r_hat rings."""

    name: str = "radial_density"

    def extract(self, maps: npt.NDArray[np.uint8]) -> pd.DataFrame:
        """Compute D(k) = (# failing dies in ring k) / (# dies in ring k) for k=0..9."""
        _validate_maps(maps)
        n, _, h, w = maps.shape
        cols = [f"radial_bin_{k}" for k in range(N_RADIAL_BINS)] + ["edge_ratio"]
        if n == 0:
            return pd.DataFrame(columns=cols, dtype=np.float32)

        r_hat, _, _ = compute_polar_grid(h, w)
        bin_idx = np.minimum((r_hat * N_RADIAL_BINS).astype(np.int32), N_RADIAL_BINS - 1)

        pass_mask = maps[:, 0] > 0
        fail_mask = maps[:, 1] > 0
        die_mask = pass_mask | fail_mask

        # Vectorised count per ring across batch [N, 10]
        ring_one_hot = np.eye(N_RADIAL_BINS, dtype=np.float64)[bin_idx]  # [H, W, 10]
        total_dies = np.einsum("nhw,hwk->nk", die_mask.astype(np.float64), ring_one_hot)
        fail_dies = np.einsum("nhw,hwk->nk", fail_mask.astype(np.float64), ring_one_hot)

        density = np.divide(
            fail_dies,
            total_dies,
            out=np.zeros_like(fail_dies),
            where=total_dies > 0.0,
        )
        # Zero out empty wafers explicitly
        empty_wafer = fail_mask.sum(axis=(1, 2)) == 0
        density[empty_wafer] = 0.0

        outer = density[:, 8:10].mean(axis=1)
        total_mean = density.mean(axis=1)
        edge_ratio = np.divide(
            outer,
            outer + total_mean,
            out=np.zeros_like(outer),
            where=(outer + total_mean) > 0.0,
        )

        data = np.column_stack([density, edge_ratio]).astype(np.float32)
        return pd.DataFrame(data, columns=cols)


class AngularHistogramExtractor:
    """Compute normalised angular failing-die histogram A(m) over 16 theta sectors."""

    name: str = "angular_histogram"

    def extract(self, maps: npt.NDArray[np.uint8]) -> pd.DataFrame:
        """Compute A(m) over 16 equal sectors in [-pi, pi] (pi lands in sector 15)."""
        _validate_maps(maps)
        n, _, h, w = maps.shape
        cols = [f"angular_sector_{m}" for m in range(N_ANGULAR_SECTORS)]
        if n == 0:
            return pd.DataFrame(columns=cols, dtype=np.float32)

        _, theta, _ = compute_polar_grid(h, w)
        # Map (-pi, pi] -> [0, 15]; atan2(0, -1) == +pi lands in sector 15.
        raw_sector = np.floor(((theta + np.pi) / (2.0 * np.pi)) * N_ANGULAR_SECTORS).astype(
            np.int32
        )
        sector_idx = np.clip(raw_sector, 0, N_ANGULAR_SECTORS - 1)

        fail_mask = maps[:, 1] > 0
        sector_one_hot = np.eye(N_ANGULAR_SECTORS, dtype=np.float64)[sector_idx]  # [H, W, 16]
        counts = np.einsum("nhw,hwm->nm", fail_mask.astype(np.float64), sector_one_hot)
        totals = counts.sum(axis=1, keepdims=True)
        hist = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0.0)
        return pd.DataFrame(hist.astype(np.float32), columns=cols)


class LinenessExtractor:
    """Compute covariance largest-eigenvalue ratio of failing-die (x, y) coordinates."""

    name: str = "lineness"

    def extract(self, maps: npt.NDArray[np.uint8]) -> pd.DataFrame:
        """Return lambda_max / (lambda_1 + lambda_2) in [0.5, 1.0] (0.0 if <2 fails)."""
        _validate_maps(maps)
        n, _, h, w = maps.shape
        if n == 0:
            return pd.DataFrame(columns=["lineness"], dtype=np.float32)

        cx = (w - 1) / 2.0
        cy = (h - 1) / 2.0
        x_grid = np.arange(w, dtype=np.float64)[None, :] - cx
        y_grid = cy - np.arange(h, dtype=np.float64)[:, None]

        fail = (maps[:, 1] > 0).astype(np.float64)
        cnt = fail.sum(axis=(1, 2))

        sum_x = np.einsum("nhw,hw->n", fail, x_grid)
        sum_y = np.einsum("nhw,hw->n", fail, y_grid)
        mean_x = np.divide(sum_x, cnt, out=np.zeros_like(cnt), where=cnt > 0.0)
        mean_y = np.divide(sum_y, cnt, out=np.zeros_like(cnt), where=cnt > 0.0)

        sum_xx = np.einsum("nhw,hw->n", fail, x_grid * x_grid)
        sum_yy = np.einsum("nhw,hw->n", fail, y_grid * y_grid)
        sum_xy = np.einsum("nhw,hw->n", fail, x_grid * y_grid)

        cov_xx = np.divide(sum_xx, cnt, out=np.zeros_like(cnt), where=cnt > 0.0) - mean_x**2
        cov_yy = np.divide(sum_yy, cnt, out=np.zeros_like(cnt), where=cnt > 0.0) - mean_y**2
        cov_xy = np.divide(sum_xy, cnt, out=np.zeros_like(cnt), where=cnt > 0.0) - mean_x * mean_y

        # Eigenvalues of 2x2 symmetric matrix [[cov_xx, cov_xy], [cov_xy, cov_yy]]
        trace = cov_xx + cov_yy
        disc = np.sqrt(np.maximum((cov_xx - cov_yy) ** 2 + 4.0 * (cov_xy**2), 0.0))
        lambda_max = 0.5 * (trace + disc)

        lineness = np.divide(
            lambda_max,
            trace,
            out=np.zeros_like(trace),
            where=(cnt >= 2.0) & (trace > 1e-12),
        )
        return pd.DataFrame({"lineness": lineness.astype(np.float32)})


POLAR_EXTRACTORS: list[FeatureExtractor] = [
    RadialDensityExtractor(),
    AngularHistogramExtractor(),
    LinenessExtractor(),
]


def extract_polar_features(maps: npt.NDArray[np.uint8]) -> pd.DataFrame:
    """Run all registered polar FeatureExtractors and concatenate horizontally."""
    parts = [extractor.extract(maps) for extractor in POLAR_EXTRACTORS]
    return pd.concat(parts, axis=1)
