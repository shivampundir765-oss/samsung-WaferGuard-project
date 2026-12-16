"""Unit & Hypothesis property tests for polar wafer geometry (Section 5.1 edge cases)."""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from waferguard.data.wafer_maps import encode_wafer_channels
from waferguard.features.polar import (
    AngularHistogramExtractor,
    LinenessExtractor,
    RadialDensityExtractor,
    compute_polar_grid,
    extract_polar_features,
)


def _make_wafer_batch(fail_mask: np.ndarray, size: int = 64) -> np.ndarray:
    cx = (size - 1) / 2.0
    cy = (size - 1) / 2.0
    yy, xx = np.mgrid[0:size, 0:size]
    inside = np.hypot(xx - cx, cy - yy) <= (size - 1) / 2.0
    raw = np.where(inside, 1, 0).astype(np.uint8)
    raw[inside & fail_mask] = 2
    return encode_wafer_channels(raw)[None, ...]


def test_empty_wafer_produces_all_zero_histograms_and_no_nan() -> None:
    empty = _make_wafer_batch(np.zeros((64, 64), dtype=bool))
    df = extract_polar_features(empty)
    assert np.all(np.isfinite(df.to_numpy()))
    assert float(df.to_numpy().sum()) == 0.0


def test_odd_centre_die_and_atan2_pi_sector_edge_cases() -> None:
    # Odd width 63 has exact centre die at (31, 31) where r == 0, theta == 0
    r_hat, theta, r = compute_polar_grid(63, 63)
    assert r[31, 31] == 0.0
    assert r_hat[31, 31] == 0.0
    assert theta[31, 31] == 0.0
    # Left horizontal axis has y == 0, x < 0 -> atan2(0, -1) == +pi
    assert np.isclose(theta[31, 0], np.pi)

    # Single failing die on left horizontal axis (atan2(0, -1) = pi) lands in last sector (15)
    raw = np.ones((63, 63), dtype=np.uint8)
    raw[31, 0] = 2
    maps = encode_wafer_channels(raw)[None, ...]
    ang = AngularHistogramExtractor().extract(maps)
    assert np.isclose(float(ang.loc[0, "angular_sector_15"]), 1.0)


def test_even_width_centre_symmetry() -> None:
    r_hat, _, r = compute_polar_grid(64, 64)
    # Four central dies (31,31), (31,32), (32,31), (32,32) must have identical r
    radii = {round(float(r[i, j]), 8) for i in (31, 32) for j in (31, 32)}
    assert len(radii) == 1
    assert np.all((r_hat >= 0.0) & (r_hat <= 1.0))


def test_radial_profiles_separate_center_donut_and_edge_ring() -> None:
    r_hat, _, _ = compute_polar_grid(64, 64)
    center_mask = r_hat <= 0.25
    donut_mask = (r_hat >= 0.40) & (r_hat <= 0.60)
    ring_mask = r_hat >= 0.85

    batch = np.concatenate(
        [
            _make_wafer_batch(center_mask),
            _make_wafer_batch(donut_mask),
            _make_wafer_batch(ring_mask),
        ],
        axis=0,
    )
    rad = RadialDensityExtractor().extract(batch)
    # Center peaks in k=0..2
    assert rad.loc[0, "radial_bin_0"] > rad.loc[0, "radial_bin_9"]
    # Donut peaks in k=4..5, low at centre and edge
    assert rad.loc[1, "radial_bin_4"] > rad.loc[1, "radial_bin_0"]
    assert rad.loc[1, "radial_bin_4"] > rad.loc[1, "radial_bin_9"]
    # Edge-Ring peaks in k=8..9
    assert rad.loc[2, "radial_bin_9"] > rad.loc[2, "radial_bin_0"]


def test_lineness_distinguishes_line_from_circular_blob() -> None:
    yy, xx = np.mgrid[0:64, 0:64]
    line_mask = (yy == 32) & (xx >= 12) & (xx <= 52)
    blob_mask = ((xx - 32) ** 2 + (yy - 32) ** 2) <= 10**2

    lin = LinenessExtractor().extract(
        np.concatenate([_make_wafer_batch(line_mask), _make_wafer_batch(blob_mask)], axis=0)
    )
    assert float(lin.loc[0, "lineness"]) > 0.95
    assert 0.45 <= float(lin.loc[1, "lineness"]) <= 0.55


@settings(max_examples=25, deadline=None)
@given(
    grid=st.lists(
        st.lists(st.integers(min_value=0, max_value=2), min_size=16, max_size=16),
        min_size=16,
        max_size=16,
    )
)
def test_polar_features_bounded_and_finite_property(grid: list[list[int]]) -> None:
    arr = np.asarray(grid, dtype=np.uint8)
    # Upsample to 64x64 via simple repeat (multiple of 16)
    arr64 = np.repeat(np.repeat(arr, 4, axis=0), 4, axis=1)
    maps = encode_wafer_channels(arr64)[None, ...]
    df = extract_polar_features(maps)
    vals = df.to_numpy()
    assert np.all(np.isfinite(vals))

    rad_vals = df[[f"radial_bin_{k}" for k in range(10)]].to_numpy()
    assert np.all((rad_vals >= 0.0) & (rad_vals <= 1.0))

    ang_sum = float(df[[f"angular_sector_{m}" for m in range(16)]].to_numpy().sum())
    has_fails = bool((maps[0, 1] > 0).any())
    if has_fails:
        assert np.isclose(ang_sum, 1.0, atol=1e-5)
    else:
        assert ang_sum == 0.0
