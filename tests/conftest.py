"""Shared pytest fixtures for WaferGuard tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from waferguard.data.fab_context import generate_synthetic_wafer_df


@pytest.fixture(scope="session")
def synthetic_wafer_df() -> pd.DataFrame:
    """Small deterministic synthetic wafer dataframe for unit tests."""
    return generate_synthetic_wafer_df(n_lots=27, wafers_per_lot=4, seed=2026)


@pytest.fixture()
def sensor_map_file() -> Path:
    """Return path to repository sensor_map.yaml."""
    return Path(__file__).resolve().parent.parent / "configs" / "sensor_map.yaml"
