"""Unit tests for clock-skew estimation, merge_asof alignment, telemetry features & cohort."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from waferguard.core.concurrency import extract_memmap_parallel, investigate_cohorts
from waferguard.data.fab_context import build_fab_context
from waferguard.data.validation import (
    PMMaintenanceLogsSchema,
    ToolRoutingStepsSchema,
    WaferLotsSchema,
)
from waferguard.domain.descriptors import Suspect
from waferguard.features.cohort import ParquetTelemetryStore
from waferguard.features.polar import extract_polar_features
from waferguard.features.skew import estimate_clock_skew_seconds
from waferguard.features.telemetry import (
    align_routing_to_telemetry,
    downcast_dataframe,
    handle_sensor_dropouts,
    run_telemetry_pipeline,
)


def test_skew_estimation_recovers_hand_built_offset_within_10s() -> None:
    true_offset_s = 70.0  # tool clock ahead by +70 s
    base = pd.date_range("2026-11-01T00:00:00Z", periods=120, freq="10s")
    pm_mes_times = pd.Series([base[30], base[80]])

    # Tool records PM pressure step at (pm_mes + 70s)
    pressure = np.full(len(base), 45.0, dtype=np.float64)
    tool_ts = base + pd.Timedelta(seconds=true_offset_s)
    for pm_t in pm_mes_times:
        step_mask = (tool_ts >= pm_t + pd.Timedelta(seconds=true_offset_s)) & (
            tool_ts <= pm_t + pd.Timedelta(seconds=true_offset_s + 60)
        )
        pressure[step_mask] += 20.0

    est = estimate_clock_skew_seconds(pm_mes_times, pd.Series(tool_ts), pd.Series(pressure))
    assert abs(est - true_offset_s) <= 10.0


def test_merge_asof_drops_outside_tolerance_and_dropouts_never_zero_fill() -> None:
    t0 = pd.Timestamp("2026-11-01T01:00:00Z")
    routing = pd.DataFrame(
        {
            "lot_id": ["L1", "L2"],
            "chamber_id": ["ETCH-07B", "ETCH-07B"],
            "track_out_ts": [t0, t0 + pd.Timedelta(minutes=10)],
        }
    )
    # Second telemetry point is 120s away -> outside 30s tolerance
    telem = pd.DataFrame(
        {
            "chamber_id": ["ETCH-07B", "ETCH-07B"],
            "ts": [t0 + pd.Timedelta(seconds=10), t0 + pd.Timedelta(minutes=12)],
            "RF_FWD_PWR_W": [1200.0, np.nan],
        }
    )
    aligned, dropped = align_routing_to_telemetry(routing, telem, tolerance=pd.Timedelta("30s"))
    assert dropped == 1
    assert pd.isna(aligned.loc[1, "ts"])

    # Dropouts > 30s (more than 3 consecutive 10s samples) stay NaN with missing flag
    long_telem = pd.DataFrame(
        {
            "chamber_id": ["ETCH-07B"] * 6,
            "ts": pd.date_range(t0, periods=6, freq="10s"),
            "RF_FWD_PWR_W": [1200.0, np.nan, np.nan, np.nan, np.nan, 1210.0],
        }
    )
    filled = handle_sensor_dropouts(long_telem, sensor_cols=("RF_FWD_PWR_W",), ffill_limit=3)
    assert bool(filled.loc[4, "RF_FWD_PWR_W_missing"]) is True
    assert pd.isna(filled.loc[4, "RF_FWD_PWR_W"])


def test_downcast_dataframe_achieves_memory_saving() -> None:
    n = 2000
    df = pd.DataFrame(
        {
            "chamber_id": np.where(np.arange(n) % 2 == 0, "ETCH-07B", "CVD-03A"),
            "module": np.where(np.arange(n) % 2 == 0, "ETCH", "CVD"),
            "val1": np.linspace(0.0, 1.0, n, dtype=np.float64),
            "val2": np.linspace(10.0, 20.0, n, dtype=np.float64),
            "step_seq": np.ones(n, dtype=np.int64),
        }
    )
    _, report = downcast_dataframe(df)
    assert report.reduction_pct >= 60.0


@pytest.mark.asyncio
async def test_end_to_end_fab_context_telemetry_and_concurrent_cohort(
    tmp_path: Path,
    sensor_map_file: Path,
) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    eval_path = tmp_path / "eval_sets" / "investigations.jsonl"

    summary = build_fab_context(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        sensor_map_path=sensor_map_file,
        eval_out_path=eval_path,
        seed=2026,
        use_synthetic_if_missing=True,
    )
    assert summary["n_wafers"] > 0
    assert eval_path.exists()

    lots_df = pd.read_parquet(processed_dir / "wafer_lots.parquet")
    routing_df = pd.read_parquet(processed_dir / "tool_routing_steps.parquet")
    pm_df = pd.read_parquet(processed_dir / "pm_maintenance_logs.parquet")
    WaferLotsSchema.validate(lots_df)
    ToolRoutingStepsSchema.validate(routing_df)
    PMMaintenanceLogsSchema.validate(pm_df)

    telem_stats = run_telemetry_pipeline(processed_dir)
    assert telem_stats["rows_summary"] == summary["n_wafers"]
    sensor_summary = pd.read_parquet(processed_dir / "wafer_sensor_summary.parquet")
    # wafer_id + lot_id + severity_yield_loss_pct + 48 sensor features = 51 columns
    assert sensor_summary.shape[1] == 51

    # Parallel memmap polar feature extraction
    index_df = pd.read_parquet(processed_dir / "wafer_maps_index.parquet")
    polar_df = extract_memmap_parallel(
        processed_dir / "wafer_maps.npy",
        n_rows=len(index_df),
        extractor_fn=extract_polar_features,
        chunk=256,
        max_workers=2,
    )
    assert len(polar_df) == len(index_df)

    # Concurrent cohort lookup via asyncio.TaskGroup
    telem_df = pd.read_parquet(processed_dir / "chamber_telemetry")
    store = ParquetTelemetryStore(lots_df, routing_df, telem_df, pm_df)
    sample_steps = routing_df.iloc[:3]
    suspects = [
        Suspect(
            chamber_id=str(row.chamber_id),
            module=str(row.module),
            ts=pd.Timestamp(row.track_out_ts).floor("us").to_pydatetime(),
        )
        for row in sample_steps.itertuples(index=False)
    ]
    cohorts = await investigate_cohorts(store, suspects, window=timedelta(hours=4))
    assert len(cohorts) == 3
    assert all(c.cohort_lots >= 1 for c in cohorts)
