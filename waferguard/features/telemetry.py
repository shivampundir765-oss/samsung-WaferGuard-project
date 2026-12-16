"""Vectorised Pandas telemetry alignment, missing flags, drift features, and downcasting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import structlog

from waferguard.features.skew import correct_chamber_clock_skew

logger = structlog.get_logger(__name__)

SENSOR_COLUMNS: tuple[str, ...] = (
    "RF_FWD_PWR_W",
    "RF_REFL_PWR_W",
    "CHMBR_PRESS_mTorr",
    "THROTTLE_VALVE_POS_pct",
    "ESC_TEMP_C",
    "HE_BACKSIDE_PRESS_Torr",
    "GAS_CF4_sccm",
    "GAS_O2_sccm",
    "SHOWERHEAD_TEMP_C",
    "HOTPLATE_Z1_C",
    "HOTPLATE_Z2_C",
    "HOTPLATE_Z3_C",
    "CMP_DOWNFORCE_psi",
    "CMP_PAD_TEMP_C",
    "ROBOT_ARM_VIB_g",
    "RF_HOURS",
)


@dataclass(slots=True, frozen=True)
class MemoryReport:
    """Memory usage before and after DataFrame downcasting."""

    bytes_before: int
    bytes_after: int
    reduction_pct: float


def downcast_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, MemoryReport]:
    """Downcast object IDs to category, float64 to float32, and int64 to int32/int16."""
    bytes_before = int(df.memory_usage(deep=True).sum())
    out = df.copy()

    for col in out.columns:
        dtype = out[col].dtype
        if pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype):
            if out[col].nunique(dropna=False) <= max(64, len(out) // 2):
                out[col] = out[col].astype("category")
        elif pd.api.types.is_float_dtype(dtype) and dtype != np.float32:
            out[col] = out[col].astype(np.float32)
        elif pd.api.types.is_integer_dtype(dtype) and dtype == np.int64:
            col_min = int(out[col].min()) if len(out) else 0
            col_max = int(out[col].max()) if len(out) else 0
            if col_min >= -32768 and col_max <= 32767:
                out[col] = out[col].astype(np.int16)
            else:
                out[col] = out[col].astype(np.int32)

    bytes_after = int(out.memory_usage(deep=True).sum())
    reduction_pct = 100.0 * (bytes_before - bytes_after) / bytes_before if bytes_before > 0 else 0.0
    return out, MemoryReport(
        bytes_before=bytes_before,
        bytes_after=bytes_after,
        reduction_pct=reduction_pct,
    )


def handle_sensor_dropouts(
    telemetry_df: pd.DataFrame,
    sensor_cols: tuple[str, ...] = SENSOR_COLUMNS,
    *,
    ffill_limit: int = 3,
) -> pd.DataFrame:
    """Forward-fill <= 30s (3 samples @ 10s), retain NaNs beyond 30s, add missing flags.

    Never zero-fills missing sensor values (Section 4.5).
    """
    df = telemetry_df.sort_values(["chamber_id", "ts"]).copy()
    present_cols = [c for c in sensor_cols if c in df.columns]
    grouped = df.groupby("chamber_id", observed=True)

    for col in present_cols:
        filled = grouped[col].ffill(limit=ffill_limit)
        df[col] = filled.astype(np.float32)
        df[f"{col}_missing"] = filled.isna()
    return df


def compute_telemetry_drift_features(
    telemetry_df: pd.DataFrame,
    pm_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute vectorised rolling RF stability, pressure z-scores, and hours since clean."""
    df = telemetry_df.copy()
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df.sort_values(["chamber_id", "ts"]).reset_index(drop=True)

    # 15-min rolling RF stability (std / mean) per chamber
    indexed = df.set_index("ts")
    rf_grouped = indexed.groupby("chamber_id", observed=True)["RF_FWD_PWR_W"]
    roll_mean = rf_grouped.rolling("15min", min_periods=1).mean().reset_index(level=0, drop=True)
    roll_std = (
        rf_grouped.rolling("15min", min_periods=1).std().fillna(0.0).reset_index(level=0, drop=True)
    )
    df["rf_fwd_cv_15m"] = np.where(
        roll_mean.to_numpy() > 1e-3,
        roll_std.to_numpy() / roll_mean.to_numpy(),
        0.0,
    ).astype(np.float32)

    # Chamber-normalised pressure z-score
    p_grp = df.groupby("chamber_id", observed=True)["CHMBR_PRESS_mTorr"]
    p_mean = p_grp.transform("mean")
    p_std = p_grp.transform("std").replace(0.0, 1.0).fillna(1.0)
    df["pressure_z"] = ((df["CHMBR_PRESS_mTorr"] - p_mean) / p_std).astype(np.float32)

    # Hotplate zone Z2 vs Z1/Z3 deviation (Donut bake-plate signature)
    if {"HOTPLATE_Z1_C", "HOTPLATE_Z2_C", "HOTPLATE_Z3_C"}.issubset(df.columns):
        outer_avg = 0.5 * (df["HOTPLATE_Z1_C"] + df["HOTPLATE_Z3_C"])
        df["hotplate_z2_delta"] = (df["HOTPLATE_Z2_C"] - outer_avg).astype(np.float32)

    # Hours since last WET_CLEAN via merge_asof on PM end_ts
    wet_mask = pm_df["pm_type"].astype(str) == "WET_CLEAN"
    wet_pms = pm_df.loc[wet_mask, ["chamber_id", "end_ts"]].copy()
    wet_pms["end_ts"] = pd.to_datetime(wet_pms["end_ts"], utc=True)
    wet_pms["chamber_id"] = wet_pms["chamber_id"].astype(str)
    wet_pms = wet_pms.sort_values("end_ts").reset_index(drop=True)

    df_for_pm = df[["chamber_id", "ts"]].copy()
    df_for_pm["chamber_id"] = df_for_pm["chamber_id"].astype(str)
    df_for_pm["orig_idx"] = np.arange(len(df_for_pm))
    df_for_pm = df_for_pm.sort_values("ts")

    if len(wet_pms) > 0:
        merged_pm = pd.merge_asof(
            df_for_pm,
            wet_pms.rename(columns={"end_ts": "last_wet_clean_ts"}),
            left_on="ts",
            right_on="last_wet_clean_ts",
            by="chamber_id",
            direction="backward",
        )
        merged_pm = merged_pm.sort_values("orig_idx")
        delta_h = (merged_pm["ts"] - merged_pm["last_wet_clean_ts"]).dt.total_seconds() / 3600.0
        df["hours_since_wet_clean"] = delta_h.fillna(df["RF_HOURS"]).astype(np.float32)
    else:
        df["hours_since_wet_clean"] = df["RF_HOURS"].astype(np.float32)

    return df


def align_routing_to_telemetry(
    routing_df: pd.DataFrame,
    telemetry_df: pd.DataFrame,
    *,
    tolerance: pd.Timedelta = pd.Timedelta("30s"),
) -> tuple[pd.DataFrame, int]:
    """Align tool routing step track_out_ts to chamber telemetry using pd.merge_asof.

    Logs and returns count of unmatched steps dropped outside tolerance.
    """
    steps = routing_df.copy()
    steps["track_out_ts"] = pd.to_datetime(steps["track_out_ts"], utc=True)
    steps["chamber_id"] = steps["chamber_id"].astype(str)
    steps = steps.sort_values("track_out_ts").reset_index(drop=True)

    telem = telemetry_df.copy()
    telem["ts"] = pd.to_datetime(telem["ts"], utc=True)
    telem["chamber_id"] = telem["chamber_id"].astype(str)
    telem = telem.sort_values("ts").reset_index(drop=True)

    aligned = pd.merge_asof(
        steps,
        telem,
        left_on="track_out_ts",
        right_on="ts",
        by="chamber_id",
        tolerance=tolerance,
        direction="nearest",
    )
    unmatched = int(aligned["ts"].isna().sum())
    if unmatched > 0:
        logger.warning(
            "merge_asof_tolerance_drops",
            dropped_steps=unmatched,
            total_steps=len(steps),
            tolerance_s=tolerance.total_seconds(),
        )
    return aligned, unmatched


def build_wafer_sensor_summary(
    wafer_index_df: pd.DataFrame,
    lots_df: pd.DataFrame,
    aligned_steps_df: pd.DataFrame,
    *,
    summary_dim: int = 48,
) -> pd.DataFrame:
    """Build 48-D lot/wafer sensor summary matrix + cross-chamber yield pivots."""
    # Cross-chamber yield pivot & normalised module yield transform
    lot_yield_map = lots_df.set_index("lot_id")["lot_yield"]
    steps_with_yield = aligned_steps_df.copy()
    steps_with_yield["lot_yield"] = steps_with_yield["lot_id"].astype(str).map(lot_yield_map)
    steps_with_yield["module_yield_mean"] = steps_with_yield.groupby("module", observed=True)[
        "lot_yield"
    ].transform("mean")
    steps_with_yield["yield_vs_module"] = (
        steps_with_yield["lot_yield"] - steps_with_yield["module_yield_mean"]
    ).astype(np.float32)

    numeric_features = [
        c
        for c in (
            "RF_FWD_PWR_W",
            "RF_REFL_PWR_W",
            "CHMBR_PRESS_mTorr",
            "THROTTLE_VALVE_POS_pct",
            "ESC_TEMP_C",
            "HE_BACKSIDE_PRESS_Torr",
            "GAS_CF4_sccm",
            "GAS_O2_sccm",
            "SHOWERHEAD_TEMP_C",
            "HOTPLATE_Z1_C",
            "HOTPLATE_Z2_C",
            "HOTPLATE_Z3_C",
            "CMP_DOWNFORCE_psi",
            "CMP_PAD_TEMP_C",
            "ROBOT_ARM_VIB_g",
            "RF_HOURS",
            "rf_fwd_cv_15m",
            "pressure_z",
            "hotplate_z2_delta",
            "hours_since_wet_clean",
            "yield_vs_module",
        )
        if c in steps_with_yield.columns
    ]

    # Aggregate mean and max across each lot's route steps (42 features) + 6 route/module pivots
    lot_agg = steps_with_yield.groupby("lot_id", observed=True)[numeric_features].agg(
        ["mean", "max"]
    )
    flat_cols = [
        f"{pair[0]}_{pair[1]}" if isinstance(pair, tuple) else str(pair)
        for pair in lot_agg.columns.to_flat_index()
    ]
    lot_agg.columns = pd.Index(flat_cols)

    module_pivot = steps_with_yield.pivot_table(
        index="lot_id",
        columns="module",
        values="rf_fwd_cv_15m",
        aggfunc="max",
        fill_value=0.0,
        observed=True,
    )
    module_pivot.columns = [f"mod_rf_cv_{c}" for c in module_pivot.columns]

    lot_matrix = pd.concat([lot_agg, module_pivot], axis=1).fillna(0.0).astype(np.float32)

    # Pad or slice deterministically to exact summary_dim = 48
    current_cols = list(lot_matrix.columns)
    if len(current_cols) < summary_dim:
        for idx in range(len(current_cols), summary_dim):
            lot_matrix[f"sensor_pad_{idx}"] = np.float32(0.0)
    elif len(current_cols) > summary_dim:
        lot_matrix = lot_matrix.iloc[:, :summary_dim]

    lot_matrix = lot_matrix.reset_index()
    lot_matrix["lot_id"] = lot_matrix["lot_id"].astype(str)

    wafers = wafer_index_df[["wafer_id", "lot_id", "fail_ratio"]].copy()
    wafers["lot_id"] = wafers["lot_id"].astype(str)
    wafers["severity_yield_loss_pct"] = (wafers["fail_ratio"] * 100.0).astype(np.float32)
    summary = wafers.merge(lot_matrix, on="lot_id", how="left")
    sensor_cols = [c for c in lot_matrix.columns if c != "lot_id"]
    summary[sensor_cols] = summary[sensor_cols].fillna(0.0).astype(np.float32)
    return summary.drop(columns=["fail_ratio"])


def run_telemetry_pipeline(processed_dir: Path) -> dict[str, object]:
    """Run full Week 1 telemetry alignment and feature pipeline on processed Parquet files."""
    wafer_index = pd.read_parquet(processed_dir / "wafer_maps_index.parquet")
    lots_df = pd.read_parquet(processed_dir / "wafer_lots.parquet")
    routing_df = pd.read_parquet(processed_dir / "tool_routing_steps.parquet")
    telemetry_df = pd.read_parquet(processed_dir / "chamber_telemetry")
    pm_df = pd.read_parquet(processed_dir / "pm_maintenance_logs.parquet")

    corrected, skew_table = correct_chamber_clock_skew(telemetry_df, pm_df)
    filled = handle_sensor_dropouts(corrected)
    drift_df = compute_telemetry_drift_features(filled, pm_df)
    aligned, dropped = align_routing_to_telemetry(routing_df, drift_df)
    summary = build_wafer_sensor_summary(wafer_index, lots_df, aligned)
    summary_dc, mem_report = downcast_dataframe(summary)
    summary_dc.to_parquet(processed_dir / "wafer_sensor_summary.parquet", index=False)
    skew_table.to_parquet(processed_dir / "clock_skew_estimates.parquet", index=False)

    return {
        "rows_summary": len(summary_dc),
        "dropped_asof": dropped,
        "memory_reduction_pct": round(mem_report.reduction_pct, 2),
        "skew_chambers": len(skew_table),
    }


if __name__ == "__main__":
    from waferguard.config import Settings

    settings = Settings()
    stats = run_telemetry_pipeline(settings.resolve_path(settings.processed_dir))
    print(stats)
