"""Pre-indexed Parquet + Pandas TelemetryStore implementation for cohort queries."""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

from waferguard.core.decorators import timed
from waferguard.domain.descriptors import CohortStats


class ParquetTelemetryStore:
    """Fast cohort lookup engine backed by in-memory indexed Pandas/Parquet tables."""

    def __init__(
        self,
        lots_df: pd.DataFrame,
        routing_df: pd.DataFrame,
        telemetry_df: pd.DataFrame,
        pm_df: pd.DataFrame,
        skew_map: dict[str, float] | None = None,
    ) -> None:
        self.lots_df = lots_df.copy()
        self.lots_df["lot_id"] = self.lots_df["lot_id"].astype(str)
        self.lots_indexed = self.lots_df.set_index("lot_id")

        self.routing_df = routing_df.copy()
        self.routing_df["lot_id"] = self.routing_df["lot_id"].astype(str)
        self.routing_df["chamber_id"] = self.routing_df["chamber_id"].astype(str)
        self.routing_df["track_out_ts"] = pd.to_datetime(self.routing_df["track_out_ts"], utc=True)

        self.telemetry_df = telemetry_df.copy()
        self.telemetry_df["chamber_id"] = self.telemetry_df["chamber_id"].astype(str)
        self.telemetry_df["ts"] = pd.to_datetime(self.telemetry_df["ts"], utc=True)

        self.pm_df = pm_df.copy()
        self.pm_df["chamber_id"] = self.pm_df["chamber_id"].astype(str)
        self.pm_df["end_ts"] = pd.to_datetime(self.pm_df["end_ts"], utc=True)

        self.skew_map = skew_map or {}
        self._baseline_fail_rate = float(
            (1.0 - self.lots_df["lot_yield"]).mean() if len(self.lots_df) else 0.05
        )
        self._baseline_yield = float(
            self.lots_df["lot_yield"].mean() if len(self.lots_df) else 0.95
        )

    @timed(budget_ms=400.0)
    async def cohort(
        self,
        chamber_id: str,
        center_ts: datetime,
        window: timedelta = timedelta(hours=4),
    ) -> CohortStats:
        """Query all lots passing through chamber_id within +/- window around center_ts."""
        center_utc = pd.Timestamp(center_ts)
        if center_utc.tzinfo is None:
            center_utc = center_utc.tz_localize("UTC")
        lo = center_utc - window
        hi = center_utc + window

        cham_steps = self.routing_df[
            (self.routing_df["chamber_id"] == chamber_id)
            & (self.routing_df["track_out_ts"] >= lo)
            & (self.routing_df["track_out_ts"] <= hi)
        ]
        lot_ids = cham_steps["lot_id"].unique().tolist()
        cohort_lots = self.lots_indexed.loc[self.lots_indexed.index.isin(lot_ids)]

        n_lots = len(cohort_lots)
        n_wafers = int(cohort_lots["n_wafers"].sum()) if n_lots else 0
        if n_lots > 0:
            defect_lots = int((cohort_lots["dominant_pattern"].astype(str) != "none").sum())
            match_rate = defect_lots / n_lots
            yield_delta_pts = float(
                (cohort_lots["lot_yield"].mean() - self._baseline_yield) * 100.0
            )
        else:
            match_rate = 0.0
            yield_delta_pts = 0.0

        baseline_rate = max(
            float((self.lots_df["dominant_pattern"].astype(str) != "none").mean()),
            1e-3,
        )
        lift = match_rate / baseline_rate

        # Chamber sensor z-scores in the window vs chamber baseline
        cham_telem = self.telemetry_df[self.telemetry_df["chamber_id"] == chamber_id]
        win_telem = cham_telem[(cham_telem["ts"] >= lo) & (cham_telem["ts"] <= hi)]
        sensor_drift: dict[str, float] = {}
        drift_cols = (
            "RF_FWD_PWR_W",
            "CHMBR_PRESS_mTorr",
            "HOTPLATE_Z2_C",
            "CMP_DOWNFORCE_psi",
            "ROBOT_ARM_VIB_g",
        )
        for col in drift_cols:
            if col in cham_telem.columns and len(win_telem) > 0:
                base_mean = float(cham_telem[col].mean())
                base_std = float(cham_telem[col].std()) or 1.0
                win_val = float(win_telem[col].mean())
                sensor_drift[col] = round((win_val - base_mean) / base_std, 3)

        hours_clean = (
            float(win_telem["RF_HOURS"].max())
            if "RF_HOURS" in win_telem.columns and len(win_telem)
            else 0.0
        )
        has_strong_drift = any(abs(v) >= 2.0 for v in sensor_drift.values())
        if lift >= 2.0 and has_strong_drift:
            strength = "STRONG"
        elif lift >= 1.5:
            strength = "MODERATE"
        else:
            strength = "WEAK"

        return CohortStats(
            chamber_id=chamber_id,
            cohort_lots=n_lots,
            cohort_wafers=n_wafers,
            signature_match_rate=round(match_rate, 3),
            baseline_match_rate=round(baseline_rate, 3),
            lift=round(lift, 2),
            yield_delta_pts=round(yield_delta_pts, 2),
            sensor_drift=sensor_drift,
            hours_since_wet_clean=round(hours_clean, 1),
            skew_corrected_s=float(self.skew_map.get(chamber_id, 0.0)),
            evidence_strength=strength,
        )
