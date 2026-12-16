"""Cross-correlation clock-skew estimation between MES PM logs and tool telemetry."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd


def estimate_clock_skew_seconds(
    pm_end_times: pd.Series,
    telemetry_ts: pd.Series,
    pressure_signal: pd.Series,
    *,
    max_lag_s: int = 120,
    step_s: int = 10,
) -> float:
    """Estimate offset* = argmax_tau sum_t m_PM(t) * s(t + tau) for tau in [-max_lag_s, +max_lag_s].

    A positive offset means the tool clock is ahead of MES by offset* seconds;
    subtracting offset* from tool timestamps aligns them to MES time.
    """
    if pm_end_times.empty or telemetry_ts.empty or len(pressure_signal) < 3:
        return 0.0

    ts_ns = pd.to_datetime(telemetry_ts, utc=True).astype("int64").to_numpy()
    sig = pd.to_numeric(pressure_signal, errors="coerce").to_numpy(dtype=np.float64)
    order = np.argsort(ts_ns)
    ts_s = ts_ns[order] / 1e9
    sig = sig[order]

    # Absolute first-difference step signal s(t); interpolate isolated NaNs for step diff
    valid = np.isfinite(sig)
    if valid.sum() < 3:
        return 0.0
    sig_interp = np.interp(ts_s, ts_s[valid], sig[valid])
    step_mag = np.abs(np.diff(sig_interp, prepend=sig_interp[0]))
    # Emphasise sharp PM pressure steps over baseline noise
    med = float(np.median(step_mag))
    mad = float(np.median(np.abs(step_mag - med))) + 1e-6
    step_z = np.maximum((step_mag - med) / mad - 1.5, 0.0)

    pm_s = pd.to_datetime(pm_end_times, utc=True).astype("int64").to_numpy() / 1e9
    lags = np.arange(-max_lag_s, max_lag_s + step_s, step_s, dtype=np.float64)

    # Vectorised cross-correlation over PM events x candidate lags via searchsorted / linear interp
    t_min, t_max = ts_s[0], ts_s[-1]
    query_times = pm_s[:, None] + lags[None, :]  # [n_pm, n_lags]
    in_bounds = (query_times >= t_min) & (query_times <= t_max)
    sampled = np.where(in_bounds, np.interp(query_times, ts_s, step_z), 0.0)
    scores: npt.NDArray[np.float64] = sampled.sum(axis=0)

    if float(scores.max()) <= 0.0:
        return 0.0
    best_idx = int(np.argmax(scores))
    return float(lags[best_idx])


def correct_chamber_clock_skew(
    telemetry_df: pd.DataFrame,
    pm_df: pd.DataFrame,
    *,
    signal_col: str = "CHMBR_PRESS_mTorr",
    max_lag_s: int = 120,
    step_s: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate per-chamber clock skew and return skew-corrected telemetry + skew table."""
    df = telemetry_df.copy()
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    pm_clean = pm_df.copy()
    pm_clean["end_ts"] = pd.to_datetime(pm_clean["end_ts"], utc=True)

    skew_rows: list[dict[str, object]] = []
    offsets_by_chamber: dict[str, float] = {}

    for chamber_id, grp in df.groupby("chamber_id", observed=True):
        cid = str(chamber_id)
        pm_sub = pm_clean.loc[pm_clean["chamber_id"].astype(str) == cid, "end_ts"]
        offset_s = estimate_clock_skew_seconds(
            pm_sub,
            grp["ts"],
            grp[signal_col],
            max_lag_s=max_lag_s,
            step_s=step_s,
        )
        offsets_by_chamber[cid] = offset_s
        skew_rows.append({"chamber_id": cid, "estimated_skew_s": offset_s})

    offset_series = df["chamber_id"].astype(str).map(offsets_by_chamber).fillna(0.0)
    df["ts"] = df["ts"] - pd.to_timedelta(offset_series, unit="s")
    df = df.sort_values(["chamber_id", "ts"]).reset_index(drop=True)
    return df, pd.DataFrame(skew_rows)
