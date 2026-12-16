"""Week 1 Fab Context Builder: links wafer maps, routing, SECOM telemetry, PM logs & eval set."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import yaml

from waferguard.data.loaders import load_secom, load_wm811k, select_secom_standardised
from waferguard.data.wafer_maps import KNOWN_CLASSES, build_wafer_memmap

# 14-step standard fab route matching Section 4.4
STANDARD_ROUTE: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("LITHO_COAT", "LITHO", ("LITHO-01A", "LITHO-01B")),
    ("LITHO_EXP", "LITHO", ("LITHO-02A", "LITHO-02B")),
    ("LITHO_BAKE", "LITHO", ("LITHO-03A", "LITHO-03B", "LITHO-03C")),
    ("ETCH_POLY", "ETCH", ("ETCH-07A", "ETCH-07B", "ETCH-07C")),
    ("INSP_AFTER_ETCH", "INSP", ("INSP-01", "INSP-02")),
    ("CVD_OX", "CVD", ("CVD-03A", "CVD-03B", "CVD-03C")),
    ("ETCH_OX", "ETCH", ("ETCH-08A", "ETCH-08B", "ETCH-08C")),
    ("CVD_NIT", "CVD", ("CVD-04A", "CVD-04B")),
    ("CMP_OX", "CMP", ("CMP-01", "CMP-02")),
    ("ETCH_METAL", "ETCH", ("ETCH-09A", "ETCH-09B")),
    ("CVD_PASS", "CVD", ("CVD-05A", "CVD-05B")),
    ("CMP_W", "CMP", ("CMP-03", "CMP-04")),
    ("INSP_FINAL", "INSP", ("INSP-11", "INSP-12")),
    ("ELEC_TEST", "TEST", ("TEST-01", "TEST-02")),
)

SIGNATURE_TO_MODULE: dict[str, str] = {
    "Edge-Ring": "ETCH",
    "Edge-Loc": "ETCH",
    "Center": "CVD",
    "Donut": "LITHO",
    "Scratch": "CMP",
    "Loc": "CVD",
}


def generate_synthetic_wafer_df(
    n_lots: int = 40,
    wafers_per_lot: int = 8,
    seed: int = 2026,
) -> pd.DataFrame:
    """Generate deterministic synthetic wafer maps matching WM-811K schema for offline CI/dev."""
    rng = np.random.default_rng(seed)
    all_classes = [*KNOWN_CLASSES, "Near-full", "Random"]
    grid = 32
    cx = (grid - 1) / 2.0
    cy = (grid - 1) / 2.0
    yy, xx = np.mgrid[0:grid, 0:grid]
    rr = np.hypot(xx - cx, cy - yy) / (grid / 2.0 - 0.5)
    inside = rr <= 1.0

    rows: list[dict[str, object]] = []
    for lot_idx in range(n_lots):
        lot_name = f"LOT-{10000 + lot_idx}"
        cls = all_classes[lot_idx % len(all_classes)]
        for w_idx in range(1, wafers_per_lot + 1):
            wafer = np.where(inside, 1, 0).astype(np.uint8)
            if cls == "Edge-Ring":
                fail = inside & (rr >= 0.80)
            elif cls == "Edge-Loc":
                fail = inside & (rr >= 0.78) & (xx > cx + 4)
            elif cls == "Center":
                fail = inside & (rr <= 0.28)
            elif cls == "Donut":
                fail = inside & (rr >= 0.35) & (rr <= 0.62)
            elif cls == "Scratch":
                fail = inside & (np.abs((yy - cy) - 0.6 * (xx - cx)) <= 1.1)
            elif cls == "Loc":
                fail = inside & ((xx - (cx + 5)) ** 2 + (yy - (cy - 4)) ** 2 <= 9.0)
            elif cls == "Near-full":
                fail = inside & (rng.random((grid, grid)) < 0.78)
            elif cls == "Random":
                fail = inside & (rng.random((grid, grid)) < 0.25)
            else:
                fail = inside & (rng.random((grid, grid)) < 0.01)

            wafer[fail] = 2
            rows.append(
                {
                    "waferMap": wafer,
                    "dieSize": int(inside.sum()),
                    "lotName": lot_name,
                    "waferIndex": w_idx,
                    "failureType": cls,
                }
            )
    return pd.DataFrame(rows)


def _generate_secom_proxy(n_rows: int, n_cols: int, seed: int) -> npt.NDArray[np.float64]:
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 1.0, size=(n_rows, n_cols))


def build_fab_context(
    *,
    raw_dir: Path,
    processed_dir: Path,
    sensor_map_path: Path,
    eval_out_path: Path,
    seed: int = 2026,
    max_wm811k_rows: int | None = None,
    use_synthetic_if_missing: bool = True,
) -> dict[str, Any]:
    """Build complete Week 1 fab context package (memmap + Parquet tables + 60-case eval set)."""
    rng = np.random.default_rng(seed)
    processed_dir.mkdir(parents=True, exist_ok=True)
    eval_out_path.parent.mkdir(parents=True, exist_ok=True)

    with sensor_map_path.open("r", encoding="utf-8") as fh:
        sensor_cfg = yaml.safe_load(fh)

    if (raw_dir / "LSWMD.pkl").exists():
        raw_wafers, _ = load_wm811k(raw_dir, max_rows=max_wm811k_rows)
        raw_wafers = raw_wafers[raw_wafers["failureType"].notna()].reset_index(drop=True)
    elif use_synthetic_if_missing:
        raw_wafers = generate_synthetic_wafer_df(n_lots=120, wafers_per_lot=10, seed=seed)
    else:
        raise FileNotFoundError(f"LSWMD.pkl missing from {raw_dir}")

    if (raw_dir / "secom.data").exists() and (raw_dir / "secom_labels.data").exists():
        secom_x, _, _ = load_secom(raw_dir)
        secom_z = select_secom_standardised(secom_x, n_cols=14)
    else:
        secom_z = _generate_secom_proxy(1567, 14, seed=seed)

    memmap_path, index_path = build_wafer_memmap(
        raw_wafers,
        processed_dir,
        target_size=64,
        seed=seed,
        export_npz=True,
    )
    index_df = pd.read_parquet(index_path)

    # Build wafer_lots + tool_routing_steps over a 60-day calendar
    base_ts = pd.Timestamp("2026-10-01T00:00:00", tz="Asia/Seoul").tz_convert("UTC")
    lot_groups = index_df.groupby("lot_id", observed=True)

    lot_rows: list[dict[str, object]] = []
    step_rows: list[dict[str, object]] = []
    excursion_events: list[dict[str, object]] = []

    sorted_lots = sorted(lot_groups.groups.keys(), key=str)
    n_lots = len(sorted_lots)
    # Spread lots over 60 days
    lot_offsets_h = np.linspace(0.0, 60.0 * 24.0 - 60.0, max(n_lots, 1))

    for idx, lot_id_obj in enumerate(sorted_lots):
        lot_id = str(lot_id_obj)
        grp = lot_groups.get_group(lot_id_obj)
        n_wafers = min(25, len(grp))
        lot_yield = float(1.0 - grp["fail_ratio"].mean())
        mode_vals = grp["failure_type"].dropna().mode()
        dominant = str(mode_vals.iloc[0]) if len(mode_vals) else "none"
        med_dies = int(grp["die_count"].median())
        product = "DRAM-A" if med_dies < 400 else ("DRAM-B" if med_dies < 1200 else "LOGIC-C")

        t_cursor = base_ts + pd.Timedelta(hours=float(lot_offsets_h[idx]))
        start_ts = t_cursor
        root_family = SIGNATURE_TO_MODULE.get(dominant)
        root_chamber_id: str | None = None
        root_step_ts: pd.Timestamp | None = None

        for step_seq, (step_name, module, chamber_pool) in enumerate(STANDARD_ROUTE, start=1):
            chamber_id = chamber_pool[int(rng.integers(0, len(chamber_pool)))]
            dur_h = float(rng.uniform(2.0, 6.0))
            t_in = t_cursor
            t_out = t_cursor + pd.Timedelta(hours=dur_h)
            step_rows.append(
                {
                    "lot_id": lot_id,
                    "step_seq": step_seq,
                    "step_name": step_name,
                    "module": module,
                    "chamber_id": chamber_id,
                    "track_in_ts": t_in,
                    "track_out_ts": t_out,
                }
            )
            if root_family == module and root_chamber_id is None:
                root_chamber_id = chamber_id
                root_step_ts = t_out
            t_cursor = t_out

        lot_rows.append(
            {
                "lot_id": lot_id,
                "product": product,
                "n_wafers": n_wafers,
                "start_ts": start_ts,
                "test_ts": t_cursor,
                "lot_yield": np.float32(lot_yield),
                "dominant_pattern": dominant,
            }
        )
        if (
            root_chamber_id is not None
            and root_step_ts is not None
            and dominant in SIGNATURE_TO_MODULE
        ):
            excursion_events.append(
                {
                    "lot_id": lot_id,
                    "wafer_ids": grp["wafer_id"].astype(str).tolist()[:n_wafers],
                    "signature": dominant,
                    "root_cause_chamber": root_chamber_id,
                    "root_cause_module": root_family,
                    "root_step_ts": root_step_ts,
                    "detected_at_tool": "INSP-11",
                    "detected_ts": t_cursor.isoformat(),
                }
            )

    lots_df = pd.DataFrame(lot_rows)
    lots_df["lot_id"] = lots_df["lot_id"].astype(str)
    lots_df["product"] = lots_df["product"].astype("category")
    lots_df["dominant_pattern"] = lots_df["dominant_pattern"].astype("category")
    lots_df["n_wafers"] = lots_df["n_wafers"].astype(np.int8)

    routing_df = pd.DataFrame(step_rows)
    for cat_col in ("lot_id", "step_name", "module", "chamber_id"):
        routing_df[cat_col] = routing_df[cat_col].astype("category")
    routing_df["step_seq"] = routing_df["step_seq"].astype(np.int16)

    # Generate chamber_telemetry.parquet & pm_maintenance_logs.parquet
    all_chambers = sorted({c for _, _, pool in STANDARD_ROUTE for c in pool})
    # Emit 10-second samples over each chamber's active windows + PM transitions
    sensor_specs: dict[str, dict[str, Any]] = sensor_cfg["sensors"]
    sensor_names = list(sensor_specs.keys())

    telem_frames: list[pd.DataFrame] = []
    pm_rows: list[dict[str, object]] = []
    pm_counter = 1

    # Map excursion drift windows per chamber
    drift_by_chamber: dict[str, list[tuple[pd.Timestamp, str]]] = {c: [] for c in all_chambers}
    for ev in excursion_events:
        drift_by_chamber[str(ev["root_cause_chamber"])].append(
            (pd.Timestamp(str(ev["root_step_ts"])), str(ev["signature"]))
        )

    for c_idx, chamber_id in enumerate(all_chambers):
        # Tool clock skew in [-90, +90] seconds rounded to 10s
        skew_s = float(rng.integers(-9, 10) * 10)
        cham_steps = routing_df[routing_df["chamber_id"].astype(str) == chamber_id]
        if len(cham_steps) == 0:
            continue

        # Build dense 10-second samples +/- 30 min around each step and PM event
        t_points: list[pd.Timestamp] = []
        for ts_out in pd.to_datetime(cham_steps["track_out_ts"], utc=True):
            grid_ts = pd.date_range(
                ts_out - pd.Timedelta(minutes=20),
                ts_out + pd.Timedelta(minutes=10),
                freq="10s",
                tz="UTC",
            )
            t_points.extend(grid_ts.tolist())

        # Add 2 PM events per chamber with crisp pressure steps for skew estimation
        t_min = pd.to_datetime(cham_steps["track_in_ts"], utc=True).min()
        t_max = pd.to_datetime(cham_steps["track_out_ts"], utc=True).max()
        pm_span = max((t_max - t_min).total_seconds(), 7200.0)
        for p_k in range(2):
            pm_end = t_min + pd.Timedelta(seconds=(p_k + 1) * pm_span / 3.0)
            pm_start = pm_end - pd.Timedelta(minutes=30)
            pm_type = "WET_CLEAN" if p_k == 0 else "DRY_CLEAN"
            note = (
                "Replaced focus ring and verified RF match."
                if p_k == 0
                else "Standard seasoning complete."
            )
            pm_rows.append(
                {
                    "pm_id": f"PM-{chamber_id}-{pm_counter:03d}",
                    "chamber_id": chamber_id,
                    "pm_type": pm_type,
                    "start_ts": pm_start,
                    "end_ts": pm_end,
                    "parts_replaced": "focus_ring" if "ETCH" in chamber_id and p_k == 0 else None,
                    "technician_note": note,
                }
            )
            pm_counter += 1
            pm_grid = pd.date_range(
                pm_end - pd.Timedelta(minutes=5),
                pm_end + pd.Timedelta(minutes=5),
                freq="10s",
                tz="UTC",
            )
            t_points.extend(pm_grid.tolist())

        unique_ts = pd.DatetimeIndex(sorted(set(t_points)))
        n_t = len(unique_ts)
        secom_idx = (np.arange(n_t) + c_idx * 37) % len(secom_z)
        z_slice = secom_z[secom_idx]

        cham_data: dict[str, Any] = {
            "chamber_id": pd.Categorical([chamber_id] * n_t),
            # Apply tool clock skew to recorded telemetry timestamps
            "ts": unique_ts + pd.Timedelta(seconds=skew_s),
        }
        for s_idx, s_name in enumerate(sensor_names):
            spec = sensor_specs[s_name]
            vals = float(spec["setpoint"]) + float(spec["scale"]) * z_slice[:, s_idx]
            # 0.5% sensor dropout (Section 4.4)
            drop_mask = rng.random(n_t) < 0.005
            vals = np.where(drop_mask, np.nan, vals)
            cham_data[s_name] = vals.astype(np.float32)

        cham_data["CMP_PAD_TEMP_C"] = (
            48.0 + 0.5 * z_slice[:, 12] + rng.normal(0, 0.2, n_t)
        ).astype(np.float32)
        cham_data["RF_HOURS"] = np.linspace(40.0, 440.0, n_t, dtype=np.float32)

        # Inject PM pressure step aligned with MES PM end (in tool clock: pm_end + skew_s)
        pm_cham_ends = [
            pd.Timestamp(str(r["end_ts"])) for r in pm_rows if r["chamber_id"] == chamber_id
        ]
        for pm_end in pm_cham_ends:
            after_pm = cham_data["ts"] >= (pm_end + pd.Timedelta(seconds=skew_s))
            step_window = after_pm & (
                cham_data["ts"] <= (pm_end + pd.Timedelta(seconds=skew_s + 120))
            )
            cham_data["CHMBR_PRESS_mTorr"][step_window] += np.float32(18.0)

        # Inject drift signatures around root-cause events (in tool clock)
        for ev_ts, sig in drift_by_chamber[chamber_id]:
            ev_tool_ts = ev_ts + pd.Timedelta(seconds=skew_s)
            win = (cham_data["ts"] >= ev_tool_ts - pd.Timedelta(hours=2)) & (
                cham_data["ts"] <= ev_tool_ts + pd.Timedelta(hours=2)
            )
            if not np.any(win):
                continue
            if sig in ("Edge-Ring", "Edge-Loc"):
                cham_data["RF_FWD_PWR_W"][win] += rng.normal(0.0, 95.0, int(win.sum())).astype(
                    np.float32
                )
                cham_data["RF_HOURS"][win] = np.float32(415.0)
            elif sig == "Center":
                cham_data["SHOWERHEAD_TEMP_C"][win] += np.float32(12.0)
            elif sig == "Donut":
                cham_data["HOTPLATE_Z2_C"][win] += np.float32(1.4)
            elif sig == "Scratch":
                cham_data["CMP_DOWNFORCE_psi"][win] += np.float32(1.8)
                cham_data["ROBOT_ARM_VIB_g"][win] += np.float32(0.18)
            elif sig == "Loc":
                cham_data["CHMBR_PRESS_mTorr"][win] += np.float32(14.0)

        telem_frames.append(pd.DataFrame(cham_data))

    telemetry_df = pd.concat(telem_frames, ignore_index=True)
    pm_df = pd.DataFrame(pm_rows)
    pm_df["chamber_id"] = pm_df["chamber_id"].astype("category")
    pm_df["pm_type"] = pm_df["pm_type"].astype("category")

    # Persist Parquet tables
    lots_df.to_parquet(processed_dir / "wafer_lots.parquet", index=False)
    routing_df.to_parquet(processed_dir / "tool_routing_steps.parquet", index=False)
    pm_df.to_parquet(processed_dir / "pm_maintenance_logs.parquet", index=False)

    telem_dir = processed_dir / "chamber_telemetry"
    telem_dir.mkdir(parents=True, exist_ok=True)
    telemetry_df.to_parquet(
        telem_dir,
        index=False,
        partition_cols=["chamber_id"],
    )

    # Select 60 balanced investigation cases (or up to available)
    eval_cases: list[dict[str, Any]] = []
    by_sig: dict[str, list[dict[str, Any]]] = {}
    for ev in excursion_events:
        by_sig.setdefault(str(ev["signature"]), []).append(ev)

    target_per_sig = 10
    for sig, items in sorted(by_sig.items()):
        for item in items[:target_per_sig]:
            eval_cases.append(
                {
                    "case_id": f"EXC-2026-{len(eval_cases) + 1:04d}-0001",
                    "lot_id": item["lot_id"],
                    "wafer_ids": item["wafer_ids"],
                    "detected_at_tool": item["detected_at_tool"],
                    "detected_ts": item["detected_ts"],
                    "expected_signature": sig,
                    "expected_root_cause_chamber": item["root_cause_chamber"],
                    "expected_root_cause_module": item["root_cause_module"],
                }
            )

    with eval_out_path.open("w", encoding="utf-8") as fh:
        for case in eval_cases[:60]:
            fh.write(json.dumps(case) + "\n")

    return {
        "memmap_path": str(memmap_path),
        "n_wafers": len(index_df),
        "n_lots": len(lots_df),
        "n_routing_steps": len(routing_df),
        "n_telemetry_rows": len(telemetry_df),
        "n_pm_logs": len(pm_df),
        "n_eval_cases": min(len(eval_cases), 60),
    }


if __name__ == "__main__":
    from waferguard.config import Settings

    settings = Settings()
    summary = build_fab_context(
        raw_dir=settings.resolve_path(settings.raw_dir),
        processed_dir=settings.resolve_path(settings.processed_dir),
        sensor_map_path=settings.resolve_path(settings.sensor_map_path),
        eval_out_path=settings.resolve_path(Path("eval_sets/investigations.jsonl")),
        seed=settings.seed,
    )
    print(json.dumps(summary, indent=2))
