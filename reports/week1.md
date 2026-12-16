# Week 1 Report — Fab Telemetry Alignment, Polar Geometry & Context Build

## Summary
Built the Week 1 data engineering and applied-maths pipeline linking real UCI SECOM (`data/raw/secom.data`, 1,567 runs $\times$ 590 features; 116 constant columns, 28 columns $>50\%$ NaNs, 422 well-populated columns) with wafer map memmap storage and 14-step fab routing.

## Key Engineering Outcomes
- **Memmap Storage:** Resized wafer maps to `64x64` nearest-neighbour `uint8` (`[N, 3, 64, 64]`) in `data/processed/wafer_maps.npy` + `wafer_maps_index.parquet`, enforcing lot-disjoint 70/15/15 splits and holding `Near-full` + `Random` exclusively in `zero_day`.
- **Polar Wafer Geometry:** Implemented vectorised `RadialDensityExtractor`, `AngularHistogramExtractor` (16 sectors, `atan2(0, -1) = pi` in sector 15), and `LinenessExtractor`, verified with Hypothesis property tests and Section 5.1 edge cases.
- **Clock-Skew & Telemetry Alignment:** Cross-correlation skew estimation ($\tau \in [-120\text{ s}, +120\text{ s}]$) before `pd.merge_asof(..., by="chamber_id", tolerance=30s)`, $\le 30\text{ s}$ forward-fill with explicit missing flags (never zero-filled), 15-min rolling RF CV, pressure z-scores, hours since wet clean, and 48-D `wafer_sensor_summary.parquet` (0 banned `iterrows`/`itertuples`/`apply(axis=1)` calls).

## Figures & Artifacts
- [radial_profiles.png](file:///c:/Users/acer/OneDrive/Desktop/internship/reports/figures/radial_profiles.png)
- [01_eda.ipynb](file:///c:/Users/acer/OneDrive/Desktop/internship/notebooks/01_eda.ipynb)
