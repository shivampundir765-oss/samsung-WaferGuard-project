"""Pandera schemas validating processed fab context Parquet tables."""

from __future__ import annotations

import pandera.pandas as pa
from pandera.typing import Series


class WaferMapsIndexSchema(pa.DataFrameModel):
    """Schema for wafer_maps_index.parquet."""

    wafer_id: Series[str] = pa.Field(unique=True)
    row: Series[int] = pa.Field(ge=0)
    die_count: Series[int] = pa.Field(ge=0)
    fail_ratio: Series[float] = pa.Field(ge=0.0, le=1.0)
    orig_h: Series[int] = pa.Field(gt=0)
    orig_w: Series[int] = pa.Field(gt=0)

    class Config:
        coerce = True


class WaferLotsSchema(pa.DataFrameModel):
    """Schema for wafer_lots.parquet."""

    lot_id: Series[str] = pa.Field(unique=True)
    n_wafers: Series[int] = pa.Field(ge=1, le=25)
    lot_yield: Series[float] = pa.Field(ge=0.0, le=1.0)

    class Config:
        coerce = True


class ToolRoutingStepsSchema(pa.DataFrameModel):
    """Schema for tool_routing_steps.parquet."""

    lot_id: Series[str]
    step_seq: Series[int] = pa.Field(ge=1)
    step_name: Series[str]
    module: Series[str] = pa.Field(isin=["LITHO", "ETCH", "CVD", "CMP", "INSP", "TEST"])
    chamber_id: Series[str]

    class Config:
        coerce = True


class PMMaintenanceLogsSchema(pa.DataFrameModel):
    """Schema for pm_maintenance_logs.parquet."""

    pm_id: Series[str] = pa.Field(unique=True)
    chamber_id: Series[str]
    pm_type: Series[str] = pa.Field(
        isin=["DRY_CLEAN", "WET_CLEAN", "PART_SWAP", "SEASONING", "CALIBRATION"]
    )

    class Config:
        coerce = True
