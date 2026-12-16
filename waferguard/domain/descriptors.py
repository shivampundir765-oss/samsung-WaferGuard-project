"""Immutable domain descriptors using slotted dataclasses."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass(slots=True, frozen=True)
class RouteStep:
    """Single manufacturing step in a wafer lot's fab route."""

    step_seq: int
    step_name: str
    module: str
    chamber_id: str
    track_in_ts: datetime
    track_out_ts: datetime


@dataclass(slots=True, frozen=True)
class WaferLotDescriptor:
    """Immutable descriptor tying a lot to its memmap wafer rows and route."""

    lot_id: str
    product: str
    wafer_rows: tuple[int, ...]
    route: tuple[RouteStep, ...]
    test_ts: datetime


@dataclass(slots=True, frozen=True)
class Suspect:
    """Candidate upstream chamber proposed for cohort verification."""

    chamber_id: str
    module: str
    ts: datetime
    prior_score: float = 0.0


@dataclass(slots=True, frozen=True)
class CohortStats:
    """Telemetry and yield comparison over a chamber's time-window cohort."""

    chamber_id: str
    cohort_lots: int
    cohort_wafers: int
    signature_match_rate: float
    baseline_match_rate: float
    lift: float
    yield_delta_pts: float
    sensor_drift: dict[str, float]
    hours_since_wet_clean: float
    skew_corrected_s: float
    evidence_strength: str


@dataclass(slots=True, frozen=True)
class NoveltyVerdict:
    """Combined reconstruction + Mahalanobis novelty score for a wafer."""

    recon_mse: float
    mahalanobis: float
    score: float
    is_novel: bool


@dataclass(slots=True, frozen=True)
class VisionSignature:
    """Vision engine output for a single wafer map."""

    wafer_id: str
    predicted_class: str
    class_probs: dict[str, float]
    novelty: NoveltyVerdict
    radial_profile: tuple[float, ...]
    edge_ratio: float
    lineness: float
    gradcam_peak: tuple[int, int]
    severity_yield_loss_pct: float
