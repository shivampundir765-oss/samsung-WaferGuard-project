"""Investigation state definition for the WaferGuard hypothesis-testing agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from waferguard.domain.descriptors import CohortStats, Suspect, VisionSignature
from waferguard.domain.schemas import EightDDossier


@dataclass(slots=True)
class InvestigationState:
    """Mutable state carried across OBSERVE -> HYPOTHESISE -> VERIFY -> RE-EVALUATE -> DRAFT."""

    case_id: str
    lot_id: str
    wafer_ids: list[str]
    detected_at_tool: str
    detected_ts: str
    vision_signatures: list[VisionSignature] = field(default_factory=list)
    dominant_signature: str = "none"
    novelty_score: float = 0.0
    is_novel: bool = False
    suspects: list[Suspect] = field(default_factory=list)
    cohort_results: list[CohortStats] = field(default_factory=list)
    hypothesis_scores: dict[str, float] = field(default_factory=dict)
    rag_hits: list[dict[str, Any]] = field(default_factory=list)
    dossier: EightDDossier | None = None
    audit_hash: str = ""
    loop_count: int = 0
    degraded_mode: bool = False
    trace: list[dict[str, Any]] = field(default_factory=list)
