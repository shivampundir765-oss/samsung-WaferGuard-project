"""Pydantic v2 schemas and safety-gate validators for 8D containment dossiers."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

DOWNSTREAM_MODULES: frozenset[str] = frozenset({"INSP", "METRO", "TEST"})


class RootCause(BaseModel):
    """Identified upstream process chamber and supporting evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chamber_id: str = Field(min_length=2)
    module: str = Field(min_length=2)
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_summary: str = Field(min_length=10)


class ContainmentAction(BaseModel):
    """Recommended containment or maintenance action (never auto-executed)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action: Literal["HOLD_LOTS", "DRY_CLEAN", "WET_CLEAN", "INSPECT_FOCUS_RING", "MONITOR"]
    target_chamber: str = Field(min_length=2)
    rationale: str = Field(min_length=5)


class FalsifiedHypothesis(BaseModel):
    """Competing upstream hypothesis refuted with numeric cohort telemetry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chamber_id: str = Field(min_length=2)
    evidence: str = Field(min_length=5)
    lift: float = Field(ge=0.0)


class EightDDossier(BaseModel):
    """Auditable 8D containment dossier requiring human engineer approval."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str = Field(pattern=r"^EXC-\d{4}-\d{4}-\d{4}$")
    d2_problem: str = Field(min_length=40)
    d3_containment: list[ContainmentAction] = Field(min_length=1)
    d4_root_cause: RootCause
    falsified_hypotheses: list[FalsifiedHypothesis] = Field(min_length=1)
    d5_corrective: list[str] = Field(min_length=1)
    citations: list[str] = Field(min_length=1)
    status: Literal["PENDING_APPROVAL", "APPROVED", "REJECTED"] = "PENDING_APPROVAL"

    @field_validator("d4_root_cause")
    @classmethod
    def not_downstream(cls, v: RootCause) -> RootCause:
        """DownstreamBlameGate: inspection/metrology/test tools cannot be named root cause."""
        if v.module.upper() in DOWNSTREAM_MODULES:
            raise ValueError("detection tool cannot be named as root cause")
        return v
