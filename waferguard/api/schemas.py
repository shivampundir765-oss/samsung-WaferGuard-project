"""Pydantic request and response schemas for the FastAPI triage API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class CreateExcursionRequest(BaseModel):
    lot_id: str = Field(min_length=2)
    wafer_ids: list[str] = Field(min_length=1)
    detected_at_tool: str = Field(default="INSP-11", min_length=2)
    detected_ts: str
    expected_signature_hint: str | None = None


class CreateExcursionResponse(BaseModel):
    case_id: str
    status: Literal["INVESTIGATING"]
    stream_url: str


class ApproveDossierRequest(BaseModel):
    engineer_id: str = Field(min_length=2)
    approval_token: str | None = None
    decision: Literal["APPROVED", "REJECTED"] = "APPROVED"
    note: str = ""


class ApproveDossierResponse(BaseModel):
    case_id: str
    status: Literal["APPROVED", "REJECTED"]
    engineer_id: str
    audit_hash: str


class ExcursionStatusResponse(BaseModel):
    case_id: str
    status: str
    signature: dict[str, Any] | None = None
    root_cause: dict[str, Any] | None = None
    falsified: list[dict[str, Any]] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    recommended_actions: list[str] = Field(default_factory=list)
    requires_human_approval: bool = True
    degraded_mode: bool = False
    audit_hash: str = ""
    time_to_triage_s: float | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_version: str
    audit_chain_valid: bool
    circuit_breakers: dict[str, str]
