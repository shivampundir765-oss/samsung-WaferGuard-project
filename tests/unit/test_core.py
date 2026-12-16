"""Unit tests for core protocols, circuit breaker, audit hash chain, and domain gates."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from waferguard.config import Settings
from waferguard.core.audit import AuditIntegrityError, HashChainAuditLog
from waferguard.core.decorators import CircuitOpenError, circuit_breaker, immutable_audit_log, timed
from waferguard.core.protocols import LLMProvider, LLMResult, Message, ProviderFactory, ToolSpec
from waferguard.domain.descriptors import RouteStep, WaferLotDescriptor
from waferguard.domain.schemas import (
    ContainmentAction,
    EightDDossier,
    FalsifiedHypothesis,
    RootCause,
)


class _DummyProvider(LLMProvider):
    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        response_model: type[BaseModel] | None = None,
    ) -> LLMResult:
        return LLMResult(content="ok")


def test_provider_factory_register_and_create() -> None:
    ProviderFactory.register("dummy_test")(_DummyProvider)
    settings = Settings()
    # Bypass Literal validation on settings via object setattr for unit test
    object.__setattr__(settings, "llm_provider", "dummy_test")
    provider = ProviderFactory.create(settings)
    assert isinstance(provider, _DummyProvider)
    assert "dummy_test" in ProviderFactory.registered_keys()


def test_downstream_blame_gate_blocks_inspection_modules() -> None:
    for bad_mod in ("INSP", "METRO", "TEST"):
        with pytest.raises(ValidationError, match="detection tool"):
            EightDDossier(
                case_id="EXC-2026-1207-0042",
                d2_problem="Edge-Ring defect excursion detected across 9 of 25 wafers in lot.",
                d3_containment=[
                    ContainmentAction(
                        action="HOLD_LOTS",
                        target_chamber="ETCH-07B",
                        rationale="Prevent further excursion exposure.",
                    )
                ],
                d4_root_cause=RootCause(
                    chamber_id="INSP-11",
                    module=bad_mod,
                    confidence=0.9,
                    evidence_summary="Detected at end of line.",
                ),
                falsified_hypotheses=[
                    FalsifiedHypothesis(
                        chamber_id="CVD-03A",
                        evidence="Cohort lift 1.02x within baseline",
                        lift=1.02,
                    )
                ],
                d5_corrective=["Schedule wet clean and inspect focus ring"],
                citations=["SOP-ETCH-114"],
            )


def test_valid_eight_d_dossier_defaults_to_pending_approval() -> None:
    dossier = EightDDossier(
        case_id="EXC-2026-1207-0042",
        d2_problem="Edge-Ring defect excursion detected across 9 of 25 wafers in lot.",
        d3_containment=[
            ContainmentAction(
                action="HOLD_LOTS",
                target_chamber="ETCH-07B",
                rationale="Prevent further excursion exposure.",
            )
        ],
        d4_root_cause=RootCause(
            chamber_id="ETCH-07B",
            module="ETCH",
            confidence=0.86,
            evidence_summary="Cohort lift 4.1x and RF CV z=3.2 at 410 RF-hours.",
        ),
        falsified_hypotheses=[
            FalsifiedHypothesis(
                chamber_id="CVD-03A",
                evidence="Normal yield and baseline lift 1.02x",
                lift=1.02,
            )
        ],
        d5_corrective=["Replace focus ring and qualify chamber"],
        citations=["SOP-ETCH-114"],
    )
    assert dossier.status == "PENDING_APPROVAL"


def test_slots_dataclass_prevents_dynamic_attributes() -> None:
    step = RouteStep(
        step_seq=1,
        step_name="ETCH_POLY",
        module="ETCH",
        chamber_id="ETCH-07B",
        track_in_ts=datetime(2026, 12, 1, tzinfo=UTC),
        track_out_ts=datetime(2026, 12, 1, 2, tzinfo=UTC),
    )
    lot = WaferLotDescriptor(
        lot_id="LOT-46213",
        product="DRAM-A",
        wafer_rows=(0, 1, 2),
        route=(step,),
        test_ts=datetime(2026, 12, 1, 10, tzinfo=UTC),
    )
    assert lot.lot_id == "LOT-46213"
    with pytest.raises((AttributeError, TypeError)):
        lot.extra_field = 123  # type: ignore[attr-defined]


def test_circuit_breaker_transitions_closed_open_half_open_closed() -> None:
    now = [0.0]

    def fake_clock() -> float:
        return now[0]

    should_fail = [True]

    @circuit_breaker(failure_threshold=3, recovery_s=30.0, clock=fake_clock)
    def flaky_call() -> str:
        if should_fail[0]:
            raise RuntimeError("upstream down")
        return "ok"

    assert flaky_call.state() == "CLOSED"  # type: ignore[attr-defined]
    for _ in range(3):
        with pytest.raises(RuntimeError):
            flaky_call()
    assert flaky_call.state() == "OPEN"  # type: ignore[attr-defined]

    with pytest.raises(CircuitOpenError):
        flaky_call()

    now[0] = 31.0
    assert flaky_call.state() == "HALF_OPEN"  # type: ignore[attr-defined]
    should_fail[0] = False
    assert flaky_call() == "ok"
    assert flaky_call.state() == "CLOSED"  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_async_circuit_breaker_and_timed() -> None:
    @timed(budget_ms=500.0)
    @circuit_breaker(failure_threshold=2, recovery_s=10.0)
    async def async_ok(x: int) -> int:
        return x * 2

    assert await async_ok(21) == 42
    assert len(async_ok.latencies_ms) == 1  # type: ignore[attr-defined]


def test_hash_chain_audit_log_detects_tampering(tmp_path: Path) -> None:
    log_file = tmp_path / "audit.jsonl"

    @immutable_audit_log(event="tool_call", log_path=log_file)
    def sample_tool(case_id: str, value: int) -> dict[str, int]:
        return {"doubled": value * 2}

    sample_tool(case_id="EXC-2026-0001-0001", value=5)
    sample_tool(case_id="EXC-2026-0001-0001", value=7)

    audit = HashChainAuditLog(log_file)
    assert audit.verify_chain() is True

    # Tamper with line 1 payload
    lines = log_file.read_text(encoding="utf-8").splitlines()
    rec0 = json.loads(lines[0])
    rec0["duration_ms"] = 9999.0
    lines[0] = json.dumps(rec0)
    log_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(AuditIntegrityError, match="Tampered record"):
        audit.verify_chain()
