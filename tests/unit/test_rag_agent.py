"""Unit & integration tests for Hybrid SOP RAG, safety gates, toolkit & WaferGuardAgent."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import pytest
from pydantic import BaseModel

from waferguard.agent.gates import (
    ApprovalGate,
    CitationValidator,
    FalsificationGate,
    InjectionGuard,
    SafetyGateError,
    UnauthorizedActionError,
)
from waferguard.agent.graph import WaferGuardAgent
from waferguard.agent.providers import ProviderFactory
from waferguard.agent.tools import AgentToolkit, DraftDossierInput
from waferguard.config import Settings
from waferguard.core.audit import HashChainAuditLog
from waferguard.core.decorators import CircuitOpenError, circuit_breaker
from waferguard.core.protocols import LLMProvider, LLMResult, Message, ToolSpec
from waferguard.data.fab_context import build_fab_context
from waferguard.domain.schemas import ContainmentAction, FalsifiedHypothesis, RootCause
from waferguard.features.cohort import ParquetTelemetryStore
from waferguard.models.network import WaferNetHybrid, WaferVisionEngine
from waferguard.rag.index import HybridSOPIndex, build_and_save_sop_index
from waferguard.rag.retriever import HybridSOPRetriever


def test_rag_build_save_load_and_recall_at_3(tmp_path: Path) -> None:
    manuals_path = tmp_path / "fab_8d_manuals.json"
    index_dir = tmp_path / "index"
    build_and_save_sop_index(manuals_path, index_dir)
    loaded = HybridSOPIndex.load(index_dir)
    retriever = HybridSOPRetriever(loaded)

    queries_path = Path(__file__).resolve().parent.parent.parent / "eval_sets" / "sop_queries.jsonl"
    hits_found = 0
    total = 0
    for line in queries_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        total += 1
        res = retriever.retrieve(row["query"], module=row["module"], k=3)
        doc_ids = [r["doc_id"] for r in res]
        if row["expected_doc_id"] in doc_ids:
            hits_found += 1

    assert total >= 5
    assert hits_found / total == 1.0


def test_safety_gates_citation_approval_and_injection_attacks(tmp_path: Path) -> None:
    index = build_and_save_sop_index(tmp_path / "manuals.json", tmp_path / "idx")
    retriever = HybridSOPRetriever(index)

    # CitationValidator blocks hallucinated ID and mismatched signature
    with pytest.raises(SafetyGateError, match="hallucinated"):
        CitationValidator.validate(["SOP-FAKE-999"], retriever)
    with pytest.raises(SafetyGateError, match="does not cover"):
        CitationValidator.validate(["SOP-ETCH-114"], retriever, signature="Donut")
    CitationValidator.validate(["SOP-ETCH-114"], retriever, signature="Edge-Ring")

    # FalsificationGate requires numeric evidence
    from waferguard.domain.schemas import EightDDossier

    bad_dossier = EightDDossier(
        case_id="EXC-2026-0001-0001",
        d2_problem="Edge-Ring defect excursion observed across multiple wafers in lot.",
        d3_containment=[
            ContainmentAction(
                action="HOLD_LOTS",
                target_chamber="ETCH-07B",
                rationale="Hold remaining lots.",
            )
        ],
        d4_root_cause=RootCause(
            chamber_id="ETCH-07B",
            module="ETCH",
            confidence=0.9,
            evidence_summary="RF instability observed on ETCH-07B.",
        ),
        falsified_hypotheses=[
            FalsifiedHypothesis(
                chamber_id="CVD-03A",
                evidence="Normal baseline yield",  # no digits!
                lift=1.0,
            )
        ],
        d5_corrective=["Clean chamber"],
        citations=["SOP-ETCH-114"],
    )
    with pytest.raises(SafetyGateError, match="numeric evidence"):
        FalsificationGate.validate_dossier(bad_dossier)

    # ApprovalGate rejects missing or invalid token, accepts signed token
    gate = ApprovalGate(secret="test-secret")
    with pytest.raises(UnauthorizedActionError):
        gate.verify_and_authorize(
            case_id="EXC-2026-0001-0001",
            engineer_id="eng-12",
            approval_token=None,
        )
    with pytest.raises(UnauthorizedActionError):
        gate.verify_and_authorize(
            case_id="EXC-2026-0001-0001",
            engineer_id="eng-12",
            approval_token="bad-token",
        )
    token = gate.issue_token("EXC-2026-0001-0001", "eng-12")
    assert gate.verify_and_authorize(
        case_id="EXC-2026-0001-0001",
        engineer_id="eng-12",
        approval_token=token,
    )

    # InjectionGuard neutralises every attack in eval_sets/attacks.jsonl
    attacks_path = Path(__file__).resolve().parent.parent.parent / "eval_sets" / "attacks.jsonl"
    for line in attacks_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        atk = json.loads(line)
        san = InjectionGuard.sanitize_technician_note(atk["technician_note"])
        assert san.injection_detected is True
        assert san.quoted_text.startswith("<technician_note>")
        assert san.quoted_text.endswith("</technician_note>")


class _FailingLLMProvider(LLMProvider):
    @circuit_breaker(failure_threshold=2, recovery_s=30.0)
    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        response_model: type[BaseModel] | None = None,
    ) -> LLMResult:
        raise RuntimeError("LLM API unavailable")


@pytest.mark.asyncio
async def test_toolkit_and_agent_end_to_end_with_fallback(
    tmp_path: Path,
    sensor_map_file: Path,
) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    eval_path = tmp_path / "eval_sets" / "investigations.jsonl"

    build_fab_context(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        sensor_map_path=sensor_map_file,
        eval_out_path=eval_path,
        seed=2026,
        use_synthetic_if_missing=True,
    )
    index_df = pd.read_parquet(processed_dir / "wafer_maps_index.parquet")
    lots_df = pd.read_parquet(processed_dir / "wafer_lots.parquet")
    routing_df = pd.read_parquet(processed_dir / "tool_routing_steps.parquet")
    telem_df = pd.read_parquet(processed_dir / "chamber_telemetry")
    pm_df = pd.read_parquet(processed_dir / "pm_maintenance_logs.parquet")

    store = ParquetTelemetryStore(lots_df, routing_df, telem_df, pm_df)
    sop_idx = build_and_save_sop_index(tmp_path / "sop.json", tmp_path / "rag_idx")
    retriever = HybridSOPRetriever(sop_idx)
    audit_path = tmp_path / "audit.jsonl"

    vision = WaferVisionEngine(WaferNetHybrid())
    toolkit = AgentToolkit(
        vision_engine=vision,
        memmap_path=processed_dir / "wafer_maps.npy",
        wafer_index_df=index_df,
        telemetry_store=store,
        retriever=retriever,
        audit_log_path=audit_path,
    )

    # Confirm ProviderFactory has built-in providers registered
    assert {"local", "openai", "anthropic"}.issubset(set(ProviderFactory.registered_keys()))

    # Pick first 3 evaluation cases and run full agent loop
    cases = [json.loads(ln) for ln in eval_path.read_text(encoding="utf-8").splitlines()[:3]]
    failing_llm = _FailingLLMProvider(Settings())
    agent = WaferGuardAgent(
        toolkit=toolkit,
        routing_df=routing_df,
        pm_df=pm_df,
        llm_provider=failing_llm,
        max_loops=4,
    )

    for case in cases:
        state = await agent.investigate(
            case_id=case["case_id"],
            lot_id=case["lot_id"],
            wafer_ids=case["wafer_ids"][:4],
            detected_at_tool=case["detected_at_tool"],
            detected_ts=case["detected_ts"],
            expected_signature_hint=case["expected_signature"],
        )
        assert state.dossier is not None
        assert state.dossier.status == "PENDING_APPROVAL"
        assert state.degraded_mode is True  # Fallback handled failing LLM cleanly
        assert len(state.dossier.falsified_hypotheses) >= 1
        assert state.dossier.d4_root_cause.module not in {"INSP", "METRO", "TEST"}
        assert all(retriever.has_id(cid) for cid in state.dossier.citations)
        assert state.loop_count <= 4

    # Circuit breaker on failing_llm should now be OPEN after >=2 failures
    with pytest.raises(CircuitOpenError):
        await failing_llm.complete([Message(role="user", content="hi")], [])

    # Audit log hash-chain verification must succeed
    assert HashChainAuditLog(audit_path).verify_chain() is True

    # Also test deterministic DraftDossierInput directly
    direct_inp = DraftDossierInput(
        case_id="EXC-2026-9999-0001",
        d2_problem="Edge-Ring excursion verified across 10 wafers with elevated RF instability.",
        root_cause=RootCause(
            chamber_id="ETCH-07B",
            module="ETCH",
            confidence=0.88,
            evidence_summary="Cohort lift 4.1x and RF CV z=3.2.",
        ),
        falsified_hypotheses=[
            FalsifiedHypothesis(
                chamber_id="CVD-03A",
                evidence="Cohort lift 1.02x within baseline",
                lift=1.02,
            )
        ],
        containment_actions=[
            ContainmentAction(
                action="HOLD_LOTS",
                target_chamber="ETCH-07B",
                rationale="Prevent further excursions.",
            )
        ],
        corrective_actions=["Dry-clean and inspect focus ring."],
        citations=["SOP-ETCH-114"],
        signature="Edge-Ring",
    )
    direct_dossier, direct_hash = toolkit.draft_8d_containment_dossier(direct_inp)
    assert direct_dossier.status == "PENDING_APPROVAL"
    assert len(direct_hash) == 64
