"""FastAPI v1 routes, SSE investigation stream, approval gate, and simple HTML triage UI."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections.abc import AsyncIterator

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import HTMLResponse
from sse_starlette.sse import EventSourceResponse

from waferguard.agent.gates import UnauthorizedActionError
from waferguard.api.deps import CaseRecord, ServiceContainer
from waferguard.api.schemas import (
    ApproveDossierRequest,
    ApproveDossierResponse,
    CreateExcursionRequest,
    CreateExcursionResponse,
    ExcursionStatusResponse,
    HealthResponse,
)

router = APIRouter()


def _get_container(request: Request) -> ServiceContainer:
    container: ServiceContainer = request.app.state.container
    return container


async def _run_case_background(
    container: ServiceContainer,
    record: CaseRecord,
    req: CreateExcursionRequest,
) -> None:
    t0 = time.perf_counter()
    try:
        state = await container.agent.investigate(
            case_id=record.case_id,
            lot_id=req.lot_id,
            wafer_ids=req.wafer_ids,
            detected_at_tool=req.detected_at_tool,
            detected_ts=req.detected_ts,
            expected_signature_hint=req.expected_signature_hint,
        )
        elapsed_s = round(time.perf_counter() - t0, 3)
        dossier = state.dossier
        if dossier is None:
            record.status = "FAILED"
            record.payload = {"case_id": record.case_id, "status": "FAILED"}
        else:
            record.status = dossier.status
            record.payload = {
                "case_id": record.case_id,
                "status": dossier.status,
                "signature": {
                    "class": state.dominant_signature,
                    "novelty_score": state.novelty_score,
                    "is_novel": state.is_novel,
                },
                "root_cause": {
                    "chamber_id": dossier.d4_root_cause.chamber_id,
                    "module": dossier.d4_root_cause.module,
                    "confidence": dossier.d4_root_cause.confidence,
                },
                "falsified": [fh.model_dump() for fh in dossier.falsified_hypotheses],
                "citations": list(dossier.citations),
                "recommended_actions": [act.action for act in dossier.d3_containment],
                "requires_human_approval": True,
                "degraded_mode": state.degraded_mode,
                "audit_hash": state.audit_hash,
                "time_to_triage_s": elapsed_s,
            }
        record.events.extend(state.trace)
    except Exception as exc:
        record.status = "FAILED"
        record.payload = {"case_id": record.case_id, "status": "FAILED", "error": str(exc)}
        record.events.append({"step": "ERROR", "error": str(exc)})
    finally:
        record.done_event.set()


@router.post(
    "/v1/excursions",
    response_model=CreateExcursionResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def create_excursion(
    req: CreateExcursionRequest,
    request: Request,
) -> CreateExcursionResponse:
    """Open an excursion investigation and start async hypothesis testing."""
    container = _get_container(request)
    container.case_counter += 1
    case_id = f"EXC-2026-1207-{container.case_counter:04d}"
    record = CaseRecord(case_id=case_id, status="INVESTIGATING")
    container.cases[case_id] = record
    task = asyncio.create_task(_run_case_background(container, record, req))
    container.background_tasks.add(task)
    task.add_done_callback(container.background_tasks.discard)
    return CreateExcursionResponse(
        case_id=case_id,
        status="INVESTIGATING",
        stream_url=f"/v1/excursions/{case_id}/stream",
    )


@router.get("/v1/excursions/{case_id}", response_model=ExcursionStatusResponse)
async def get_excursion(case_id: str, request: Request) -> ExcursionStatusResponse:
    """Fetch current investigation status and 8D dossier summary."""
    container = _get_container(request)
    record = container.cases.get(case_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Case {case_id} not found")
    if record.payload is None:
        return ExcursionStatusResponse(case_id=case_id, status=record.status)
    return ExcursionStatusResponse(**record.payload)


@router.get("/v1/excursions/{case_id}/stream")
async def stream_excursion(case_id: str, request: Request) -> EventSourceResponse:
    """Stream investigation steps and final result via Server-Sent Events."""
    container = _get_container(request)
    record = container.cases.get(case_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Case {case_id} not found")

    async def event_generator() -> AsyncIterator[dict[str, str]]:
        await record.done_event.wait()
        for idx, ev in enumerate(record.events):
            yield {"event": "step", "id": str(idx), "data": json.dumps(ev)}
        yield {"event": "completed", "data": json.dumps(record.payload or {})}

    return EventSourceResponse(event_generator())


@router.post("/v1/dossiers/{case_id}/approve", response_model=ApproveDossierResponse)
async def approve_dossier(
    case_id: str,
    body: ApproveDossierRequest,
    request: Request,
) -> ApproveDossierResponse:
    """Engineer-in-the-loop approval endpoint requiring a signed HMAC token."""
    container = _get_container(request)
    record = container.cases.get(case_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Case {case_id} not found")

    try:
        container.approval_gate.verify_and_authorize(
            case_id=case_id,
            engineer_id=body.engineer_id,
            approval_token=body.approval_token,
        )
    except UnauthorizedActionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    record.status = body.decision
    if record.payload is not None:
        record.payload["status"] = body.decision

    digest = hashlib.sha256(
        json.dumps(body.model_dump(), sort_keys=True).encode("utf-8")
    ).hexdigest()
    audit_rec = container.audit_log.append(
        event="dossier_approval",
        function="POST /v1/dossiers/{case_id}/approve",
        case_id=case_id,
        validated_inputs={"engineer_id": body.engineer_id, "decision": body.decision},
        output_digest=digest,
        duration_ms=0.0,
    )
    return ApproveDossierResponse(
        case_id=case_id,
        status=body.decision,
        engineer_id=body.engineer_id,
        audit_hash=str(audit_rec["record_hash"]),
    )


@router.get("/v1/health", response_model=HealthResponse)
async def health_check(request: Request) -> HealthResponse:
    """Expose service health, audit-chain integrity, and circuit breaker states."""
    container = _get_container(request)
    chain_ok = container.audit_log.verify_chain()
    rag_state = getattr(container.retriever.retrieve, "state", lambda: "CLOSED")()
    breakers: dict[str, str] = {"rag_retriever": str(rag_state)}
    status_val = "ok" if chain_ok else "degraded"
    return HealthResponse(
        status=status_val,
        model_version=container.vision_engine.model_version,
        audit_chain_valid=chain_ok,
        circuit_breakers=breakers,
    )


@router.get("/", response_class=HTMLResponse)
async def triage_ui() -> str:
    """Simple HTML triage page for fab shift engineers (Section 1.7)."""
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>WaferGuard Fab Triage</title>
  <style>
    body {
      font-family: system-ui, sans-serif;
      max-width: 900px;
      margin: 2rem auto;
      padding: 0 1rem;
      background: #0f172a;
      color: #e2e8f0;
    }
    .card {
      background: #1e293b;
      border-radius: 10px;
      padding: 1.25rem;
      margin-bottom: 1rem;
      border: 1px solid #334155;
    }
    input, button {
      padding: 0.5rem 0.75rem;
      border-radius: 6px;
      border: 1px solid #475569;
      background: #0f172a;
      color: #f8fafc;
    }
    button { background: #2563eb; border: none; cursor: pointer; font-weight: 600; }
    pre { background: #020617; padding: 1rem; border-radius: 8px; overflow-x: auto; }
  </style>
</head>
<body>
  <h1>WaferGuard — Fab Excursion Triage</h1>
  <div class="card">
    <p>Submit an excursion lot to inspect signature, suspects, and 8D recommendation.</p>
    <input id="lot" value="LOT-10003" />
    <input id="wafers" value="LOT-10003-W01,LOT-10003-W02" style="width: 260px;" />
    <button onclick="runTriage()">Investigate</button>
  </div>
  <div class="card">
    <h3>Triage Dossier</h3>
    <pre id="out">Ready.</pre>
  </div>
  <script>
    async function runTriage() {
      const lot = document.getElementById('lot').value;
      const wafers = document.getElementById('wafers').value.split(',').map(s => s.trim());
      const payload = { lot_id: lot, wafer_ids: wafers, detected_ts: new Date().toISOString() };
      const res = await fetch('/v1/excursions', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(payload)
      });
      const created = await res.json();
      document.getElementById('out').textContent = JSON.stringify(created, null, 2);
      setTimeout(async () => {
        const detail = await (await fetch('/v1/excursions/' + created.case_id)).json();
        document.getElementById('out').textContent = JSON.stringify(detail, null, 2);
      }, 600);
    }
  </script>
</body>
</html>"""
