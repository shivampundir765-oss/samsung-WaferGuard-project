"""Four deterministic Pydantic-validated agent tools matching Appendix A.1 contracts."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel, Field

from waferguard.agent.gates import (
    CitationValidator,
    DownstreamBlameGate,
    FalsificationGate,
)
from waferguard.core.audit import HashChainAuditLog
from waferguard.core.decorators import immutable_audit_log, timed
from waferguard.core.protocols import TelemetryStore
from waferguard.domain.descriptors import CohortStats
from waferguard.domain.schemas import (
    ContainmentAction,
    EightDDossier,
    FalsifiedHypothesis,
    RootCause,
)
from waferguard.models.network import WaferVisionEngine
from waferguard.rag.retriever import HybridSOPRetriever


class AnalyzeWaferInput(BaseModel):
    wafer_ids: list[str] = Field(min_length=1)
    return_gradcam: bool = True


class QueryCohortInput(BaseModel):
    chamber_id: str = Field(min_length=2)
    center_ts: str
    window_h: int = Field(default=4, ge=1, le=24)
    sensors: list[str] = Field(default_factory=list)


class RetrieveRagInput(BaseModel):
    query: str = Field(min_length=2)
    module: str | None = None
    k: int = Field(default=4, ge=1, le=10)


class DraftDossierInput(BaseModel):
    case_id: str = Field(pattern=r"^EXC-\d{4}-\d{4}-\d{4}$")
    d2_problem: str = Field(min_length=40)
    root_cause: RootCause
    falsified_hypotheses: list[FalsifiedHypothesis] = Field(min_length=1)
    containment_actions: list[ContainmentAction] = Field(min_length=1)
    corrective_actions: list[str] = Field(min_length=1)
    citations: list[str] = Field(min_length=1)
    signature: str | None = None


class AgentToolkit:
    """Deterministic tool bundle tested independently of any LLM."""

    def __init__(
        self,
        *,
        vision_engine: WaferVisionEngine,
        memmap_path: Path,
        wafer_index_df: pd.DataFrame,
        telemetry_store: TelemetryStore,
        retriever: HybridSOPRetriever,
        audit_log_path: Path,
    ) -> None:
        self.vision_engine = vision_engine
        self.memmap_path = memmap_path
        self.wafer_index_df = wafer_index_df
        self.telemetry_store = telemetry_store
        self.retriever = retriever
        self.audit_log_path = audit_log_path
        self._row_by_wafer_id: dict[str, int] = dict(
            zip(
                wafer_index_df["wafer_id"].astype(str).tolist(),
                wafer_index_df["row"].astype(int).tolist(),
                strict=True,
            )
        )

    @timed(budget_ms=1500.0)
    @immutable_audit_log(event="tool_call")
    def analyze_wafer_vision_signature(
        self,
        wafer_ids: list[str],
        return_gradcam: bool = True,
        case_id: str | None = None,
    ) -> dict[str, Any]:
        """Tool 1: Score requested wafer_ids using WaferVisionEngine."""
        payload = AnalyzeWaferInput(wafer_ids=wafer_ids, return_gradcam=return_gradcam)
        mm = np.lib.format.open_memmap(self.memmap_path, mode="r")
        rows = [
            self._row_by_wafer_id[wid] for wid in payload.wafer_ids if wid in self._row_by_wafer_id
        ]
        if not rows:
            return {"results": [], "model_version": self.vision_engine.model_version}

        arr = np.asarray(mm[rows], dtype=np.float32)
        arr[:, 2, :, :] /= 255.0
        sigs = self.vision_engine.analyze(torch.from_numpy(arr))

        out_items: list[dict[str, Any]] = []
        matched_ids = [wid for wid in payload.wafer_ids if wid in self._row_by_wafer_id]
        for wid, sig in zip(matched_ids, sigs, strict=True):
            item: dict[str, Any] = {
                "wafer_id": wid,
                "class_probs": sig.class_probs,
                "signature": sig.predicted_class,
                "novelty": {
                    "recon_mse": sig.novelty.recon_mse,
                    "mahalanobis": sig.novelty.mahalanobis,
                    "score": sig.novelty.score,
                    "is_novel": sig.novelty.is_novel,
                },
                "radial_profile": list(sig.radial_profile),
                "edge_ratio": sig.edge_ratio,
                "lineness": sig.lineness,
                "severity_yield_loss_pct": sig.severity_yield_loss_pct,
            }
            if payload.return_gradcam:
                item["gradcam_peak"] = list(sig.gradcam_peak)
            out_items.append(item)

        self._record_audit(
            case_id=case_id,
            function="analyze_wafer_vision_signature",
            inputs=payload.model_dump(),
            output=out_items,
        )
        return {"results": out_items, "model_version": self.vision_engine.model_version}

    @timed(budget_ms=400.0)
    async def query_upstream_chamber_cohort(
        self,
        chamber_id: str,
        center_ts: str,
        window_h: int = 4,
        sensors: list[str] | None = None,
        case_id: str | None = None,
    ) -> CohortStats:
        """Tool 2: Query cohort yield + sensor drift around center_ts."""
        payload = QueryCohortInput(
            chamber_id=chamber_id,
            center_ts=center_ts,
            window_h=window_h,
            sensors=sensors or [],
        )
        dt = datetime.fromisoformat(payload.center_ts)
        stats = await self.telemetry_store.cohort(
            payload.chamber_id,
            dt,
            timedelta(hours=payload.window_h),
        )
        self._record_audit(
            case_id=case_id,
            function="query_upstream_chamber_cohort",
            inputs=payload.model_dump(),
            output={"chamber_id": stats.chamber_id, "lift": stats.lift},
        )
        return stats

    @timed(budget_ms=150.0)
    def retrieve_fab_sop_and_8d_rag(
        self,
        query: str,
        module: str | None = None,
        k: int = 4,
        case_id: str | None = None,
    ) -> dict[str, Any]:
        """Tool 3: Hybrid FAISS + BM25 search over SOPs and historical 8Ds."""
        payload = RetrieveRagInput(query=query, module=module, k=k)
        hits = self.retriever.retrieve(payload.query, module=payload.module, k=payload.k)
        self._record_audit(
            case_id=case_id,
            function="retrieve_fab_sop_and_8d_rag",
            inputs=payload.model_dump(),
            output={"n_hits": len(hits)},
        )
        return {"hits": hits}

    def draft_8d_containment_dossier(
        self,
        inp: DraftDossierInput,
        *,
        cohort_results: list[CohortStats] | None = None,
    ) -> tuple[EightDDossier, str]:
        """Tool 4: Validate all safety gates and emit PENDING_APPROVAL 8D dossier + audit hash."""
        dossier = EightDDossier(
            case_id=inp.case_id,
            d2_problem=inp.d2_problem,
            d3_containment=inp.containment_actions,
            d4_root_cause=inp.root_cause,
            falsified_hypotheses=inp.falsified_hypotheses,
            d5_corrective=inp.corrective_actions,
            citations=inp.citations,
            status="PENDING_APPROVAL",
        )
        DownstreamBlameGate.validate_dossier(dossier)
        FalsificationGate.validate_dossier(dossier, cohort_results=cohort_results)
        CitationValidator.validate(
            dossier.citations,
            self.retriever,
            signature=inp.signature,
        )
        rec = self._record_audit(
            case_id=inp.case_id,
            function="draft_8d_containment_dossier",
            inputs={"case_id": inp.case_id, "root_cause": inp.root_cause.chamber_id},
            output=dossier.model_dump(),
        )
        return dossier, str(rec["record_hash"])

    def _record_audit(
        self,
        *,
        case_id: str | None,
        function: str,
        inputs: dict[str, Any],
        output: Any,
    ) -> dict[str, Any]:
        digest = hashlib.sha256(
            json.dumps(output, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        return HashChainAuditLog(self.audit_log_path).append(
            event="tool_call",
            function=function,
            case_id=case_id,
            validated_inputs=inputs,
            output_digest=digest,
            duration_ms=0.0,
        )
