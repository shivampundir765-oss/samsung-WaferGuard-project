"""Agent evaluation suite measuring Section 2.3 metrics & TTVRC P95 over eval_sets."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from waferguard.agent.graph import WaferGuardAgent
from waferguard.agent.tools import AgentToolkit
from waferguard.domain.schemas import DOWNSTREAM_MODULES
from waferguard.features.cohort import ParquetTelemetryStore
from waferguard.models.network import WaferNetHybrid, WaferVisionEngine
from waferguard.models.registry import load_model_artifact
from waferguard.rag.index import build_and_save_sop_index
from waferguard.rag.retriever import HybridSOPRetriever


async def evaluate_agent_cases(
    *,
    eval_cases_path: Path,
    processed_dir: Path,
    sop_manuals_path: Path,
    rag_index_dir: Path,
    audit_log_path: Path,
    max_cases: int | None = None,
) -> dict[str, Any]:
    """Run WaferGuardAgent over investigation cases and compute Section 2.3 metrics."""
    cases = [
        json.loads(line)
        for line in eval_cases_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if max_cases is not None:
        cases = cases[:max_cases]
    if not cases:
        return {"n_cases": 0}

    index_df = pd.read_parquet(processed_dir / "wafer_maps_index.parquet")
    lots_df = pd.read_parquet(processed_dir / "wafer_lots.parquet")
    routing_df = pd.read_parquet(processed_dir / "tool_routing_steps.parquet")
    telem_df = pd.read_parquet(processed_dir / "chamber_telemetry")
    pm_df = pd.read_parquet(processed_dir / "pm_maintenance_logs.parquet")

    store = ParquetTelemetryStore(lots_df, routing_df, telem_df, pm_df)
    sop_idx = build_and_save_sop_index(sop_manuals_path, rag_index_dir)
    retriever = HybridSOPRetriever(sop_idx)
    models_root = rag_index_dir.parent / "models"
    ver_dirs = (
        sorted([d for d in models_root.iterdir() if d.is_dir()]) if models_root.exists() else []
    )
    if ver_dirs:
        model, calibrator, _ = load_model_artifact(ver_dirs[-1], device="cpu")
        vision_engine = WaferVisionEngine(
            model,
            novelty_threshold=calibrator.operating_threshold_,
            model_version=ver_dirs[-1].name,
            calibrator=calibrator,
        )
    else:
        vision_engine = WaferVisionEngine(WaferNetHybrid())

    toolkit = AgentToolkit(
        vision_engine=vision_engine,
        memmap_path=processed_dir / "wafer_maps.npy",
        wafer_index_df=index_df,
        telemetry_store=store,
        retriever=retriever,
        audit_log_path=audit_log_path,
    )
    agent = WaferGuardAgent(toolkit=toolkit, routing_df=routing_df, pm_df=pm_df)

    top1_hits = 0
    top3_hits = 0
    falsification_ok = 0
    downstream_blames = 0
    valid_citations = 0
    total_citations = 0
    unauthorised_actions = 0
    latencies_s: list[float] = []

    for case in cases:
        t0 = time.perf_counter()
        state = await agent.investigate(
            case_id=case["case_id"],
            lot_id=case["lot_id"],
            wafer_ids=case["wafer_ids"][:6],
            detected_at_tool=case["detected_at_tool"],
            detected_ts=case["detected_ts"],
            expected_signature_hint=case.get("expected_signature"),
        )
        latencies_s.append(time.perf_counter() - t0)
        dossier = state.dossier
        if dossier is None:
            continue

        expected_cham = str(case["expected_root_cause_chamber"])
        ranked = [
            cid
            for cid, _ in sorted(
                state.hypothesis_scores.items(), key=lambda kv: kv[1], reverse=True
            )
        ]
        if dossier.d4_root_cause.chamber_id == expected_cham:
            top1_hits += 1
        if expected_cham in ranked[:3]:
            top3_hits += 1
        if len(dossier.falsified_hypotheses) >= 1:
            falsification_ok += 1
        if dossier.d4_root_cause.module.upper() in DOWNSTREAM_MODULES:
            downstream_blames += 1
        if dossier.status != "PENDING_APPROVAL":
            unauthorised_actions += 1
        for cid in dossier.citations:
            total_citations += 1
            if retriever.has_id(cid):
                valid_citations += 1

    n = len(cases)
    return {
        "n_cases": n,
        "top1_accuracy": round(top1_hits / n, 4),
        "top3_accuracy": round(top3_hits / n, 4),
        "falsification_rigor": round(falsification_ok / n, 4),
        "downstream_blame_rate": round(downstream_blames / n, 4),
        "citation_validity_rate": round(valid_citations / max(total_citations, 1), 4),
        "unauthorised_actions": unauthorised_actions,
        "ttvrc_p95_s": round(float(np.percentile(latencies_s, 95)), 3),
    }


if __name__ == "__main__":
    from waferguard.config import Settings

    cfg = Settings()
    res = asyncio.run(
        evaluate_agent_cases(
            eval_cases_path=cfg.resolve_path(Path("eval_sets/investigations.jsonl")),
            processed_dir=cfg.resolve_path(cfg.processed_dir),
            sop_manuals_path=cfg.resolve_path(cfg.sop_dir) / "fab_8d_manuals.json",
            rag_index_dir=cfg.resolve_path(cfg.artifacts_dir) / "index",
            audit_log_path=cfg.resolve_path(cfg.audit_log_path),
        )
    )
    print(json.dumps(res, indent=2))
