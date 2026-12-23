"""Application lifespan container holding preloaded models, memmap, store, and agent."""

from __future__ import annotations

import asyncio
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from waferguard.agent.gates import ApprovalGate
from waferguard.agent.graph import WaferGuardAgent
from waferguard.agent.tools import AgentToolkit
from waferguard.config import Settings
from waferguard.core.audit import HashChainAuditLog
from waferguard.data.fab_context import build_fab_context
from waferguard.features.cohort import ParquetTelemetryStore
from waferguard.models.network import WaferNetHybrid, WaferVisionEngine
from waferguard.models.registry import load_model_artifact
from waferguard.rag.index import HybridSOPIndex, build_and_save_sop_index
from waferguard.rag.retriever import HybridSOPRetriever


@dataclass
class CaseRecord:
    """In-memory state for a single submitted excursion investigation."""

    case_id: str
    status: str = "INVESTIGATING"
    payload: dict[str, Any] | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    done_event: asyncio.Event = field(default_factory=asyncio.Event)


@dataclass
class ServiceContainer:
    """Preloaded dependencies attached to FastAPI app.state."""

    settings: Settings
    vision_engine: WaferVisionEngine
    toolkit: AgentToolkit
    agent: WaferGuardAgent
    approval_gate: ApprovalGate
    audit_log: HashChainAuditLog
    retriever: HybridSOPRetriever
    process_pool: ProcessPoolExecutor
    cases: dict[str, CaseRecord] = field(default_factory=dict)
    background_tasks: set[asyncio.Task[None]] = field(default_factory=set)
    case_counter: int = 0


def build_service_container(settings: Settings | None = None) -> ServiceContainer:
    """Initialise models, Parquet indexes, RAG, audit log, and process pool."""
    cfg = settings or Settings()
    processed_dir = cfg.resolve_path(cfg.processed_dir)
    raw_dir = cfg.resolve_path(cfg.raw_dir)
    sop_dir = cfg.resolve_path(cfg.sop_dir)
    artifacts_dir = cfg.resolve_path(cfg.artifacts_dir)
    audit_path = cfg.resolve_path(cfg.audit_log_path)

    # Ensure processed context exists (auto-bootstraps synthetic fallback if empty)
    if not (processed_dir / "wafer_maps_index.parquet").exists():
        build_fab_context(
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            sensor_map_path=cfg.resolve_path(cfg.sensor_map_path),
            eval_out_path=cfg.resolve_path(Path("eval_sets/investigations.jsonl")),
            seed=cfg.seed,
            use_synthetic_if_missing=True,
        )

    index_df = pd.read_parquet(processed_dir / "wafer_maps_index.parquet")
    lots_df = pd.read_parquet(processed_dir / "wafer_lots.parquet")
    routing_df = pd.read_parquet(processed_dir / "tool_routing_steps.parquet")
    telem_df = pd.read_parquet(processed_dir / "chamber_telemetry")
    pm_df = pd.read_parquet(processed_dir / "pm_maintenance_logs.parquet")

    # Load latest registered model or instantiate clean WaferNetHybrid
    models_root = artifacts_dir / "models"
    version_dirs = (
        sorted([d for d in models_root.iterdir() if d.is_dir()]) if models_root.exists() else []
    )
    if version_dirs:
        latest_dir = version_dirs[-1]
        model, calibrator, _ = load_model_artifact(latest_dir, device="cpu")
        vision_engine = WaferVisionEngine(
            model,
            device="cpu",
            novelty_threshold=calibrator.operating_threshold_,
            model_version=latest_dir.name,
            calibrator=calibrator,
        )
    else:
        vision_engine = WaferVisionEngine(WaferNetHybrid(), device="cpu", model_version="v0-init")

    rag_dir = artifacts_dir / "index"
    if (rag_dir / "sop.faiss").exists():
        sop_idx = HybridSOPIndex.load(rag_dir)
    else:
        sop_idx = build_and_save_sop_index(sop_dir / "fab_8d_manuals.json", rag_dir)
    retriever = HybridSOPRetriever(sop_idx)

    store = ParquetTelemetryStore(lots_df, routing_df, telem_df, pm_df)
    toolkit = AgentToolkit(
        vision_engine=vision_engine,
        memmap_path=processed_dir / "wafer_maps.npy",
        wafer_index_df=index_df,
        telemetry_store=store,
        retriever=retriever,
        audit_log_path=audit_path,
    )
    agent = WaferGuardAgent(
        toolkit=toolkit,
        routing_df=routing_df,
        pm_df=pm_df,
        llm_provider=None,
        max_loops=4,
    )
    pool = ProcessPoolExecutor(max_workers=cfg.max_workers or min(2, os.cpu_count() or 1))
    return ServiceContainer(
        settings=cfg,
        vision_engine=vision_engine,
        toolkit=toolkit,
        agent=agent,
        approval_gate=ApprovalGate(),
        audit_log=HashChainAuditLog(audit_path),
        retriever=retriever,
        process_pool=pool,
    )
