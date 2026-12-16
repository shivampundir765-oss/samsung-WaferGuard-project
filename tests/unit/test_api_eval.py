"""Integration tests for FastAPI triage endpoints, SSE, approval gate & evaluation suites."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from waferguard.api import main as api_main
from waferguard.config import Settings
from waferguard.data.fab_context import build_fab_context
from waferguard.evaluation.agent_eval import evaluate_agent_cases
from waferguard.evaluation.benchmark import generate_figures, run_perf_benchmarks
from waferguard.evaluation.novelty_eval import evaluate_novelty
from waferguard.evaluation.vision_eval import evaluate_vision


def test_fastapi_triage_lifecycle_and_approval_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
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
    first_case = json.loads(eval_path.read_text(encoding="utf-8").splitlines()[0])

    test_settings = Settings(
        project_root=tmp_path,
        raw_dir=raw_dir,
        sop_dir=tmp_path / "sop",
        processed_dir=processed_dir,
        artifacts_dir=tmp_path / "artifacts",
        audit_log_path=tmp_path / "artifacts" / "audit" / "audit_log.jsonl",
        sensor_map_path=sensor_map_file,
    )
    monkeypatch.setattr(api_main, "Settings", lambda: test_settings)

    app = api_main.create_app()
    with TestClient(app) as client:
        # HTML triage page
        html_res = client.get("/")
        assert html_res.status_code == 200
        assert "WaferGuard" in html_res.text

        # Submit excursion
        post_res = client.post(
            "/v1/excursions",
            json={
                "lot_id": first_case["lot_id"],
                "wafer_ids": first_case["wafer_ids"][:4],
                "detected_at_tool": first_case["detected_at_tool"],
                "detected_ts": first_case["detected_ts"],
                "expected_signature_hint": first_case["expected_signature"],
            },
        )
        assert post_res.status_code == 202
        body = post_res.json()
        case_id = body["case_id"]
        assert body["status"] == "INVESTIGATING"

        # Poll until completed
        detail: dict[str, object] = {}
        for _ in range(30):
            r = client.get(f"/v1/excursions/{case_id}")
            assert r.status_code == 200
            detail = r.json()
            if detail["status"] != "INVESTIGATING":
                break
            time.sleep(0.05)

        assert detail["status"] == "PENDING_APPROVAL"
        assert detail["requires_human_approval"] is True
        assert len(detail["falsified"]) >= 1  # type: ignore[arg-type]
        assert len(detail["citations"]) >= 1  # type: ignore[arg-type]

        # SSE stream check
        sse_res = client.get(f"/v1/excursions/{case_id}/stream")
        assert sse_res.status_code == 200
        assert "completed" in sse_res.text

        # Reject missing / invalid token (ApprovalGate)
        bad_approve = client.post(
            f"/v1/dossiers/{case_id}/approve",
            json={"engineer_id": "eng-07", "approval_token": "wrong", "decision": "APPROVED"},
        )
        assert bad_approve.status_code == 403

        # Valid signed token succeeds
        token = app.state.container.approval_gate.issue_token(case_id, "eng-07")
        ok_approve = client.post(
            f"/v1/dossiers/{case_id}/approve",
            json={"engineer_id": "eng-07", "approval_token": token, "decision": "APPROVED"},
        )
        assert ok_approve.status_code == 200
        assert ok_approve.json()["status"] == "APPROVED"

        # Health endpoint exposes audit chain & breaker states
        health = client.get("/v1/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["audit_chain_valid"] is True
        assert "rag_retriever" in health.json()["circuit_breakers"]


@pytest.mark.asyncio
async def test_evaluation_runners_smoke(
    tmp_path: Path,
    sensor_map_file: Path,
) -> None:
    processed_dir = tmp_path / "processed"
    eval_path = tmp_path / "eval_sets" / "investigations.jsonl"

    build_fab_context(
        raw_dir=tmp_path / "raw",
        processed_dir=processed_dir,
        sensor_map_path=sensor_map_file,
        eval_out_path=eval_path,
        seed=2026,
        use_synthetic_if_missing=True,
    )
    index_df = pd.read_parquet(processed_dir / "wafer_maps_index.parquet")

    v_res = evaluate_vision(memmap_path=processed_dir / "wafer_maps.npy", index_df=index_df)
    assert "macro_f1" in v_res and "single_wafer_p95_ms" in v_res

    n_res = evaluate_novelty(memmap_path=processed_dir / "wafer_maps.npy", index_df=index_df)
    assert len(n_res["comparisons"]) == 7

    a_res = await evaluate_agent_cases(
        eval_cases_path=eval_path,
        processed_dir=processed_dir,
        sop_manuals_path=tmp_path / "sop" / "fab_8d_manuals.json",
        rag_index_dir=tmp_path / "index",
        audit_log_path=tmp_path / "audit.jsonl",
        max_cases=5,
    )
    assert a_res["n_cases"] == 5
    assert a_res["downstream_blame_rate"] == 0.0
    assert a_res["falsification_rigor"] == 1.0
    assert a_res["citation_validity_rate"] == 1.0
    assert a_res["unauthorised_actions"] == 0

    figs = generate_figures(
        processed_dir=processed_dir,
        model_dir=None,
        figures_dir=tmp_path / "figures",
    )
    assert len(figs) == 4
    assert all(Path(p).exists() for p in figs)

    from waferguard.rag.index import build_and_save_sop_index

    build_and_save_sop_index(
        tmp_path / "sop" / "fab_8d_manuals.json", tmp_path / "artifacts" / "index"
    )
    perf = await run_perf_benchmarks(
        processed_dir=processed_dir,
        artifacts_dir=tmp_path / "artifacts",
    )
    assert perf["streaming_delta_rss_mb"] < 64.0
    assert perf["peak_rss_mb"] > 0.0
