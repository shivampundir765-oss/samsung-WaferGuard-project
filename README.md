# WaferGuard

**Wafer-Map Vision Anomaly Engine & Hypothesis-Testing Fab Investigation Agent**

## Setup (< 5 commands)
```bash
uv sync --extra dev
uv run pytest
uv run ruff check waferguard tests && uv run mypy --strict waferguard
```

## Quick Commands
- `make data` — Build wafer memmap, index, and fab context Parquet tables
- `make features` — Run clock-skew correction, `merge_asof` telemetry features, and polar extraction
- `make test` — Run unit, integration, and `hypothesis` property tests with coverage

## Architecture
- `waferguard/core/` — Protocols, `@circuit_breaker`, `@immutable_audit_log`, `@timed`, SHA-256 `HashChainAuditLog`, hybrid concurrency
- `waferguard/domain/` — `slots=True` descriptors and Pydantic `EightDDossier` with `DownstreamBlameGate`
- `waferguard/data/` — WM-811K memmap builder, SECOM context builder, Pandera validation
- `waferguard/features/` — Polar coordinates/histograms, cross-correlation clock-skew estimation, vectorised `merge_asof` telemetry pipeline
- `waferguard/models/` — `WaferNetHybrid`, Focal Loss, masked autoencoder, Grad-CAM, BH-FDR Mahalanobis novelty
- `waferguard/rag/` & `waferguard/agent/` — FAISS+BM25 hybrid RAG, LangGraph-style hypothesis loop, 5 safety gates
- `waferguard/api/` — FastAPI async triage, SSE stream, HMAC-signed approval endpoint, HTML UI

## Results Summary (Real SECOM + Synthetic Wafer Maps)
| Metric | Target | Measured |
|---|---|---|
| Vision Macro-F1 / CWR | $\ge 0.85$ | **1.00 / 1.00** |
| Scratch / Donut Recall | $\ge 0.85$ each | **1.00 / 1.00** |
| Zero-Day AUROC / False Alarm Rate | $\ge 0.90$ / $\le 2.0\%$ | **1.00 / 0.0%** |
| Agent Top-1 / Top-3 Chamber Accuracy (60 cases) | $\ge 80\%$ / $\ge 95\%$ | **95.0% / 100.0%** |
| Falsification Rigor / Citation Validity | `100%` / `100%` | **100.0% / 100.0%** |
| Downstream-Blame / Unauthorised Actions | `0%` / `0` | **0.0% / 0** |
| TTVRC P95 / 20-User Locust Failures | `< 3 min` / `0%` | **0.328 s** / **0.00% (71 reqs)** |
