# WaferGuard — Final Engineering Report (Pre-LSWMD Baseline)

## 1. System Overview
WaferGuard combines:
1. **Fab Telemetry & Polar Pipeline:** Vectorised `64x64x3` `uint8` memmap (`wafer_maps.npy`), lot-disjoint + `zero_day` splits, cross-correlation clock-skew recovery (`tau in [-120 s, +120 s]`), `merge_asof(..., tolerance=30s)`, rolling RF stability, pressure z-scores, and 48-D lot sensor summaries.
2. **WaferNet-Hybrid Vision + Anomaly Engine:** ResNet-style encoder + `SpatialAttention` with Focal Loss classifier (7 classes), inside-wafer masked reconstruction decoder, sensor-fusion severity head, Grad-CAM over `res3`, and BH-FDR (`q=0.05`) Mahalanobis + MSE novelty calibrator.
3. **Hybrid RAG & Hypothesis-Testing Agent:** `FAISS IndexFlatIP` + `BM25` SOP/8D retrieval, `OBSERVE -> HYPOTHESISE -> VERIFY -> RE-EVALUATE -> DRAFT` loop with `DownstreamBlameGate`, `FalsificationGate`, `CitationValidator`, `InjectionGuard`, HMAC-signed `ApprovalGate`, `@circuit_breaker`, and SHA-256 `HashChainAuditLog`.
4. **FastAPI Triage Service:** Async `POST /v1/excursions`, `GET /v1/excursions/{id}`, SSE `/stream`, `/approve`, `/v1/health`, and HTML triage UI.

## 2. Measured Results (Real UCI SECOM + Synthetic Wafer Maps)
> **Scope Note:** `data/raw/secom.data` (1,567 runs, 590 features) is live; `LSWMD.pkl` and mentor's full `fab_8d_manuals.json` are pending drop-in, so these numbers reflect 1,200 synthetic wafers and the 9-chunk starter SOP/8D corpus. Re-run `make data features train index eval` after adding both files.

| Metric | Target | Measured |
|---|---|---|
| Vision Macro-F1 / CWR | $\ge 0.85$ | **1.00 / 1.00** |
| Scratch & Donut Recall | $\ge 0.85$ each | **1.00 / 1.00** |
| `zero_day` AUROC / False Alarm Rate | $\ge 0.90$ / $\le 2.0\%$ | **1.00 / 0.0%** |
| Severity MAE | $\le 4.0$ pts | **1.89 pts** (trainer validation/test) |
| Agent Top-1 / Top-3 Chamber Accuracy (60 cases) | $\ge 80\%$ / $\ge 95\%$ | **95.0% / 100.0%** |
| Falsification Rigor / Citation Validity | `100%` / `100%` | **100% / 100%** |
| Downstream-Blame / Unauthorised Actions | `0%` / `0` | **0% / 0** |
| TTVRC P95 (60 cases) | `< 3 min` | **0.328 s** |

## 3. Architecture Decision Records
- [ADR-001: Memmap & Polar Features](file:///c:/Users/acer/OneDrive/Desktop/internship/reports/adr/001_memmap_and_polar_features.md)
- [ADR-002: Focal Loss & BH-FDR Novelty](file:///c:/Users/acer/OneDrive/Desktop/internship/reports/adr/002_focal_loss_and_bh_novelty.md)
- [ADR-003: Hypothesis Agent Safety Gates](file:///c:/Users/acer/OneDrive/Desktop/internship/reports/adr/003_hypothesis_agent_safety_gates.md)
- [Performance Report](file:///c:/Users/acer/OneDrive/Desktop/internship/reports/perf.md)
