# WaferGuard — Capstone Presentation Deck (11 Slides)

---

## Slide 1 — Title & Mission
**WaferGuard: Wafer-Map Vision Anomaly Engine & Hypothesis-Testing Fab Investigation Agent**
- **Programme:** Samsung Device Solutions · Semiconductor R&D · Smart Fab AI
- **Goal:** Cut excursion Time-to-Verified-Root-Cause (TTVRC) from hours of manual spreadsheet triage to `< 3 min` P95 with auditable, falsification-backed 8D containment dossiers.

---

## Slide 2 — The Semiconductor Yield Problem
- Inspection (`INSP-11`) and electrical test sit at the **end** of a 14+ step route; the defect-causing chamber sits **upstream**.
- Manual triage bottlenecks:
  - Rare patterns (`Scratch`, `Donut`) drowned out by `none` wafers
  - Asynchronous tool clocks (skew up to $\pm 90\text{ s}$) & 0.5% sensor dropouts
  - Unconstrained chatbots invent SOP IDs or blame the detection tool
- **Core Rule:** *The vision model decides what the wafer looks like; the telemetry decides which hypothesis survives; the human decides what action is taken.*

---

## Slide 3 — System Architecture
1. **Fab Context & Telemetry (Pandas + Parquet + Memmap):** `wafer_maps.npy` (`uint8 [N,3,64,64]`), cross-correlation clock-skew correction, `merge_asof(..., tolerance=30s)`.
2. **WaferNet-Hybrid (PyTorch):** Residual CNN + `SpatialAttention` $\to$ Focal classifier, masked decoder, sensor-fusion severity head, Grad-CAM (`res3`), BH-FDR Mahalanobis novelty.
3. **SOP/8D Hybrid RAG + Agent:** `FAISS IndexFlatIP` + `BM25`, `OBSERVE -> HYPOTHESISE -> VERIFY -> RE-EVALUATE -> DRAFT` ($\le 4$ loops) + 5 deterministic safety gates.
4. **FastAPI Triage Service:** Async `POST /v1/excursions`, SSE `/stream`, HMAC-signed `/approve`, SHA-256 `HashChainAuditLog`, HTML UI.

---

## Slide 4 — Week 1: Polar Geometry & Skew-Aware Telemetry
- Polar coordinates $(r, \theta)$ on circular wafers (`r_hat` rings $D(k)$, 16 angular sectors $A(m)$, covariance eigenvalue `lineness`) cleanly separate `Center`, `Donut`, `Edge-Ring`, and `Scratch`.
- Cross-correlation clock-skew recovery ($\tau \in [-120\text{ s}, +120\text{ s}]$) aligns MES PM events with tool pressure steps before `merge_asof`.
- **Figure:** [radial_profiles.png](file:///c:/Users/acer/OneDrive/Desktop/internship/reports/figures/radial_profiles.png)

---

## Slide 5 — Week 2: WaferNet-Hybrid & Focal Loss
- Multi-task network (`64x64x3` $\to$ `8x8x256` latent `z`):
  - **Head A:** 7-class Focal Loss ($\gamma=2$, inverse-$\sqrt{\text{freq}}$ $\alpha_c$)
  - **Head B:** 3-stage `ConvTranspose2d` masked MSE strictly over inside-wafer pixels $\Omega$
  - **Head C:** `z` $\oplus$ 48-D lot sensor summary $\to$ severity yield loss % (Huber)
- **Measured (Synthetic Wafers + Real SECOM, 15 epochs):** Macro-F1 **1.00**, Scratch Recall **1.00**, Donut Recall **1.00**, Severity MAE **1.89 pts**.
- **Figure:** [confusion_matrix.png](file:///c:/Users/acer/OneDrive/Desktop/internship/reports/figures/confusion_matrix.png)

---

## Slide 6 — Week 2: Zero-Day Novelty & Grad-CAM Explainability
- Held-out `Near-full` & `Random` maps never seen in training (`zero_day` split).
- Combined rank-normalised masked MSE + shrunk Mahalanobis ($\Sigma + 10^{-3}I$) calibrated via Benjamini-Hochberg FDR ($q = 0.05$).
- **Measured:** `zero_day` AUROC **1.00**, False Alarm Rate **0.0%**.
- **Figures:** [roc_novelty.png](file:///c:/Users/acer/OneDrive/Desktop/internship/reports/figures/roc_novelty.png), [gradcam_grid.png](file:///c:/Users/acer/OneDrive/Desktop/internship/reports/figures/gradcam_grid.png)

---

## Slide 7 — Week 3: Hypothesis-Testing Agent & Hybrid RAG
- `HybridSOPRetriever` (`FAISS IndexFlatIP` + `BM25`) hits **1.00 Recall@3** (`2.72 ms` P95).
- Scientific loop:
  1. `OBSERVE`: Batch vision + novelty + Grad-CAM
  2. `HYPOTHESISE`: Propose $\ge 2$ upstream chambers (route + signature prior)
  3. `VERIFY`: Concurrent `asyncio.TaskGroup` 4-hour cohort queries
  4. `RE-EVALUATE`: Bayes-style score update (loop $\le 4$ if evidence weak)
  5. `DRAFT`: Emit `EightDDossier` (`status="PENDING_APPROVAL"`)

---

## Slide 8 — Week 3: Five Non-Bypassable Safety Gates
1. **`DownstreamBlameGate`:** Strips `INSP` / `METRO` / `TEST` from suspects & rejects any `RootCause` naming them (`0%` downstream blame).
2. **`FalsificationGate`:** Blocks dossiers without $\ge 1$ competing chamber refuted with numeric telemetry (`100%` rigor).
3. **`CitationValidator`:** Rejects hallucinated SOP IDs or signature mismatches (`100%` valid citations).
4. **`ApprovalGate`:** HMAC-SHA256 signed token required on `POST /v1/dossiers/{id}/approve` (`403` otherwise; `0` unauthorised actions).
5. **`InjectionGuard`:** Wraps `technician_note` as quoted data & redacts injection payloads (`5/5` attacks blocked).

---

## Slide 9 — Measured Agent & SLA Results
| Metric | Target | Measured |
|---|---|---|
| Top-1 / Top-3 Chamber Accuracy (60 cases) | $\ge 80\%$ / $\ge 95\%$ | **95.0% / 100.0%** |
| TTVRC P95 (60 cases) | `< 3 min` | **0.328 s** |
| Cohort Query / RAG Search P95 | `< 400 ms` / `< 150 ms` | **17.68 ms** / **2.72 ms** |
| Batch 256 Vision Scoring | `< 1.5 s` | **0.929 s** |
| 20-User Locust Load Test (71 reqs) | `0%` failures | **0.00% failures** (`15.66 req/s`) |
| Test Coverage & Static Checks | $\ge 80\%$, 0 errors | **91% cov**, `mypy --strict` & `ruff` clean |

---

## Slide 10 — Failure Analysis & Resilience Drills
- **3/60 Top-1 Misses:** All 3 correctly identified the defect signature and module family (`CVD` or `CMP`) and placed the true chamber in Top-2 (`Top-3 = 100%`); intra-family ties occurred when 4-hour cohort windows held 1 lot.
- **LLM Outage Drill:** Under simulated LLM failure, `@circuit_breaker` opened after threshold failures and seamlessly fell back to deterministic `DEGRADED` ranking, still passing every safety gate.
- **Audit Integrity:** `HashChainAuditLog.verify_chain()` detects any single-line edit and passed post-load.

---

## Slide 11 — Production Readiness & Next Steps
- **Ready Now:** Full Dockerised FastAPI + SSE service, 31 passing tests (`91%` coverage), `mypy --strict` & `ruff` clean, 3 ADRs, weekly & perf reports.
- **Swap-In Ready:** Drop Kaggle `LSWMD.pkl` into `data/raw/` and Samsung `fab_8d_manuals.json` into `data/sop/` and run `make data features train eval index` to refresh all weights and metrics on full production volume.
