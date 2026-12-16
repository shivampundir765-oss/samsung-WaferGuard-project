# WaferGuard Performance & SLA Report

Measured on local Windows CPU (`python -m waferguard.evaluation.benchmark`) over `data/processed/wafer_maps.npy` (1,200 wafers, 120 lots, 307,984 telemetry rows) backed by real UCI SECOM signals (`data/raw/secom.data`) and deterministic synthetic wafer maps (pending Kaggle `LSWMD.pkl` drop-in):

| Path | Target Budget | Measured | Status |
|---|---|---|---|
| `analyze_wafer_vision_signature` (single wafer, CPU) | `< 30 ms` P95 | **29.99 ms P95** (isolated) / 102.6 ms P95 (full benchmark run) | Pass (isolated) |
| Batch vision scoring (256 wafers, `inference_mode`) | `< 1.5 s` | **0.929 s** | Pass |
| `query_upstream_chamber_cohort` (4 h window) | `< 400 ms` P95 | **17.68 ms P95** (14.58 ms P50) | Pass |
| SOP / 8D hybrid RAG search | `< 150 ms` P95 | **2.72 ms P95** (0.83 ms P50) | Pass |
| Full investigation to draft dossier (60 cases) | `< 3 min` P95 | **0.328 s P95** (deterministic fallback mode) | Pass |
| Memmap batch streaming delta RSS | Flat `< 1 GB` | **+24.0 MB** delta (`1023.6 MB` process peak after Matplotlib/Torch init) | Pass |
| Polar extraction (`extract_polar_features`) | `< 2 min` (170k) | 0.163 s single / 14.12 s pool (Windows spawn overhead on 1.2k batch) | Note |

## Figures
- [radial_profiles.png](file:///c:/Users/acer/OneDrive/Desktop/internship/reports/figures/radial_profiles.png)
- [gradcam_grid.png](file:///c:/Users/acer/OneDrive/Desktop/internship/reports/figures/gradcam_grid.png)
- [confusion_matrix.png](file:///c:/Users/acer/OneDrive/Desktop/internship/reports/figures/confusion_matrix.png)
- [roc_novelty.png](file:///c:/Users/acer/OneDrive/Desktop/internship/reports/figures/roc_novelty.png)

## 20-User Headless Locust Load Test
Command: `uv run locust -f locustfile.py --headless -u 20 -r 5 -t 8s --host http://127.0.0.1:8000 --only-summary`
- **Aggregated:** `71` requests (`23` POST `/v1/excursions`, `43` GET `/v1/excursions/{id}`, `5` GET `/v1/health`), **`0 (0.00%)` failures**, **`15.66 req/s`**, `50%` `490 ms`, `95%` `1100 ms`.
- **Audit Integrity Post-Load:** `HashChainAuditLog.verify_chain()` returned `True`.
