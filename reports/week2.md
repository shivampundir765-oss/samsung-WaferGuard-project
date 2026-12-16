# Week 2 Report — WaferNet-Hybrid, Focal Loss & Novelty Detection

## Summary
Implemented and trained `WaferNetHybrid` (stem `Conv2d` + 3 `ResidualBlock`s + `SpatialAttention` + Focal classifier head, 3-stage `ConvTranspose2d` masked decoder, and 48-D sensor fusion severity head), `GradCAM`, and `NoveltyCalibrator`.

## Measured Results (Real SECOM + Synthetic Wafer Maps, 15 Epochs)
| Metric | Target | Measured |
|---|---|---|
| Macro-F1 (test) | $\ge 0.85$ | **1.00** |
| Cost-Weighted Recall (CWR) | Tie-breaker | **1.00** |
| Scratch / Donut Recall | $\ge 0.85$ each | **1.00 / 1.00** |
| `zero_day` AUROC (BH-FDR $q=0.05$) | $\ge 0.90$ | **1.00** |
| False Alarm Rate (`none`) | $\le 2.0\%$ | **0.0%** |
| Severity MAE | $\le 4.0$ pts | **1.8946 pts** |

> **Note:** Replace synthetic wafer maps with Kaggle `LSWMD.pkl` and re-run `make data features train eval` to measure full real-map ablations across $\gamma \in \{0,1,2,3\}$.

## Threshold Comparison (`novelty_eval`)
- Evaluated `k_sigma` ($k \in \{2, 3, 4\}$), `percentile` ($98, 99$), and `fused_bh_fdr_0.05`: all achieved `0.0%` false-alarm rate and `1.00` AUROC on the synthetic `zero_day` hold-out (`fused_bh_fdr_0.05` operating threshold `0.8571`).

## Figures
- [confusion_matrix.png](file:///c:/Users/acer/OneDrive/Desktop/internship/reports/figures/confusion_matrix.png)
- [roc_novelty.png](file:///c:/Users/acer/OneDrive/Desktop/internship/reports/figures/roc_novelty.png)
- [gradcam_grid.png](file:///c:/Users/acer/OneDrive/Desktop/internship/reports/figures/gradcam_grid.png)
