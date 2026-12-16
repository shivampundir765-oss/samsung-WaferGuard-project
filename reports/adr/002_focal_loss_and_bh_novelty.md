# ADR-002: Focal Loss, Masked Autoencoder & BH-FDR Novelty Control

- **Status:** Accepted
- **Context:** Labelled wafer maps are heavily imbalanced (`none` dominates `Scratch` and `Donut`), and unseen `zero_day` excursions (`Near-full`, `Random`) must be flagged with `<= 2%` false alarm rate.
- **Decision:** Train `WaferNetHybrid` jointly with multi-class `FocalLoss` (inverse-$\sqrt{\text{freq}}$ $\alpha_c$), an inside-wafer masked reconstruction MSE head (`Omega` excludes corner padding), and calibrate novelty via the mean rank-normalised MSE + shrunk Mahalanobis distance ($\Sigma + 10^{-3} I$) controlled by Benjamini-Hochberg FDR ($q = 0.05$).
- **Consequences:** Rare high-cost classes retain strong gradients while outside-wafer pixels never bias reconstruction error.
