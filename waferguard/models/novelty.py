"""Novelty detection: k-sigma, percentile, Mahalanobis, rank-fusion & BH-FDR control."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score


@dataclass(slots=True, frozen=True)
class ThresholdComparison:
    """Validation comparison across threshold families on known vs zero-day."""

    method: str
    threshold: float
    false_alarm_rate: float
    zero_day_auroc: float


class NoveltyCalibrator:
    """Calibrates MSE + Mahalanobis novelty scoring and BH-FDR operating threshold."""

    def __init__(self, shrinkage_lambda: float = 1e-3) -> None:
        self.shrinkage_lambda = shrinkage_lambda
        self.mu_: npt.NDArray[np.float64] | None = None
        self.inv_cov_: npt.NDArray[np.float64] | None = None
        self.val_mse_: npt.NDArray[np.float64] | None = None
        self.val_mahal_: npt.NDArray[np.float64] | None = None
        self.val_scores_: npt.NDArray[np.float64] | None = None
        self.operating_threshold_: float = 0.95

    def fit(
        self,
        val_embeddings: npt.NDArray[np.float64],
        val_mse: npt.NDArray[np.float64],
        *,
        fdr_q: float = 0.05,
    ) -> NoveltyCalibrator:
        """Fit latent mean + shrunk covariance on validation known-class wafers."""
        z = np.asarray(val_embeddings, dtype=np.float64)
        mse = np.asarray(val_mse, dtype=np.float64)

        self.mu_ = z.mean(axis=0)
        cov = np.cov(z, rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]], dtype=np.float64)
        reg = cov + self.shrinkage_lambda * np.eye(cov.shape[0], dtype=np.float64)
        self.inv_cov_ = np.linalg.inv(reg)

        self.val_mse_ = np.sort(mse)
        self.val_mahal_ = np.sort(self.mahalanobis_distance(z))
        self.val_scores_ = np.sort(self.score(z, mse))
        self.operating_threshold_ = self.benjamini_hochberg_threshold(self.val_scores_, q=fdr_q)
        return self

    def mahalanobis_distance(self, embeddings: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Compute d^2(z) = (z - mu)^T Sigma^-1 (z - mu)."""
        if self.mu_ is None or self.inv_cov_ is None:
            raise RuntimeError("NoveltyCalibrator must be fitted before scoring.")
        diff = np.asarray(embeddings, dtype=np.float64) - self.mu_[None, :]
        dist_sq = np.einsum("ni,ij,nj->n", diff, self.inv_cov_, diff)
        return np.asarray(np.maximum(dist_sq, 0.0), dtype=np.float64)

    def _empirical_rank_norm(
        self,
        values: npt.NDArray[np.float64],
        ref_sorted: npt.NDArray[np.float64] | None,
    ) -> npt.NDArray[np.float64]:
        if ref_sorted is None or len(ref_sorted) == 0:
            ranked = rankdata(values, method="average") / max(len(values), 1)
            return np.asarray(ranked, dtype=np.float64)
        pos = np.searchsorted(ref_sorted, values, side="right")
        return np.asarray(pos / float(len(ref_sorted)), dtype=np.float64)

    def score(
        self,
        embeddings: npt.NDArray[np.float64],
        recon_mse: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Average of rank-normalised masked MSE and Mahalanobis distance in [0, 1]."""
        mahal = self.mahalanobis_distance(embeddings)
        r_mse = self._empirical_rank_norm(np.asarray(recon_mse, dtype=np.float64), self.val_mse_)
        r_mahal = self._empirical_rank_norm(mahal, self.val_mahal_)
        return 0.5 * (r_mse + r_mahal)

    @staticmethod
    def benjamini_hochberg_threshold(
        val_scores: npt.NDArray[np.float64],
        *,
        q: float = 0.05,
        test_scores: npt.NDArray[np.float64] | None = None,
    ) -> float:
        """Select operating score threshold controlling Benjamini-Hochberg FDR at q."""
        ref = np.sort(val_scores)
        target = np.asarray(
            test_scores if test_scores is not None else val_scores, dtype=np.float64
        )
        # Empirical p-value = share of validation scores >= score
        p_vals = (len(ref) - np.searchsorted(ref, target, side="left") + 1.0) / (len(ref) + 1.0)
        order = np.argsort(p_vals)
        sorted_p = p_vals[order]
        m = len(sorted_p)
        bh_line = q * np.arange(1, m + 1) / m
        passed = np.where(sorted_p <= bh_line)[0]
        if len(passed) > 0 and test_scores is not None:
            k_max = int(passed[-1])
            return float(np.min(target[order[: k_max + 1]]))
        return float(np.quantile(ref, max(0.0, 1.0 - q)))

    def compare_thresholds(
        self,
        known_scores: npt.NDArray[np.float64],
        known_mse: npt.NDArray[np.float64],
        zero_day_scores: npt.NDArray[np.float64],
        zero_day_mse: npt.NDArray[np.float64],
    ) -> list[ThresholdComparison]:
        """Evaluate k-sigma (2,3,4), percentile (98,99,99.5), and rank-fused BH-FDR."""
        results: list[ThresholdComparison] = []
        y_true = np.concatenate([np.zeros(len(known_mse)), np.ones(len(zero_day_mse))])
        mse_all = np.concatenate([known_mse, zero_day_mse])
        auroc_mse = float(roc_auc_score(y_true, mse_all)) if len(np.unique(y_true)) == 2 else 0.0

        mu_e = float(np.mean(known_mse))
        sig_e = float(np.std(known_mse)) or 1e-8
        for k in (2.0, 3.0, 4.0):
            thr = mu_e + k * sig_e
            far = float(np.mean(known_mse > thr))
            results.append(ThresholdComparison(f"k_sigma_{int(k)}", thr, far, auroc_mse))

        for pct in (98.0, 99.0, 99.5):
            thr = float(np.percentile(known_mse, pct))
            far = float(np.mean(known_mse > thr))
            results.append(ThresholdComparison(f"percentile_{pct}", thr, far, auroc_mse))

        fused_all = np.concatenate([known_scores, zero_day_scores])
        auroc_fused = (
            float(roc_auc_score(y_true, fused_all)) if len(np.unique(y_true)) == 2 else 0.0
        )
        far_bh = float(np.mean(known_scores > self.operating_threshold_))
        results.append(
            ThresholdComparison(
                "fused_bh_fdr_0.05",
                self.operating_threshold_,
                far_bh,
                auroc_fused,
            )
        )
        return results
