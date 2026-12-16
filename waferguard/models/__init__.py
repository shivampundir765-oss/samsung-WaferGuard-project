"""WaferNetHybrid model, losses, dataset, Grad-CAM, novelty detection, and registry."""

from waferguard.models.blocks import ResidualBlock, SpatialAttention, conv_out, conv_transpose_out
from waferguard.models.dataset import (
    CLASS_TO_IDX,
    IDX_TO_CLASS,
    MemmapWaferDataset,
    augment_wafer_tensor,
    make_class_balanced_sampler,
)
from waferguard.models.gradcam import compute_gradcam, gradcam_localisation_rate
from waferguard.models.losses import (
    DEFAULT_COST_WEIGHTS,
    FocalLoss,
    compute_inverse_sqrt_alpha,
    cost_weighted_recall,
    joint_wafer_loss,
    masked_recon_mse,
    per_sample_masked_recon_mse,
)
from waferguard.models.network import WaferNetHybrid, WaferNetOutput, WaferVisionEngine
from waferguard.models.novelty import NoveltyCalibrator, ThresholdComparison
from waferguard.models.registry import load_model_artifact, save_model_artifact
from waferguard.models.trainer import TrainSummary, train_polar_baseline, train_wafernet

__all__ = [
    "CLASS_TO_IDX",
    "DEFAULT_COST_WEIGHTS",
    "IDX_TO_CLASS",
    "FocalLoss",
    "MemmapWaferDataset",
    "NoveltyCalibrator",
    "ResidualBlock",
    "SpatialAttention",
    "ThresholdComparison",
    "TrainSummary",
    "WaferNetHybrid",
    "WaferNetOutput",
    "WaferVisionEngine",
    "augment_wafer_tensor",
    "compute_gradcam",
    "compute_inverse_sqrt_alpha",
    "conv_out",
    "conv_transpose_out",
    "cost_weighted_recall",
    "gradcam_localisation_rate",
    "joint_wafer_loss",
    "load_model_artifact",
    "make_class_balanced_sampler",
    "masked_recon_mse",
    "per_sample_masked_recon_mse",
    "save_model_artifact",
    "train_polar_baseline",
    "train_wafernet",
]
