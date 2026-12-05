"""
Modeling module for Indonesian Data Augmentation.
Provides adaptive calibration (AIC), adversarial regularization (FGM),
and classification evaluator pipelines for IndoBERT and foundation ensembles.
"""

from src.modeling.calibrator import AutoImbalanceCalibrator
from src.modeling.adversarial import FGM
from src.modeling.evaluator import IndoBERTClassifierEvaluator, MultilingualClassifierEvaluator
from src.modeling.mbr import MinimumBayesRiskCalibrator
from src.modeling.valence_loss import ValenceWeightedCostLoss, build_valence_cost_matrix
from src.modeling.multitask_hoasa import (
    AnchorPreservingCalibrator,
    compute_multitask_metrics,
    TORCH_AVAILABLE as MULTITASK_TORCH_AVAILABLE,
)

__all__ = [
    "AutoImbalanceCalibrator",
    "FGM",
    "IndoBERTClassifierEvaluator",
    "MultilingualClassifierEvaluator",
    "MinimumBayesRiskCalibrator",
    "ValenceWeightedCostLoss",
    "build_valence_cost_matrix",
    "AnchorPreservingCalibrator",
    "compute_multitask_metrics",
]

if MULTITASK_TORCH_AVAILABLE:
    from src.modeling.multitask_hoasa import (
        MultiTaskHoASAIndoBERT,
        MultiTaskHoASALoss,
        MultiTaskHoASATrainer,
    )
    __all__.extend([
        "MultiTaskHoASAIndoBERT",
        "MultiTaskHoASALoss",
        "MultiTaskHoASATrainer",
    ])

