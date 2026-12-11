"""Training, hyperparameter tuning, explainability, tracking, and MLflow Model Registry."""

from .estimators import CandidateResult, benchmark_candidates
from .explainability import compute_global_shap, compute_top_shap_drivers
from .features import build_preprocessor
from .promotion import evaluate_promotion_gates, promote_version, rollback_champion
from .registry import ModelBundle, load_model_by_alias, register_model_version
from .train import run_training

__all__ = [
    "CandidateResult",
    "ModelBundle",
    "benchmark_candidates",
    "build_preprocessor",
    "compute_global_shap",
    "compute_top_shap_drivers",
    "evaluate_promotion_gates",
    "load_model_by_alias",
    "promote_version",
    "register_model_version",
    "rollback_champion",
    "run_training",
]
