# Explainable AI module
# SHAP, Counterfactual, and Reasoning Chain explanations

from .explainers import (
    SHAPExplainer,
    ProfileSHAPExplainer,
    compute_feature_importance,
    generate_counterfactual,
    build_reasoning_chain,
    build_path_reasoning,
    FeatureImportance,
    Counterfactual,
    SHAP_AVAILABLE,
    PROFILE_FEATURES,
)

__all__ = [
    "SHAPExplainer",
    "ProfileSHAPExplainer",
    "compute_feature_importance",
    "generate_counterfactual",
    "build_reasoning_chain",
    "build_path_reasoning",
    "FeatureImportance",
    "Counterfactual",
    "SHAP_AVAILABLE",
    "PROFILE_FEATURES",
]
