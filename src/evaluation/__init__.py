# Evaluation metrics and benchmarks
from .metrics import (
    # Recommendation metrics
    precision_at_k,
    recall_at_k,
    mrr,
    ndcg_at_k,
    hit_rate_at_k,
    compute_recommendation_metrics,
    RecommendationMetrics,
    # Generation metrics
    rouge_l_score,
    rouge_n_score,
    simple_bert_score,
    compute_generation_metrics,
    GenerationMetrics,
    # Explainability metrics
    faithfulness_score,
    plausibility_score,
    explanation_completeness,
    explanation_conciseness,
    compute_explainability_metrics,
    ExplainabilityMetrics,
    # Aggregate
    SystemEvaluation,
)
from .runner import (
    EvaluationRunner,
    EvaluationConfig,
    EvaluationResults,
    run_evaluation,
)

__all__ = [
    # Recommendation
    "precision_at_k",
    "recall_at_k",
    "mrr",
    "ndcg_at_k",
    "hit_rate_at_k",
    "compute_recommendation_metrics",
    "RecommendationMetrics",
    # Generation
    "rouge_l_score",
    "rouge_n_score",
    "simple_bert_score",
    "compute_generation_metrics",
    "GenerationMetrics",
    # Explainability
    "faithfulness_score",
    "plausibility_score",
    "explanation_completeness",
    "explanation_conciseness",
    "compute_explainability_metrics",
    "ExplainabilityMetrics",
    # Aggregate
    "SystemEvaluation",
    # Runner
    "EvaluationRunner",
    "EvaluationConfig",
    "EvaluationResults",
    "run_evaluation",
]
