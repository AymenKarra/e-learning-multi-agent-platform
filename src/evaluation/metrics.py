import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass


# ============================================================================
# Recommendation Metrics
# ============================================================================

def precision_at_k(recommended: List[str], relevant: List[str], k: int) -> float:
    """
    Precision@K: Proportion of recommended items that are relevant.

    Args:
        recommended: List of recommended item IDs (ordered by rank)
        relevant: List of relevant/ground-truth item IDs
        k: Number of top recommendations to consider

    Returns:
        Precision score (0 to 1)
    """
    if k <= 0:
        return 0.0

    recommended_k = recommended[:k]
    relevant_set = set(relevant)

    hits = sum(1 for item in recommended_k if item in relevant_set)
    return hits / k


def recall_at_k(recommended: List[str], relevant: List[str], k: int) -> float:
    """
    Recall@K: Proportion of relevant items that are recommended.

    Args:
        recommended: List of recommended item IDs (ordered by rank)
        relevant: List of relevant/ground-truth item IDs
        k: Number of top recommendations to consider

    Returns:
        Recall score (0 to 1)
    """
    if not relevant:
        return 0.0

    recommended_k = set(recommended[:k])
    relevant_set = set(relevant)

    hits = len(recommended_k & relevant_set)
    return hits / len(relevant_set)


def mrr(recommended: List[str], relevant: List[str]) -> float:
    """
    Mean Reciprocal Rank: 1 / rank of first relevant item.

    Args:
        recommended: List of recommended item IDs (ordered by rank)
        relevant: List of relevant/ground-truth item IDs

    Returns:
        MRR score (0 to 1)
    """
    relevant_set = set(relevant)

    for i, item in enumerate(recommended):
        if item in relevant_set:
            return 1.0 / (i + 1)

    return 0.0


def dcg_at_k(relevances: List[float], k: int) -> float:
    """
    Discounted Cumulative Gain at K.

    Args:
        relevances: List of relevance scores (ordered by rank)
        k: Number of top items to consider

    Returns:
        DCG score
    """
    relevances = relevances[:k]

    if not relevances:
        return 0.0

    dcg = relevances[0]
    for i, rel in enumerate(relevances[1:], start=2):
        dcg += rel / np.log2(i + 1)

    return dcg


def ndcg_at_k(recommended: List[str], relevant: Dict[str, float], k: int) -> float:
    """
    Normalized Discounted Cumulative Gain at K.

    Args:
        recommended: List of recommended item IDs (ordered by rank)
        relevant: Dict mapping item IDs to relevance scores
        k: Number of top items to consider

    Returns:
        NDCG score (0 to 1)
    """
    # Get relevance scores for recommended items
    relevances = [relevant.get(item, 0.0) for item in recommended[:k]]

    # Calculate DCG
    dcg = dcg_at_k(relevances, k)

    # Calculate ideal DCG (sorted by relevance)
    ideal_relevances = sorted(relevant.values(), reverse=True)[:k]
    idcg = dcg_at_k(ideal_relevances, k)

    if idcg == 0:
        return 0.0

    return dcg / idcg


def hit_rate_at_k(recommended: List[str], relevant: List[str], k: int) -> float:
    """
    Hit Rate@K: Whether any relevant item appears in top-k.

    Returns 1 if at least one relevant item is in top-k, 0 otherwise.
    """
    recommended_k = set(recommended[:k])
    relevant_set = set(relevant)

    return 1.0 if recommended_k & relevant_set else 0.0


@dataclass
class RecommendationMetrics:
    """Container for all recommendation metrics."""
    precision_at_1: float
    precision_at_3: float
    precision_at_5: float
    recall_at_3: float
    recall_at_5: float
    mrr: float
    ndcg_at_3: float
    ndcg_at_5: float
    hit_rate_at_3: float


def compute_recommendation_metrics(
    recommended: List[str],
    relevant: List[str],
    relevance_scores: Optional[Dict[str, float]] = None
) -> RecommendationMetrics:
    """
    Compute all recommendation metrics.

    Args:
        recommended: List of recommended item IDs (ordered by rank)
        relevant: List of relevant/ground-truth item IDs
        relevance_scores: Optional dict of item -> relevance score for NDCG

    Returns:
        RecommendationMetrics object
    """
    # Default relevance scores (binary)
    if relevance_scores is None:
        relevance_scores = {item: 1.0 for item in relevant}

    return RecommendationMetrics(
        precision_at_1=precision_at_k(recommended, relevant, 1),
        precision_at_3=precision_at_k(recommended, relevant, 3),
        precision_at_5=precision_at_k(recommended, relevant, 5),
        recall_at_3=recall_at_k(recommended, relevant, 3),
        recall_at_5=recall_at_k(recommended, relevant, 5),
        mrr=mrr(recommended, relevant),
        ndcg_at_3=ndcg_at_k(recommended, relevance_scores, 3),
        ndcg_at_5=ndcg_at_k(recommended, relevance_scores, 5),
        hit_rate_at_3=hit_rate_at_k(recommended, relevant, 3),
    )


# ============================================================================
# Generation Metrics
# ============================================================================

def rouge_l_score(reference: str, generated: str) -> Dict[str, float]:
    """
    ROUGE-L score based on Longest Common Subsequence.

    Args:
        reference: Reference/ground-truth text
        generated: Generated text

    Returns:
        Dict with precision, recall, and f1 scores
    """
    def lcs_length(s1: List[str], s2: List[str]) -> int:
        """Compute length of longest common subsequence."""
        m, n = len(s1), len(s2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]

        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if s1[i-1] == s2[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])

        return dp[m][n]

    # Tokenize
    ref_tokens = reference.lower().split()
    gen_tokens = generated.lower().split()

    if not ref_tokens or not gen_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    lcs_len = lcs_length(ref_tokens, gen_tokens)

    precision = lcs_len / len(gen_tokens) if gen_tokens else 0.0
    recall = lcs_len / len(ref_tokens) if ref_tokens else 0.0

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return {"precision": precision, "recall": recall, "f1": f1}


def rouge_n_score(reference: str, generated: str, n: int = 1) -> Dict[str, float]:
    """
    ROUGE-N score based on n-gram overlap.

    Args:
        reference: Reference/ground-truth text
        generated: Generated text
        n: n-gram size (1 for unigrams, 2 for bigrams)

    Returns:
        Dict with precision, recall, and f1 scores
    """
    def get_ngrams(tokens: List[str], n: int) -> List[Tuple]:
        """Extract n-grams from token list."""
        return [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]

    ref_tokens = reference.lower().split()
    gen_tokens = generated.lower().split()

    ref_ngrams = get_ngrams(ref_tokens, n)
    gen_ngrams = get_ngrams(gen_tokens, n)

    if not ref_ngrams or not gen_ngrams:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    # Count overlapping n-grams
    ref_set = set(ref_ngrams)
    gen_set = set(gen_ngrams)
    overlap = len(ref_set & gen_set)

    precision = overlap / len(gen_ngrams) if gen_ngrams else 0.0
    recall = overlap / len(ref_ngrams) if ref_ngrams else 0.0

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return {"precision": precision, "recall": recall, "f1": f1}


def simple_bert_score(reference: str, generated: str) -> Dict[str, float]:
    """
    Simplified semantic similarity score.

    Note: For actual BERTScore, use the bert-score library.
    This is a simplified version using word overlap with IDF weighting.

    Args:
        reference: Reference text
        generated: Generated text

    Returns:
        Dict with precision, recall, and f1 scores
    """
    # Simple word-level similarity (placeholder for BERTScore)
    ref_words = set(reference.lower().split())
    gen_words = set(generated.lower().split())

    if not ref_words or not gen_words:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    overlap = len(ref_words & gen_words)

    precision = overlap / len(gen_words)
    recall = overlap / len(ref_words)

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return {"precision": precision, "recall": recall, "f1": f1}


@dataclass
class GenerationMetrics:
    """Container for all generation metrics."""
    rouge_1: Dict[str, float]
    rouge_2: Dict[str, float]
    rouge_l: Dict[str, float]
    semantic_similarity: Dict[str, float]


def compute_generation_metrics(reference: str, generated: str) -> GenerationMetrics:
    """
    Compute all generation metrics.

    Args:
        reference: Reference/ground-truth text
        generated: Generated text

    Returns:
        GenerationMetrics object
    """
    return GenerationMetrics(
        rouge_1=rouge_n_score(reference, generated, n=1),
        rouge_2=rouge_n_score(reference, generated, n=2),
        rouge_l=rouge_l_score(reference, generated),
        semantic_similarity=simple_bert_score(reference, generated),
    )


# ============================================================================
# Explainability Metrics
# ============================================================================

def faithfulness_score(
    feature_importances: List[Dict[str, float]],
    predictions_without_features: List[float],
    original_prediction: float
) -> float:
    """
    Faithfulness: How well explanations reflect model behavior.

    Measures correlation between feature importance and prediction change
    when features are removed.

    Args:
        feature_importances: List of {feature: importance} dicts
        predictions_without_features: Predictions when each feature is removed
        original_prediction: Original model prediction

    Returns:
        Faithfulness score (0 to 1)
    """
    if not feature_importances or not predictions_without_features:
        return 0.0

    # Calculate prediction changes
    pred_changes = [abs(original_prediction - p) for p in predictions_without_features]

    # Get importance values (absolute)
    importances = [abs(list(f.values())[0]) for f in feature_importances]

    # Normalize
    if max(pred_changes) > 0:
        pred_changes = [p / max(pred_changes) for p in pred_changes]
    if max(importances) > 0:
        importances = [i / max(importances) for i in importances]

    # Calculate correlation (simplified)
    if len(importances) < 2:
        return 1.0

    # Spearman-like rank correlation
    import_ranks = np.argsort(np.argsort(importances))
    change_ranks = np.argsort(np.argsort(pred_changes))

    n = len(importances)
    d_squared = sum((import_ranks[i] - change_ranks[i])**2 for i in range(n))

    correlation = 1 - (6 * d_squared) / (n * (n**2 - 1))

    # Convert to 0-1 scale
    return (correlation + 1) / 2


def plausibility_score(
    explanation: str,
    expected_keywords: List[str],
    unexpected_keywords: List[str] = None
) -> float:
    """
    Plausibility: How reasonable/believable the explanation is.

    Checks if explanation contains expected concepts and avoids
    unexpected/contradictory concepts.

    Args:
        explanation: The generated explanation text
        expected_keywords: Keywords that should appear
        unexpected_keywords: Keywords that should NOT appear

    Returns:
        Plausibility score (0 to 1)
    """
    explanation_lower = explanation.lower()
    unexpected_keywords = unexpected_keywords or []

    # Check expected keywords
    expected_found = sum(1 for kw in expected_keywords if kw.lower() in explanation_lower)
    expected_score = expected_found / len(expected_keywords) if expected_keywords else 1.0

    # Check unexpected keywords (penalty)
    unexpected_found = sum(1 for kw in unexpected_keywords if kw.lower() in explanation_lower)
    unexpected_penalty = unexpected_found / len(unexpected_keywords) if unexpected_keywords else 0.0

    return max(0.0, expected_score - unexpected_penalty * 0.5)


def explanation_completeness(
    explanation: str,
    required_components: List[str]
) -> float:
    """
    Completeness: Whether explanation covers all required aspects.

    Args:
        explanation: The generated explanation
        required_components: List of components that should be addressed

    Returns:
        Completeness score (0 to 1)
    """
    explanation_lower = explanation.lower()

    found = sum(1 for comp in required_components if comp.lower() in explanation_lower)

    return found / len(required_components) if required_components else 1.0


def explanation_conciseness(explanation: str, max_words: int = 100) -> float:
    """
    Conciseness: Whether explanation is appropriately brief.

    Args:
        explanation: The generated explanation
        max_words: Target maximum word count

    Returns:
        Conciseness score (0 to 1)
    """
    word_count = len(explanation.split())

    if word_count <= max_words:
        return 1.0
    else:
        # Gradually decrease score for longer explanations
        return max(0.0, 1.0 - (word_count - max_words) / max_words)


@dataclass
class ExplainabilityMetrics:
    """Container for all explainability metrics."""
    plausibility: float
    completeness: float
    conciseness: float
    overall: float


def compute_explainability_metrics(
    explanation: str,
    expected_keywords: List[str],
    required_components: List[str],
    max_words: int = 100
) -> ExplainabilityMetrics:
    """
    Compute all explainability metrics.

    Args:
        explanation: The generated explanation
        expected_keywords: Keywords expected in explanation
        required_components: Components that should be addressed
        max_words: Target maximum word count

    Returns:
        ExplainabilityMetrics object
    """
    plausibility = plausibility_score(explanation, expected_keywords)
    completeness = explanation_completeness(explanation, required_components)
    conciseness = explanation_conciseness(explanation, max_words)

    # Overall score (weighted average)
    overall = 0.4 * plausibility + 0.4 * completeness + 0.2 * conciseness

    return ExplainabilityMetrics(
        plausibility=plausibility,
        completeness=completeness,
        conciseness=conciseness,
        overall=overall,
    )


# ============================================================================
# Aggregate Evaluation
# ============================================================================

@dataclass
class SystemEvaluation:
    """Complete system evaluation results."""
    recommendation: RecommendationMetrics
    generation: GenerationMetrics
    explainability: ExplainabilityMetrics

    def summary(self) -> Dict[str, float]:
        """Get summary metrics."""
        return {
            "rec_ndcg@5": self.recommendation.ndcg_at_5,
            "rec_mrr": self.recommendation.mrr,
            "rec_precision@3": self.recommendation.precision_at_3,
            "gen_rouge_l_f1": self.generation.rouge_l["f1"],
            "gen_rouge_1_f1": self.generation.rouge_1["f1"],
            "xai_plausibility": self.explainability.plausibility,
            "xai_completeness": self.explainability.completeness,
            "xai_overall": self.explainability.overall,
        }
