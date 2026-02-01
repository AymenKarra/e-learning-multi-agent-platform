import json
import random
import asyncio
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from openai import OpenAI

from .metrics import (
    ndcg_at_k,
    faithfulness_score,
    plausibility_score,
)
from ..agents.recommendation import RecommendationAgent
from ..agents.content_generator import ContentGeneratorAgent
from ..agents.xai import XAIAgent
from ..data.models import LearnerProfile, DifficultyLevel, LearningStyle, EngagementLevel
from ..data.course_graph import load_course_graph


@dataclass
class EvaluationConfig:
    """Configuration for evaluation run."""
    train_ratio: float = 0.8
    relevance_threshold: float = 4.0  # rating >= 4.0 is relevant
    k_values: List[int] = field(default_factory=lambda: [3, 5, 10])
    num_content_samples: int = 5
    num_xai_samples: int = 5
    random_seed: int = 42


@dataclass
class EvaluationResults:
    """Aggregated evaluation results."""
    # Recommendation
    ndcg_at_5: float
    ndcg_at_3: float
    num_users_evaluated: int

    # Generation
    embedding_similarity: float
    num_content_samples: int

    # XAI
    faithfulness: float
    plausibility: float
    num_xai_samples: int

    # Metadata
    timestamp: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "recommendation": {
                "ndcg_5": round(self.ndcg_at_5, 4),
                "ndcg_3": round(self.ndcg_at_3, 4),
                "num_users": self.num_users_evaluated
            },
            "generation": {
                "embedding_similarity": round(self.embedding_similarity, 4),
                "num_samples": self.num_content_samples
            },
            "xai": {
                "faithfulness": round(self.faithfulness, 4),
                "plausibility": round(self.plausibility, 4),
                "num_samples": self.num_xai_samples
            },
            "timestamp": self.timestamp
        }


class EvaluationRunner:
    """
    Runs evaluation for the e-learning recommendation system.

    Evaluates:
    - Recommendation quality via NDCG@K on hybrid pipeline
    - Generation quality via embedding similarity
    - XAI quality via faithfulness and plausibility
    """

    def __init__(self, config: Optional[EvaluationConfig] = None):
        self.config = config or EvaluationConfig()
        self.course_graph = load_course_graph()
        self.openai = OpenAI()

        # Results storage
        self.user_ndcg_scores: List[Tuple[str, float, float]] = []  # (user_id, ndcg@3, ndcg@5)
        self.content_similarities: List[float] = []
        self.xai_faithfulness: List[float] = []
        self.xai_plausibility: List[float] = []

    def load_and_split_ratings(self) -> Tuple[Dict[str, List[Dict]], Dict[str, List[Dict]]]:
        """
        Load user_ratings.json and split into train/test per user.

        Returns:
            Tuple of (train_ratings_by_user, test_ratings_by_user)
        """
        project_root = Path(__file__).parent.parent.parent
        json_path = project_root / "data" / "user_ratings.json"

        with open(json_path, 'r') as f:
            data = json.load(f)

        ratings = data.get('ratings', [])

        # Group ratings by user
        ratings_by_user: Dict[str, List[Dict]] = {}
        for r in ratings:
            user_id = r.get('student_id') or r.get('user_id')
            if user_id not in ratings_by_user:
                ratings_by_user[user_id] = []
            ratings_by_user[user_id].append(r)

        # Split for each user (80/20)
        random.seed(self.config.random_seed)
        train_by_user = {}
        test_by_user = {}

        for user_id, user_ratings in ratings_by_user.items():
            # Skip users with too few ratings
            if len(user_ratings) < 3:
                continue

            shuffled = user_ratings.copy()
            random.shuffle(shuffled)

            split_idx = int(len(shuffled) * self.config.train_ratio)
            split_idx = max(1, min(split_idx, len(shuffled) - 1))

            train_by_user[user_id] = shuffled[:split_idx]
            test_by_user[user_id] = shuffled[split_idx:]

        return train_by_user, test_by_user

    async def evaluate_recommendations(
        self,
        train_by_user: Dict[str, List[Dict]],
        test_by_user: Dict[str, List[Dict]]
    ) -> None:
        """
        Evaluate recommendation quality using NDCG@K.

        Tests the full hybrid pipeline (SVD CF → LLM ranking).
        """
        print("  Initializing recommendation agent...")
        recommendation_agent = RecommendationAgent(course_graph=self.course_graph)

        for user_id in list(test_by_user.keys())[:20]:  # Limit for efficiency
            train_ratings = train_by_user.get(user_id, [])
            test_ratings = test_by_user[user_id]

            if not test_ratings:
                continue

            # Build profile from train data
            completed_courses = set(
                r.get('course') or r.get('course_id')
                for r in train_ratings
            )

            profile = LearnerProfile(
                learner_id=user_id,
                completed_courses=list(completed_courses),
                current_level=DifficultyLevel.INTERMEDIATE,
                learning_style=LearningStyle.MIXED,
                engagement_level=EngagementLevel.MEDIUM,
                engagement_score=0.5
            )

            # Get recommendations from hybrid pipeline
            try:
                recommendations = await recommendation_agent.get_recommendations(
                    profile=profile,
                    completed=completed_courses,
                    num_recommendations=10
                )
            except Exception as e:
                print(f"    Error for user {user_id}: {e}")
                continue

            recommended_ids = [r['course_id'] for r in recommendations]

            # Build relevance scores from test ratings
            # Higher rating = higher relevance (normalized to 0-1)
            relevance_scores = {}
            for r in test_ratings:
                course_id = r.get('course') or r.get('course_id')
                rating = r.get('rating', 0)
                if rating >= self.config.relevance_threshold:
                    relevance_scores[course_id] = (rating - 1) / 4.0  # Normalize 1-5 to 0-1

            if relevance_scores:
                ndcg_3 = ndcg_at_k(recommended_ids, relevance_scores, k=3)
                ndcg_5 = ndcg_at_k(recommended_ids, relevance_scores, k=5)
                self.user_ndcg_scores.append((user_id, ndcg_3, ndcg_5))
                print(f"    User {user_id}: NDCG@3={ndcg_3:.3f}, NDCG@5={ndcg_5:.3f}")

    def _get_embedding(self, text: str) -> List[float]:
        """Get OpenAI embedding for text."""
        response = self.openai.embeddings.create(
            input=text.replace("\n", " ").strip()[:8000],
            model="text-embedding-3-small"
        )
        return response.data[0].embedding

    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Compute cosine similarity between two vectors."""
        a = np.array(vec1)
        b = np.array(vec2)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    async def evaluate_generation(self) -> None:
        """
        Evaluate content generation using embedding similarity.

        Generates content and compares embeddings with reference content.
        """
        content_agent = ContentGeneratorAgent()

        # Sample topics with reference descriptions
        samples = [
            {
                "topic": "Python data structures",
                "reference": "Python provides lists, dictionaries, tuples, and sets as built-in data structures. Lists are ordered mutable sequences. Dictionaries store key-value pairs with O(1) lookup. Tuples are immutable sequences. Sets contain unique elements."
            },
            {
                "topic": "Machine learning basics",
                "reference": "Machine learning enables systems to learn from data. Supervised learning uses labeled data. Unsupervised learning finds patterns. Common algorithms include linear regression, decision trees, and neural networks."
            },
            {
                "topic": "SQL fundamentals",
                "reference": "SQL is used to query relational databases. SELECT retrieves data. INSERT adds records. UPDATE modifies data. JOIN combines tables. WHERE filters results."
            },
            {
                "topic": "Data visualization",
                "reference": "Data visualization presents data graphically. Charts include bar, line, scatter, and pie. Good visualizations are clear and accurate. Libraries like matplotlib and seaborn are commonly used."
            },
            {
                "topic": "Statistics basics",
                "reference": "Statistics analyzes data to find patterns. Descriptive statistics summarize data with mean, median, mode. Inferential statistics draw conclusions from samples. Probability measures likelihood of events."
            }
        ]

        for sample in samples[:self.config.num_content_samples]:
            try:
                # Generate content
                result = await content_agent.generate_content(
                    topic=sample["topic"],
                    difficulty="intermediate"
                )
                generated_text = result.get("content", "")

                if not generated_text:
                    continue

                # Get embeddings
                ref_embedding = self._get_embedding(sample["reference"])
                gen_embedding = self._get_embedding(generated_text)

                # Compute similarity
                similarity = self._cosine_similarity(ref_embedding, gen_embedding)
                self.content_similarities.append(similarity)
                print(f"    Topic '{sample['topic']}': similarity={similarity:.3f}")

            except Exception as e:
                print(f"    Error for topic '{sample['topic']}': {e}")

    async def evaluate_xai(self) -> None:
        """
        Evaluate XAI using faithfulness and plausibility.
        """
        xai_agent = XAIAgent(course_graph=self.course_graph)

        # Expected keywords for educational recommendations
        expected_keywords = [
            "level", "difficulty", "learning", "course", "skill",
            "recommend", "match", "suitable", "progress", "style"
        ]

        # Create sample profiles and recommendations
        sample_data = [
            ("beginner", "python_basics"),
            ("intermediate", "data_analysis"),
            ("advanced", "ml_advanced"),
            ("beginner", "math_basics"),
            ("intermediate", "stats_basics")
        ]

        for i, (level, course_id) in enumerate(sample_data[:self.config.num_xai_samples]):
            try:
                profile = LearnerProfile(
                    learner_id=f"eval_user_{i}",
                    completed_courses=[],
                    current_level=DifficultyLevel(level),
                    learning_style=LearningStyle.MIXED,
                    engagement_level=EngagementLevel.MEDIUM,
                    engagement_score=0.5
                )

                recommendations = [{
                    "course_id": course_id,
                    "title": course_id.replace("_", " ").title(),
                    "difficulty": level,
                    "cf_score": 4.0,
                    "topics": ["programming", "data"]
                }]

                # Get explanation
                result = await xai_agent.explain_recommendation(
                    profile=profile,
                    recommendations=recommendations
                )

                explanations = result.get("explanations", [])
                if explanations:
                    explanation_text = explanations[0].get("explanation", "")

                    # Compute plausibility
                    plaus = plausibility_score(explanation_text, expected_keywords)
                    self.xai_plausibility.append(plaus)

                    # Simplified faithfulness (check if explanation mentions key factors)
                    faith_keywords = ["level", "style", "rating", "similar", "match"]
                    faith = plausibility_score(explanation_text, faith_keywords)
                    self.xai_faithfulness.append(faith)

                    print(f"    Sample {i+1}: faithfulness={faith:.3f}, plausibility={plaus:.3f}")

            except Exception as e:
                print(f"    Error for sample {i+1}: {e}")

    async def run_full_evaluation(self) -> EvaluationResults:
        """
        Run the complete evaluation pipeline.
        """
        print("=" * 50)
        print("Starting Evaluation Pipeline")
        print("=" * 50)

        # Step 1: Load and split data
        print("\n[1/4] Loading and splitting ratings data...")
        train_by_user, test_by_user = self.load_and_split_ratings()
        print(f"  Train users: {len(train_by_user)}, Test users: {len(test_by_user)}")

        # Step 2: Evaluate recommendations
        print("\n[2/4] Evaluating recommendations (NDCG@K)...")
        await self.evaluate_recommendations(train_by_user, test_by_user)

        # Step 3: Evaluate content generation
        print("\n[3/4] Evaluating content generation (embedding similarity)...")
        await self.evaluate_generation()

        # Step 4: Evaluate XAI
        print("\n[4/4] Evaluating XAI (faithfulness + plausibility)...")
        await self.evaluate_xai()

        # Aggregate results
        results = self._aggregate_results()

        print("\n" + "=" * 50)
        print("Evaluation Complete")
        print("=" * 50)
        print(json.dumps(results.to_dict(), indent=2))

        return results

    def _aggregate_results(self) -> EvaluationResults:
        """Aggregate all evaluation metrics."""
        # Recommendation metrics
        if self.user_ndcg_scores:
            avg_ndcg_3 = np.mean([s[1] for s in self.user_ndcg_scores])
            avg_ndcg_5 = np.mean([s[2] for s in self.user_ndcg_scores])
        else:
            avg_ndcg_3 = avg_ndcg_5 = 0.0

        # Generation metrics
        avg_similarity = np.mean(self.content_similarities) if self.content_similarities else 0.0

        # XAI metrics
        avg_faithfulness = np.mean(self.xai_faithfulness) if self.xai_faithfulness else 0.0
        avg_plausibility = np.mean(self.xai_plausibility) if self.xai_plausibility else 0.0

        return EvaluationResults(
            ndcg_at_5=float(avg_ndcg_5),
            ndcg_at_3=float(avg_ndcg_3),
            num_users_evaluated=len(self.user_ndcg_scores),
            embedding_similarity=float(avg_similarity),
            num_content_samples=len(self.content_similarities),
            faithfulness=float(avg_faithfulness),
            plausibility=float(avg_plausibility),
            num_xai_samples=len(self.xai_plausibility),
            timestamp=datetime.now().isoformat()
        )

    def export_results(self, output_path: str) -> None:
        """Export evaluation results to JSON file."""
        results = self._aggregate_results()

        with open(output_path, 'w') as f:
            json.dump(results.to_dict(), f, indent=2)

        print(f"Results exported to: {output_path}")


async def run_evaluation(
    output_path: Optional[str] = None,
    train_ratio: float = 0.8
) -> EvaluationResults:
    """
    Convenience function to run evaluation.

    Args:
        output_path: Optional path to export results JSON
        train_ratio: Train/test split ratio (default 0.8)

    Returns:
        EvaluationResults with all metrics
    """
    config = EvaluationConfig(train_ratio=train_ratio)
    runner = EvaluationRunner(config=config)
    results = await runner.run_full_evaluation()

    if output_path:
        runner.export_results(output_path)

    return results
