from typing import Any, Dict, List, Optional
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from pathlib import Path

load_dotenv()

from .base import BaseAgent, AgentType
from ..data.models import LearnerProfile, StudentData, LearningStyle, DifficultyLevel, EngagementLevel
from ..data.cluster_profiles import (
    load_clusters,
    assign_cluster,
    get_cluster_profile,
    ClusterProfile,
    CLUSTER_FEATURES,
    DEFAULT_CLUSTERS_PATH
)


class ProfilingAgent(BaseAgent):
    """
    Agent that analyzes and profiles learners using cluster-based approach.

    Uses pre-computed clusters from OULAD data to assign profiles
    and determine learner characteristics.
    """

    def __init__(self, openai_client: Optional[OpenAI] = None):
        super().__init__(AgentType.PROFILING)
        self.client = openai_client or OpenAI()

        # Load cluster data
        self._clusters_loaded = False
        self.cluster_profiles: List[ClusterProfile] = []
        self.kmeans = None
        self.scaler = None

        self._try_load_clusters()

    def _try_load_clusters(self) -> None:
        """Try to load cluster data. Gracefully handle missing files."""
        try:
            self.cluster_profiles, self.kmeans, self.scaler = load_clusters()
            self._clusters_loaded = True
        except FileNotFoundError:
            # Clusters not yet generated - will use fallback
            self._clusters_loaded = False

    def get_capabilities(self) -> List[str]:
        return [
            "Assign learners to profile clusters",
            "Analyze learner profiles",
            "Detect learning styles from cluster",
            "Identify strengths and weaknesses",
            "Generate profile summaries",
        ]

    async def process(self, input_data: Dict[str, Any]) -> LearnerProfile:
        """
        Process a profiling request.

        Input can contain:
        - "student_data": StudentData to analyze and convert to LearnerProfile
        - "action": "analyze" (default)
        
        Returns:
            LearnerProfile object
        """
        action = input_data.get("action", "analyze")

        if action == "analyze":
            student_data = input_data["student_data"]
            return await self.analyze_profile(student_data)
        else:
            raise ValueError(f"Unknown action: {action}")

    async def analyze_profile(self, student_data: StudentData) -> LearnerProfile:
        """
        Analyze student data and return a LearnerProfile.

        Assigns learner to a cluster and creates a profile with cluster-based characteristics.
        """
        # Try to assign cluster if we have the model
        cluster_info = self._assign_to_cluster_from_data(student_data)

        # Calculate engagement score from data
        engagement_score = self._calculate_engagement_score(student_data)
        
        # Determine engagement level
        if engagement_score > 0.7:
            engagement_level = EngagementLevel.HIGH
        elif engagement_score > 0.3:
            engagement_level = EngagementLevel.MEDIUM
        else:
            engagement_level = EngagementLevel.LOW

        # Map cluster characteristics to enums
        learning_style_str = cluster_info.get("learning_style", "mixed")
        style_map = {
            "visual": LearningStyle.VISUAL,
            "auditory": LearningStyle.AUDITORY,
            "reading_writing": LearningStyle.READING_WRITING,
            "kinesthetic": LearningStyle.KINESTHETIC,
            "mixed": LearningStyle.MIXED
        }
        learning_style = style_map.get(learning_style_str, LearningStyle.MIXED)

        level_str = cluster_info.get("level", "intermediate")
        level_map = {
            "beginner": DifficultyLevel.BEGINNER,
            "intermediate": DifficultyLevel.INTERMEDIATE,
            "advanced": DifficultyLevel.ADVANCED
        }
        current_level = level_map.get(level_str, DifficultyLevel.INTERMEDIATE)

        # Create LearnerProfile
        profile = LearnerProfile(
            learner_id=student_data.learner_id,
            cluster_id=cluster_info.get("cluster_id"),
            cluster_name=cluster_info.get("cluster_name"),
            learning_style=learning_style,
            current_level=current_level,
            engagement_level=engagement_level,
            completed_courses=student_data.completed_courses,
            quiz_scores=student_data.quiz_scores,
            engagement_score=engagement_score
        )

        return profile

    def _assign_to_cluster_from_data(self, student_data: StudentData) -> Dict[str, Any]:
        """
        Assign a learner to a cluster based on their raw features.

        Returns cluster characteristics or defaults if clustering unavailable.
        """
        if not self._clusters_loaded or self.kmeans is None or self.scaler is None:
            # Return defaults based on student data
            return self._get_default_cluster_info_from_data(student_data)

        # Build feature vector from student data
        learner_features = {
            "average_clicks": student_data.average_clicks,
            "avg_score": student_data.avg_score,
            "num_assessments": student_data.num_assessments,
            "studied_credits": student_data.studied_credits,
            "num_of_prev_attempts": student_data.num_of_prev_attempts
        }

        # Assign to cluster
        cluster_id = assign_cluster(learner_features, self.kmeans, self.scaler)
        cluster_profile = get_cluster_profile(cluster_id, self.cluster_profiles)

        if cluster_profile:
            return {
                "cluster_id": cluster_profile.cluster_id,
                "cluster_name": cluster_profile.name,
                "level": cluster_profile.level,
                "learning_style": cluster_profile.learning_style,
                "engagement_level": cluster_profile.engagement_level,
                "description": cluster_profile.description,
                "typical_score_range": cluster_profile.typical_score_range
            }

        return self._get_default_cluster_info_from_data(student_data)

    def _get_default_cluster_info_from_data(self, student_data: StudentData) -> Dict[str, Any]:
        """Get default cluster info when clustering is unavailable."""
        # Determine level from average score
        avg_score = student_data.avg_score
        if avg_score >= 70:
            level = "advanced"
        elif avg_score >= 50:
            level = "intermediate"
        else:
            level = "beginner"

        # Determine engagement level from clicks and score (thresholds for average clicks)
        if student_data.average_clicks > 50 and avg_score > 60:
            engagement_level = "high"
        elif student_data.average_clicks > 15:
            engagement_level = "medium"
        else:
            engagement_level = "low"

        return {
            "cluster_id": None,
            "cluster_name": None,
            "level": level,
            "learning_style": "mixed",
            "engagement_level": engagement_level,
            "description": "Profile based on individual data (cluster model not available)."
        }
    
    def _calculate_engagement_score(self, student_data: StudentData) -> float:
        """Calculate engagement score from student data."""
        # Normalize clicks (assuming max ~100 average clicks)
        clicks_norm = min(student_data.average_clicks / 100.0, 1.0)
        
        # Normalize score (0-100 -> 0-1)
        score_norm = student_data.avg_score / 100.0
        
        # Normalize assessments (assuming max ~20 assessments)
        assessments_norm = min(student_data.num_assessments / 20.0, 1.0)
        
        # Weighted combination
        engagement_score = (clicks_norm * 0.4 + score_norm * 0.4 + assessments_norm * 0.2)
        
        return min(max(engagement_score, 0.0), 1.0)


