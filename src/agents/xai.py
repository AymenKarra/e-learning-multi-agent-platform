import json
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
from openai import OpenAI

from .base import BaseAgent, AgentType
from ..data.models import LearnerProfile, StudentData
from ..data.course_graph import CourseGraph, load_course_graph
from ..data.cluster_profiles import load_clusters, CLUSTER_FEATURES
from ..xai.explainers import (
    SHAPExplainer,
    ProfileSHAPExplainer,
    build_reasoning_chain,
    build_path_reasoning,
    SHAP_AVAILABLE,
)

load_dotenv()


class XAIAgent(BaseAgent):
    """
    Agent that provides explanations for the e-learning system.

    4 Actions:
    - explain_profiling: SHAP on clustering features (why this cluster?)
    - explain_recommendation: LLM explanation (courses based on ratings + profile)
    - explain_path: Prerequisite reasoning (why this learning path?)
    - explain_content: Profile and content adaptation explanation
    """

    def __init__(
        self,
        course_graph: Optional[CourseGraph] = None,
        openai_client: Optional[OpenAI] = None
    ):
        super().__init__(AgentType.XAI)
        self.graph = course_graph or load_course_graph()
        self.client = openai_client or OpenAI()

        # Existing recommendation explainer
        self.shap_explainer = SHAPExplainer()

        # Profile SHAP explainer for cluster assignment
        self.profile_shap_explainer = None
        self.cluster_profiles = []
        self._init_profile_explainer()

    def _init_profile_explainer(self):
        """Initialize profile SHAP explainer with KMeans model."""
        try:
            profiles, kmeans, scaler = load_clusters()
            if kmeans and scaler:
                self.profile_shap_explainer = ProfileSHAPExplainer(
                    kmeans_model=kmeans,
                    scaler=scaler
                )
                self.cluster_profiles = profiles
        except FileNotFoundError:
            self.profile_shap_explainer = None
            self.cluster_profiles = []

    def get_capabilities(self) -> List[str]:
        return [
            "Explain profiling decisions with SHAP",
            "Explain recommendations with LLM",
            "Explain learning paths with prerequisite reasoning",
            "Explain content adaptation",
            f"SHAP library: {'available' if SHAP_AVAILABLE else 'not installed'}",
            f"Profile SHAP: {'available' if self.profile_shap_explainer else 'not available'}",
        ]

    async def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process an explanation request.

        Actions:
        - "explain_profiling": Explain cluster assignment with SHAP
        - "explain_recommendation": Explain recommendations with LLM
        - "explain_path": Explain learning path with prerequisite reasoning
        - "explain_content": Explain content adaptation
        - "full" (legacy): Get all explanation types for a recommendation
        """
        action = input_data.get("action", "explain_recommendation")

        if action == "explain_profiling":
            return await self.explain_profiling(
                student_data=input_data["student_data"],
                cluster_id=input_data["cluster_id"],
                cluster_name=input_data.get("cluster_name", "")
            )

        elif action == "explain_recommendation":
            return await self.explain_recommendation(
                profile=input_data["profile"],
                recommendations=input_data["recommendations"]
            )

        elif action == "explain_path":
            return await self.explain_path(
                learning_path=input_data["learning_path"],
                completed_courses=input_data.get("completed_courses", []),
                profile=input_data.get("profile")
            )

        elif action == "explain_content":
            return await self.explain_content(
                profile=input_data["profile"],
                content_adaptations=input_data.get("content_adaptations", {})
            )

        # Legacy support for full explanation
        elif action == "full":
            return await self.get_full_explanation(
                profile=input_data["profile"],
                course_id=input_data["course_id"],
                score=input_data.get("score", 0.5)
            )

        else:
            return {"error": f"Unknown action: {action}"}

    # =========================================================================
    # Action 1: Explain Profiling (SHAP)
    # =========================================================================

    async def explain_profiling(
        self,
        student_data: StudentData,
        cluster_id: int,
        cluster_name: str
    ) -> Dict[str, Any]:
        """
        Explain why a learner was assigned to a specific cluster.
        Uses SHAP on the 5 clustering features.

        Args:
            student_data: Raw student interaction data
            cluster_id: Assigned cluster ID
            cluster_name: Name of the cluster

        Returns:
            Dict with feature importance and explanation
        """
        if not self.profile_shap_explainer:
            return {
                "error": "Profile SHAP explainer not available. Run setup_clusters.py first.",
                "cluster_id": cluster_id,
                "cluster_name": cluster_name
            }

        # Convert StudentData to dict for SHAP
        if hasattr(student_data, 'average_clicks'):
            student_dict = {
                "average_clicks": student_data.average_clicks,
                "avg_score": student_data.avg_score,
                "num_assessments": student_data.num_assessments,
                "studied_credits": student_data.studied_credits,
                "num_of_prev_attempts": student_data.num_of_prev_attempts
            }
        else:
            student_dict = student_data

        try:
            importances = self.profile_shap_explainer.explain(
                student_dict, cluster_id, cluster_name
            )

            # Generate natural language summary
            top_features = importances[:3]
            summary = self._generate_profiling_summary(
                top_features, cluster_name, student_dict
            )

            return {
                "method": "Profile SHAP",
                "cluster_id": cluster_id,
                "cluster_name": cluster_name,
                "features": [
                    {
                        "feature": imp.feature_name,
                        "value": imp.value,
                        "importance": imp.importance,
                        "description": imp.description
                    }
                    for imp in importances
                ],
                "summary": summary,
                "clustering_features_used": CLUSTER_FEATURES
            }
        except Exception as e:
            return {
                "error": f"SHAP explanation failed: {str(e)}",
                "cluster_id": cluster_id
            }

    def _generate_profiling_summary(
        self,
        top_features: List,
        cluster_name: str,
        student_dict: Dict
    ) -> str:
        """Generate a natural language summary of profiling."""
        feature_texts = []
        for f in top_features:
            if f.importance > 0:
                feature_texts.append(f"high {f.feature_name.replace('_', ' ')}")
            else:
                feature_texts.append(f"low {f.feature_name.replace('_', ' ')}")

        return (
            f"You were assigned to '{cluster_name}' primarily because of your "
            f"{', '.join(feature_texts[:2])}. "
            f"Your average score of {student_dict.get('avg_score', 0):.0f}% and "
            f"{student_dict.get('average_clicks', 0):.0f} average clicks were key factors."
        )

    # =========================================================================
    # Action 2: Explain Recommendation (LLM)
    # =========================================================================

    async def explain_recommendation(
        self,
        profile: LearnerProfile,
        recommendations: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Explain recommendations using LLM.

        Returns one explanation per course based on CF score and profile match.

        Args:
            profile: LearnerProfile with learning characteristics
            recommendations: List of recommended courses (each may have cf_score)

        Returns:
            Dict with explanations: list of {"course_id": str, "explanation": str}
        """
        # Extract profile values safely
        learning_style = profile.learning_style.value if profile.learning_style else 'mixed'
        current_level = profile.current_level.value if profile.current_level else 'intermediate'
        engagement_level = profile.engagement_level.value if hasattr(profile, 'engagement_level') and profile.engagement_level else 'medium'

        # Build context for LLM
        profile_context = f"""
Learner Profile:
- Learning Style: {learning_style}
- Current Level: {current_level}
- Engagement Level: {engagement_level}
- Completed Courses: {len(profile.completed_courses)} courses
- Cluster: {profile.cluster_name or 'Not assigned'}
"""

        course_list = []
        for rec in recommendations[:5]:
            cf_score = rec.get("cf_score", rec.get("score", 0.0))
            course_id = rec.get("course_id", "")
            course_list.append(
                f"- course_id: {course_id} | {rec.get('title', course_id or 'Unknown')} "
                f"({rec.get('difficulty', 'intermediate')}) | cf_score: {cf_score:.2f}"
            )

        prompt = f"""Explain why each of these courses is recommended for this learner.

{profile_context}

Recommended Courses:
{chr(10).join(course_list)}

Return a JSON array with one object per course. Each object must have exactly:
- "course_id": the course_id string from the list above
- "explanation": 2-3 sentences for that course (collaborative filtering + profile match)

Example format:
[{{"course_id": "AAA", "explanation": "..."}}, {{"course_id": "BBB", "explanation": "..."}}]

Output only the JSON array, no other text."""

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "system",
                        "content": "You are a learning advisor. Output only valid JSON."
                    },
                    {"role": "user", "content": prompt}
                ],
                max_tokens=800,
                temperature=0.5
            )
            raw = response.choices[0].message.content.strip()
            # Strip markdown code fence if present
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
            explanations_list = json.loads(raw)
            if not isinstance(explanations_list, list):
                explanations_list = []
            # Normalize to list of {course_id, explanation}
            explanations_list = [
                {"course_id": str(item.get("course_id", "")), "explanation": str(item.get("explanation", ""))}
                for item in explanations_list
                if isinstance(item, dict)
            ]
        except Exception:
            # Fallback: one generic explanation per course from input
            explanations_list = [
                {
                    "course_id": rec.get("course_id", ""),
                    "explanation": (
                        f"This course is recommended based on your {current_level} level "
                        f"and ratings from similar learners with {learning_style} learning style."
                    )
                }
                for rec in recommendations[:5]
            ]

        return {
            "method": "LLM Explanation",
            "learner_id": profile.learner_id,
            "profile_summary": {
                "level": current_level,
                "style": learning_style,
                "engagement": engagement_level
            },
            "explanations": explanations_list,
            "recommendation_count": len(recommendations),
            "factors": ["collaborative_filtering", "profile_matching", "level_alignment"]
        }

    # =========================================================================
    # Action 3: Explain Path (Prerequisite Reasoning)
    # =========================================================================

    async def explain_path(
        self,
        learning_path: List[Dict[str, Any]],
        completed_courses: List[str],
        profile: Optional[LearnerProfile] = None
    ) -> Dict[str, Any]:
        """
        Explain the learning path based on prerequisites.

        Args:
            learning_path: Ordered list of courses in the path
            completed_courses: Already completed course IDs
            profile: Optional learner profile for personalization

        Returns:
            Dict with step-by-step prerequisite reasoning
        """
        # Build prerequisite graph from course graph
        prereq_graph = {}
        for course_id, course in self.graph.courses.items():
            prereq_graph[course_id] = course.prerequisites

        # Get reasoning steps
        reasoning_steps = build_path_reasoning(
            learning_path=learning_path,
            completed_courses=completed_courses,
            prerequisite_graph=prereq_graph
        )

        # Add personalized tips if profile available
        adaptations = []
        if profile:
            level_map = {"beginner": 0, "intermediate": 1, "advanced": 2}
            learner_level = level_map.get(
                profile.current_level.value if profile.current_level else "intermediate",
                1
            )

            for course in learning_path:
                course_level = level_map.get(course.get("difficulty", "intermediate"), 1)
                if course_level > learner_level + 1:
                    adaptations.append(
                        f"'{course.get('title', course.get('course_id', 'Course'))}' may be challenging - consider extra practice."
                    )

        # Generate natural language summary
        if learning_path:
            first_course = learning_path[0].get("title", learning_path[0].get("course_id", "the first course"))
            last_course = learning_path[-1].get("title", learning_path[-1].get("course_id", "your goal"))
            summary = (
                f"This path starts with '{first_course}' and builds towards '{last_course}'. "
                f"Each course prepares you for the next by ensuring prerequisite knowledge. "
                f"You already have {len(completed_courses)} course(s) completed."
            )
        else:
            summary = "The learning path is empty or the goal has already been achieved."

        return {
            "method": "Prerequisite Reasoning",
            "path_length": len(learning_path),
            "completed_count": len(completed_courses),
            "reasoning_steps": reasoning_steps,
            "summary": summary,
            "adaptations": adaptations,
            "prerequisite_graph_used": True
        }

    # =========================================================================
    # Action 4: Explain Content (Profile & Adaptation)
    # =========================================================================

    async def explain_content(
        self,
        profile: LearnerProfile,
        content_adaptations: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Explain why a specific profile was chosen and how content was adapted.

        Args:
            profile: LearnerProfile with cluster-based characteristics
            content_adaptations: Optional dict with specific adaptations made

        Returns:
            Dict explaining profile selection and content adaptation
        """
        content_adaptations = content_adaptations or {}

        # Extract profile values safely
        learning_style = profile.learning_style.value if profile.learning_style else 'mixed'
        current_level = profile.current_level.value if profile.current_level else 'intermediate'
        engagement_level = profile.engagement_level.value if hasattr(profile, 'engagement_level') and profile.engagement_level else 'medium'

        # Build explanation of profile characteristics
        profile_reasons = []

        if profile.cluster_id is not None:
            profile_reasons.append(
                f"Your interaction patterns placed you in the '{profile.cluster_name}' "
                f"learner cluster (Cluster {profile.cluster_id})."
            )

        style_emphasis = {
            "visual": "visual elements like diagrams and videos",
            "auditory": "audio explanations and discussions",
            "reading_writing": "text-based materials and note-taking",
            "kinesthetic": "hands-on exercises and practical examples",
            "mixed": "a variety of content formats"
        }
        profile_reasons.append(
            f"Your learning style is identified as '{learning_style}', "
            f"meaning content emphasizes {style_emphasis.get(learning_style, 'varied formats')}."
        )

        profile_reasons.append(
            f"Your current level is '{current_level}', so content is "
            f"calibrated to match this difficulty."
        )

        engagement_action = {
            "high": "maintaining your momentum with challenging content",
            "medium": "keeping you engaged with a balanced approach",
            "low": "re-engaging you with simpler, encouraging content"
        }
        profile_reasons.append(
            f"Your engagement level is '{engagement_level}', so we focus on "
            f"{engagement_action.get(engagement_level, 'balanced engagement')}."
        )

        # Content adaptation strategies
        adaptations_made = {
            "difficulty_alignment": f"Content difficulty set to {current_level}",
            "style_optimization": f"Emphasized {learning_style} learning elements",
            "engagement_strategy": f"Applied {engagement_level}-engagement content patterns"
        }

        # Merge with any provided adaptations
        adaptations_made.update(content_adaptations)

        summary = (
            f"We selected the '{profile.cluster_name or current_level}' profile "
            f"because your learning patterns match this group. Content has been adapted by "
            f"adjusting difficulty to {current_level} level and emphasizing "
            f"{learning_style} learning approaches."
        )

        return {
            "method": "Content Adaptation Explanation",
            "learner_id": profile.learner_id,
            "profile_reasons": profile_reasons,
            "adaptations_made": adaptations_made,
            "summary": summary,
            "cluster_info": {
                "cluster_id": profile.cluster_id,
                "cluster_name": profile.cluster_name
            } if profile.cluster_id is not None else None
        }

    # =========================================================================
    # Legacy Support
    # =========================================================================

    async def get_full_explanation(
        self,
        profile: LearnerProfile,
        course_id: str,
        score: float
    ) -> Dict[str, Any]:
        """Legacy: Get comprehensive explanation with all methods."""
        course = self.graph.get_course(course_id)
        if not course:
            return {"error": f"Course not found: {course_id}"}

        shap_result = self._explain_with_shap(profile, course_id, score)
        reasoning = self._get_reasoning_chain(profile, course_id, score)

        return {
            "course_id": course_id,
            "course_title": course.title,
            "score": score,
            "shap_features": shap_result.get("features", []),
            "reasoning_steps": reasoning.get("steps", []),
        }

    def _explain_with_shap(
        self,
        profile: LearnerProfile,
        course_id: str,
        score: float
    ) -> Dict[str, Any]:
        """Generate SHAP-based feature importance for a course."""
        course = self.graph.get_course(course_id)
        if not course:
            return {"error": f"Course not found: {course_id}"}

        profile_dict = self._profile_to_dict(profile)
        course_dict = self._course_to_dict(course)

        try:
            importances = self.shap_explainer.explain(profile_dict, course_dict)
            return {
                "course_id": course_id,
                "method": "SHAP",
                "features": [
                    {
                        "feature": imp.feature_name,
                        "value": imp.value,
                        "importance": imp.importance,
                        "description": imp.description
                    }
                    for imp in importances
                ]
            }
        except Exception as e:
            return {"error": str(e)}

    def _get_reasoning_chain(
        self,
        profile: LearnerProfile,
        course_id: str,
        score: float
    ) -> Dict[str, Any]:
        """Get step-by-step reasoning chain."""
        course = self.graph.get_course(course_id)
        if not course:
            return {"error": f"Course not found: {course_id}"}

        profile_dict = self._profile_to_dict(profile)
        course_dict = self._course_to_dict(course)
        course_dict["title"] = course.title

        steps = build_reasoning_chain(profile_dict, course_dict, score)

        return {
            "course_id": course_id,
            "method": "Reasoning Chain",
            "steps": steps,
            "score": score
        }

    def _profile_to_dict(self, profile: LearnerProfile) -> Dict[str, Any]:
        """Convert profile to dictionary."""
        return {
            "current_level": profile.current_level.value if profile.current_level else "intermediate",
            "learning_style": profile.learning_style.value if profile.learning_style else "mixed",
            "engagement_score": profile.engagement_score,
            "completed_courses": profile.completed_courses,
            "completed_topics": self._get_topics(profile),
            "avg_quiz_score": self._get_avg_score(profile)
        }

    def _course_to_dict(self, course) -> Dict[str, Any]:
        """Convert course to dictionary."""
        return {
            "difficulty": course.difficulty,
            "topics": course.topics,
            "prerequisites": course.prerequisites
        }

    def _get_topics(self, profile: LearnerProfile) -> List[str]:
        """Get completed topics."""
        topics = []
        for cid in profile.completed_courses:
            c = self.graph.get_course(cid)
            if c:
                topics.extend(c.topics)
        return list(set(topics))

    def _get_avg_score(self, profile: LearnerProfile) -> float:
        """Get average quiz score."""
        if not profile.quiz_scores:
            return 50.0
        return sum(profile.quiz_scores.values()) / len(profile.quiz_scores)
