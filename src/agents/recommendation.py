import json
from typing import Any, Dict, List, Optional, Set
from dotenv import load_dotenv
from openai import OpenAI

from .base import BaseAgent, AgentType
from ..data.models import LearnerProfile
from ..data.course_graph import CourseGraph, CourseNode, load_course_graph
from ..recommendation.collaborative_filter import CollaborativeFilter, load_user_ratings

load_dotenv()


class RecommendationAgent(BaseAgent):
    """
    Hybrid Recommendation Agent using Collaborative Filtering + LLM.

    Stage 1 (CF): Generate candidate courses using matrix factorization
    - Uses user-course interaction data to learn latent factors
    - Predicts ratings for unseen courses based on similar users

    Stage 2 (LLM): Filter and rank candidates
    - Takes top N candidates from CF
    - Uses LLM to select final K recommendations based on:
      - Course content and descriptions
      - Learner profile (level, style, goals)
      - Semantic relevance
    """

    def __init__(
        self,
        course_graph: Optional[CourseGraph] = None,
        openai_client: Optional[OpenAI] = None,
        cf_n_factors: int = 10,
        cf_n_candidates: int = 20
    ):
        """
        Initialize the hybrid recommendation agent.

        Args:
            course_graph: Course graph with prerequisites
            openai_client: OpenAI client for LLM calls
            cf_n_factors: Number of latent factors for matrix factorization
            cf_n_candidates: Number of candidates to get from CF before LLM filtering
        """
        super().__init__(AgentType.RECOMMENDATION)
        self.graph = course_graph or load_course_graph()
        self.client = openai_client or OpenAI()
        self.cf_n_candidates = cf_n_candidates

        # Initialize collaborative filter
        self.cf = CollaborativeFilter(n_factors=cf_n_factors)

        # Train the CF model
        self._initialize_cf_model()

    def _initialize_cf_model(self) -> None:
        """Load ratings from user_ratings.json and train the CF model."""
        try:
            ratings = load_user_ratings()
            self.cf.fit(ratings)
            self.update_memory("cf_source", "user_ratings.json")
        except FileNotFoundError:
            self.update_memory("cf_source", "not_loaded")

    def _add_session_ratings(self, user_ratings: List[Dict]) -> None:
        """
        Add session-based user ratings and retrain the CF model.

        This allows incorporating the current user's ratings into the
        collaborative filtering model for personalized recommendations.

        Args:
            user_ratings: List of dicts with 'user_id', 'course_id', 'rating'
        """
        if not user_ratings:
            return

        try:
            existing_ratings = load_user_ratings()
        except FileNotFoundError:
            existing_ratings = []

        # Merge session ratings with existing ratings
        # Session ratings take precedence for the same user-course pair
        ratings_key = lambda r: (
            r.get('user_id') or r.get('student_id'),
            r.get('course_id') or r.get('course')
        )

        # Convert existing ratings to dict for easy lookup
        ratings_dict = {}
        for r in existing_ratings:
            key = ratings_key(r)
            ratings_dict[key] = r

        # Add/update with session ratings
        for r in user_ratings:
            key = (r.get('user_id'), r.get('course_id'))
            ratings_dict[key] = r

        # Convert back to list and retrain
        all_ratings = list(ratings_dict.values())
        self.cf.fit(all_ratings)
        self.update_memory("cf_source", "user_ratings.json+session")

    def get_capabilities(self) -> List[str]:
        return [
            "Hybrid course recommendations (CF + LLM)",
            "Collaborative filtering based on user behavior",
            "LLM-based content and profile matching",
            "CF score and profile match score per recommendation",
        ]

    async def process(self, input_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Process a recommendation request.

        Input:
        - "action": "recommend" (default)
        - "profile": Learner profile
        - "completed": List of completed course IDs
        - "num_recommendations": Number of final recommendations (K)
        - "user_ratings": Optional list of user ratings to include in CF

        Returns:
            List of recommendation dicts (course_id, cf_score, profile_match_score, etc.)
        """
        action = input_data.get("action", "recommend")

        if action == "recommend":
            # Add user ratings to CF model if provided
            user_ratings = input_data.get("user_ratings", [])
            if user_ratings:
                self._add_session_ratings(user_ratings)

            return await self.get_recommendations(
                profile=input_data["profile"],
                completed=set(input_data.get("completed", [])),
                num_recommendations=input_data.get("num_recommendations", 5)
            )
        else:
            return []

    async def get_recommendations(
        self,
        profile: LearnerProfile,
        completed: Optional[Set[str]] = None,
        num_recommendations: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Get personalized course recommendations using hybrid approach.

        Stage 1: Collaborative Filtering
        - Get top N candidate courses based on predicted ratings
        - Uses matrix factorization trained on user-course interactions

        Stage 2: LLM Filtering
        - Takes N candidates and course details
        - Selects final K courses based on content-profile match
        - Returns cf_score and profile_match_score per course

        Args:
            profile: Learner profile with level, style, completed courses
            completed: Set of completed course IDs
            num_recommendations: Final number of recommendations (K)

        Returns:
            List of recommendation dicts (course_id, cf_score, profile_match_score, etc.)
        """
        completed = completed or set()

        # Get candidate courses (not completed, prerequisites met)
        available_courses = self._get_available_courses(completed)

        if not available_courses:
            return []

        # Stage 1: Collaborative Filtering
        cf_candidates = self.cf.get_recommendations_for_user(
            user_id=profile.learner_id,
            completed_courses=completed,
            n_recommendations=self.cf_n_candidates,
            available_courses=set(available_courses.keys())
        )

        if not cf_candidates:
            # Fallback to all available courses if CF returns nothing
            cf_candidates = [
                (c_id, 3.0) for c_id in available_courses.keys()
            ][:self.cf_n_candidates]

        # Build candidate details for LLM
        candidates_for_llm = []
        for course_id, cf_score in cf_candidates:
            course = available_courses.get(course_id)
            if course:
                candidates_for_llm.append({
                    "course_id": course_id,
                    "title": course.title,
                    "difficulty": course.difficulty,
                    "topics": course.topics,
                    "cf_score": cf_score,
                    "duration_hours": course.duration_hours
                })

        # Stage 2: LLM Filtering and Ranking
        recommendations = await self._llm_filter_and_rank(
            profile=profile,
            candidates=candidates_for_llm,
            num_recommendations=num_recommendations
        )

        return recommendations

    def _get_available_courses(self, completed: Set[str]) -> Dict[str, CourseNode]:
        """
        Get courses available for recommendation.

        A course is available if:
        - Not already completed
        - All prerequisites are met (completed)
        """
        available = {}

        for course_id, course in self.graph.courses.items():
            if course_id in completed:
                continue

            # Check prerequisites
            prereqs = set(course.prerequisites)
            if prereqs.issubset(completed) or len(prereqs) == 0:
                available[course_id] = course

        return available

    async def _llm_filter_and_rank(
        self,
        profile: LearnerProfile,
        candidates: List[Dict],
        num_recommendations: int
    ) -> List[Dict[str, Any]]:
        """
        Use LLM to filter and rank the final K recommendations.

        The LLM considers:
        - Course content and topics
        - Learner's current level and learning style
        - Collaborative filtering scores as a signal
        - Semantic relevance to learner's background

        Args:
            profile: Learner profile
            candidates: List of candidate courses from CF
            num_recommendations: Number of final recommendations (K)

        Returns:
            List of recommendation dicts with cf_score and profile_match_score
        """
        # Prepare course list for LLM
        course_descriptions = []
        for i, c in enumerate(candidates, 1):
            course_descriptions.append(
                f"{i}. {c['title']} (ID: {c['course_id']})\n"
                f"   Difficulty: {c['difficulty']}\n"
                f"   Topics: {', '.join(c['topics'])}\n"
                f"   Duration: {c['duration_hours']}h\n"
                f"   CF Score: {c['cf_score']:.2f}/5.0"
            )

        courses_text = "\n".join(course_descriptions)

        # Build learner context
        completed_info = ""
        if profile.completed_courses:
            completed_info = f"Completed courses: {', '.join(profile.completed_courses)}\n"

        prompt = f"""You are an intelligent course recommendation system. Your task is to select the best {num_recommendations} courses from the candidates below for this specific learner.

## Learner Profile
- Current Level: {profile.current_level.value}
- Learning Style: {profile.learning_style.value if profile.learning_style else 'not specified'}
- Engagement Level: {profile.engagement_level.value if hasattr(profile, 'engagement_level') else 'medium'}
{completed_info}
## Candidate Courses (ranked by collaborative filtering)
{courses_text}

## Your Task
1. Analyze each candidate course's suitability for this learner
2. Consider the CF Score (higher = similar users liked this course) as one factor
3. Select exactly {num_recommendations} courses that best match:
   - The learner's current level (don't recommend too advanced courses to beginners)
   - Their learning style preferences
   - Logical progression from completed courses
   - Topic diversity to provide a well-rounded learning experience

## Output Format
Return a JSON array with exactly {num_recommendations} objects. Each object must have:
- "course_id": The exact course ID from the candidates
- "rank": Position from 1 to {num_recommendations}
- "profile_match_score": A number from 0.0 to 1.0 indicating how well this course fits the learner's profile (level, style, goals)

Return ONLY the JSON array, no additional text or markdown formatting."""

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert educational advisor. Return only valid JSON arrays."
                    },
                    {"role": "user", "content": prompt}
                ],
                max_tokens=800,
                temperature=0.3
            )

            response_text = response.choices[0].message.content.strip()

            # Handle markdown code blocks
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```")[0]
            elif "```" in response_text:
                response_text = response_text.split("```")[1].split("```")[0]

            llm_rankings = json.loads(response_text)

            # Build final recommendations
            recommendations = []
            candidates_by_id = {c['course_id']: c for c in candidates}

            for item in llm_rankings[:num_recommendations]:
                course_id = item.get("course_id", "")
                if course_id in candidates_by_id:
                    c = candidates_by_id[course_id]
                    recommendations.append({
                        "course_id": course_id,
                        "title": c['title'],
                        "difficulty": c['difficulty'],
                        "rank": item.get("rank", len(recommendations) + 1),
                        "cf_score": c['cf_score'],
                        "profile_match_score": item.get("profile_match_score"),
                        "topics": c['topics']
                    })

            # Fallback if LLM didn't return enough valid courses
            if len(recommendations) < num_recommendations:
                for c in candidates:
                    if c['course_id'] not in [r['course_id'] for r in recommendations]:
                        recommendations.append({
                            "course_id": c['course_id'],
                            "title": c['title'],
                            "difficulty": c['difficulty'],
                            "rank": len(recommendations) + 1,
                            "cf_score": c['cf_score'],
                            "profile_match_score": None,
                            "topics": c['topics']
                        })
                        if len(recommendations) >= num_recommendations:
                            break

            return recommendations

        except Exception:
            # Fallback: return top CF candidates without LLM ranking
            recommendations = []
            for i, c in enumerate(candidates[:num_recommendations]):
                recommendations.append({
                    "course_id": c['course_id'],
                    "title": c['title'],
                    "difficulty": c['difficulty'],
                    "rank": i + 1,
                    "cf_score": c['cf_score'],
                    "profile_match_score": None,
                    "topics": c['topics']
                })
            return recommendations
