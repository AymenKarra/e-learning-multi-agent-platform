from typing import Any, Dict, List, Optional, Set
from dotenv import load_dotenv

from .base import BaseAgent, AgentType
from ..data.models import LearnerProfile
from ..data.course_graph import CourseGraph, load_course_graph

load_dotenv()


class PathPlanningAgent(BaseAgent):
    """
    Agent that plans personalized learning paths.

    Uses graph traversal to find optimal paths while
    respecting prerequisites and adapting to learner level.
    """

    def __init__(self, course_graph: Optional[CourseGraph] = None):
        super().__init__(AgentType.PATH_PLANNING)
        self.graph = course_graph or load_course_graph()

    def get_capabilities(self) -> List[str]:
        return [
            "Plan learning paths to goals",
            "Find prerequisites for courses",
            "Adapt paths to learner level",
            "Estimate learning time",
        ]

    async def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process a path planning request.

        Input can contain:
        - "action": "plan" (default)
        - "goal": Target course or topic
        - "profile": Learner profile
        - "completed": List of completed course IDs
        """
        action = input_data.get("action", "plan")

        if action == "plan":
            return await self.plan_path(
                goal=input_data["goal"],
                profile=input_data.get("profile"),
                completed=set(input_data.get("completed", []))
            )
        else:
            return {"error": f"Unknown action: {action}"}

    async def plan_path(
        self,
        goal: str,
        profile: Optional[LearnerProfile] = None,
        completed: Optional[Set[str]] = None
    ) -> Dict[str, Any]:
        """
        Plan a learning path to reach a goal.

        Args:
            goal: Target course ID or topic
            profile: Learner profile for personalization
            completed: Already completed courses

        Returns:
            Learning path with courses (goal, path, total_courses, total_hours).
        """
        completed = completed or set()

        # Check if goal is a course ID
        goal_course = self.graph.get_course(goal)

        if not goal_course:
            # Goal might be a topic - find relevant courses
            topic_courses = self.graph.get_courses_by_topic(goal)
            if topic_courses:
                # Pick the most advanced one as the goal
                goal_course = max(
                    topic_courses,
                    key=lambda c: {"beginner": 0, "intermediate": 1, "advanced": 2}.get(c.difficulty, 0)
                )
            else:
                return {"error": f"No courses found for goal: {goal}"}

        # Find path to goal
        path_ids = self.graph.find_path_to_goal(goal_course.course_id, completed)

        # Get course details
        path_courses = []
        total_hours = 0

        for course_id in path_ids:
            course = self.graph.get_course(course_id)
            if course:
                path_courses.append({
                    "course_id": course.course_id,
                    "title": course.title,
                    "difficulty": course.difficulty,
                    "duration_hours": course.duration_hours,
                    "topics": course.topics
                })
                total_hours += course.duration_hours

        return {
            "goal": goal_course.course_id,
            "goal_title": goal_course.title,
            "path": path_courses,
            "total_courses": len(path_courses),
            "total_hours": total_hours,
        }

