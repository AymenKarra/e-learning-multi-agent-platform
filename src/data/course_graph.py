import json
from pathlib import Path
from typing import List, Dict, Optional, Set
from dataclasses import dataclass, field


@dataclass
class CourseNode:
    """Represents a course in the learning graph."""
    course_id: str
    title: str
    difficulty: str  # beginner, intermediate, advanced
    topics: List[str] = field(default_factory=list)
    prerequisites: List[str] = field(default_factory=list)  # course_ids
    duration_hours: float = 1.0


class CourseGraph:
    """
    Simple directed graph for courses and prerequisites.

    Nodes = Courses
    Edges = Prerequisites (A -> B means A is prerequisite for B)
    """

    def __init__(self):
        self.courses: Dict[str, CourseNode] = {}
        self.edges: Dict[str, List[str]] = {}  # course_id -> list of courses that depend on it

    def add_course(self, course: CourseNode) -> None:
        """Add a course to the graph."""
        self.courses[course.course_id] = course
        if course.course_id not in self.edges:
            self.edges[course.course_id] = []

        # Add edges for prerequisites
        for prereq in course.prerequisites:
            if prereq not in self.edges:
                self.edges[prereq] = []
            self.edges[prereq].append(course.course_id)

    def get_course(self, course_id: str) -> Optional[CourseNode]:
        """Get a course by ID."""
        return self.courses.get(course_id)

    def get_prerequisites(self, course_id: str) -> List[str]:
        """Get all prerequisites for a course."""
        course = self.courses.get(course_id)
        if course:
            return course.prerequisites
        return []

    def get_all_prerequisites(self, course_id: str) -> Set[str]:
        """Get all prerequisites recursively (transitive closure)."""
        all_prereqs = set()
        to_visit = list(self.get_prerequisites(course_id))

        while to_visit:
            prereq = to_visit.pop()
            if prereq not in all_prereqs and prereq in self.courses:
                all_prereqs.add(prereq)
                to_visit.extend(self.get_prerequisites(prereq))

        return all_prereqs

    def get_dependents(self, course_id: str) -> List[str]:
        """Get courses that depend on this course."""
        return self.edges.get(course_id, [])

    def get_courses_by_difficulty(self, difficulty: str) -> List[CourseNode]:
        """Get all courses of a specific difficulty."""
        return [c for c in self.courses.values() if c.difficulty == difficulty]

    def get_courses_by_topic(self, topic: str) -> List[CourseNode]:
        """Get all courses that cover a topic."""
        return [c for c in self.courses.values() if topic in c.topics]

    def topological_sort(self) -> List[str]:
        """
        Return courses in topological order (prerequisites first).
        """
        visited = set()
        result = []

        def dfs(course_id: str):
            if course_id in visited:
                return
            visited.add(course_id)

            # Visit prerequisites first
            for prereq in self.get_prerequisites(course_id):
                if prereq in self.courses:
                    dfs(prereq)

            result.append(course_id)

        for course_id in self.courses:
            dfs(course_id)

        return result

    def find_path_to_goal(
        self,
        goal_course_id: str,
        completed: Optional[Set[str]] = None
    ) -> List[str]:
        """
        Find the learning path to reach a goal course.

        Uses topological sort of the full graph, then keeps only the courses
        still needed (goal + its prerequisites minus completed), so the path
        is prerequisite-first and deterministic.

        Args:
            goal_course_id: The target course
            completed: Set of already completed course IDs

        Returns:
            Ordered list of courses to take (prerequisites first, then goal)
        """
        completed = completed or set()

        if goal_course_id not in self.courses:
            return []

        # All prerequisites of the goal (transitive)
        all_prereqs = self.get_all_prerequisites(goal_course_id)

        # Courses still to take: prerequisites not yet completed + goal if not completed
        needed = all_prereqs - completed
        if goal_course_id not in completed:
            needed.add(goal_course_id)

        # Topological order of entire graph (prerequisites before dependents)
        full_order = self.topological_sort()

        # Keep only needed courses, preserving topological order
        return [c for c in full_order if c in needed]


def load_course_graph(json_path: Optional[str] = None) -> CourseGraph:
    """
    Load course graph from JSON file.

    Args:
        json_path: Path to courses.json. If None, uses default location.

    Returns:
        CourseGraph populated from JSON
    """
    if json_path is None:
        # Default path relative to project root
        project_root = Path(__file__).parent.parent.parent
        json_path = project_root / "data" / "courses.json"
    else:
        json_path = Path(json_path)

    if not json_path.exists():
        raise FileNotFoundError(
            f"Courses file not found: {json_path}. "
            "Please ensure data/courses.json exists."
        )

    with open(json_path, 'r') as f:
        data = json.load(f)

    graph = CourseGraph()

    for course_data in data.get("courses", []):
        course = CourseNode(
            course_id=course_data["course_id"],
            title=course_data["title"],
            difficulty=course_data["difficulty"],
            topics=course_data.get("topics", []),
            prerequisites=course_data.get("prerequisites", []),
            duration_hours=course_data.get("duration_hours", 1.0)
        )
        graph.add_course(course)

    return graph
