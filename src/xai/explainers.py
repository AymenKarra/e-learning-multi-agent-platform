from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from dataclasses import dataclass

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

# Features used for profiling/clustering
PROFILE_FEATURES = [
    "average_clicks",
    "avg_score",
    "num_assessments",
    "studied_credits",
    "num_of_prev_attempts"
]


@dataclass
class FeatureImportance:
    """Represents importance of a feature in a decision."""
    feature_name: str
    value: Any
    importance: float
    description: str


@dataclass
class Counterfactual:
    """Represents a counterfactual explanation."""
    original_outcome: str
    changed_features: Dict[str, Tuple[Any, Any]]
    new_outcome: str
    explanation: str


class SHAPExplainer:
    """
    SHAP-based explainer for recommendation scores.
    Uses a simple prediction function and KernelExplainer.
    """

    FEATURE_NAMES = [
        "level_match",
        "engagement",
        "topic_overlap",
        "prereq_completion"
    ]

    def __init__(self):
        self.explainer = None

    def _encode_features(
        self,
        profile: Dict[str, Any],
        course: Dict[str, Any]
    ) -> np.ndarray:
        """Encode profile and course into feature vector."""
        level_map = {"beginner": 0, "intermediate": 1, "advanced": 2}

        learner_level = level_map.get(profile.get("current_level", "intermediate"), 1)
        course_level = level_map.get(course.get("difficulty", "intermediate"), 1)
        level_match = 1.0 - abs(learner_level - course_level) / 2.0

        engagement = profile.get("engagement_score", 0.5)

        completed_topics = set(profile.get("completed_topics", []))
        course_topics = set(course.get("topics", []))
        topic_overlap = len(completed_topics & course_topics) / max(len(course_topics), 1)

        completed = set(profile.get("completed_courses", []))
        prereqs = set(course.get("prerequisites", []))
        prereq_completion = 1.0 if not prereqs else len(completed & prereqs) / len(prereqs)

        return np.array([[level_match, engagement, topic_overlap, prereq_completion]])

    def _predict(self, X: np.ndarray) -> np.ndarray:
        """Simple scoring function for SHAP to explain."""
        scores = []
        for row in X:
            score = 0.35 * row[0] + 0.25 * row[1] + 0.20 * row[2] + 0.20 * row[3]
            scores.append(score)
        return np.array(scores)

    def explain(
        self,
        profile: Dict[str, Any],
        course: Dict[str, Any]
    ) -> List[FeatureImportance]:
        """
        Generate SHAP feature importance for a recommendation.
        """
        features = self._encode_features(profile, course)

        if not SHAP_AVAILABLE:
            raise RuntimeError(
                "SHAP is required for feature importance. Install with: pip install shap"
            )

        # Create background data for SHAP
        background = np.array([
            [0.5, 0.5, 0.5, 0.5],
            [1.0, 0.8, 0.3, 1.0],
            [0.3, 0.3, 0.7, 0.5],
        ])

        explainer = shap.KernelExplainer(self._predict, background)
        shap_values = explainer.shap_values(features, nsamples=50)

        if isinstance(shap_values, list):
            shap_values = shap_values[0]
        shap_values = shap_values.flatten()

        descriptions = self._get_descriptions(profile, course)
        importances = []

        for i, (name, shap_val) in enumerate(zip(self.FEATURE_NAMES, shap_values)):
            importances.append(FeatureImportance(
                feature_name=name,
                value=round(features[0][i], 2),
                importance=round(float(shap_val), 3),
                description=descriptions[name]
            ))

        importances.sort(key=lambda x: abs(x.importance), reverse=True)
        return importances

    def _get_descriptions(self, profile: Dict, course: Dict) -> Dict[str, str]:
        """Get human-readable descriptions."""
        level = profile.get("current_level", "intermediate")
        return {
            "level_match": f"Match between your {level} level and course difficulty",
            "engagement": f"Your engagement score ({profile.get('engagement_score', 0.5):.0%})",
            "topic_overlap": "Topics you've already studied",
            "prereq_completion": "Prerequisite courses completed"
        }


class ProfileSHAPExplainer:
    """
    SHAP-based explainer for learner cluster assignment.
    Explains why a learner was assigned to a specific cluster
    using the 5 clustering features.
    """

    def __init__(self, kmeans_model=None, scaler=None):
        """
        Initialize with KMeans model and scaler.

        Args:
            kmeans_model: Trained KMeans model (from data/kmeans_model.pkl)
            scaler: Fitted StandardScaler (from data/feature_scaler.pkl)
        """
        self.kmeans = kmeans_model
        self.scaler = scaler

    def _encode_features(self, student_data: Dict[str, Any]) -> np.ndarray:
        """Extract feature vector from StudentData dict."""
        features = np.array([
            student_data.get("average_clicks", 0),
            student_data.get("avg_score", 0),
            student_data.get("num_assessments", 0),
            student_data.get("studied_credits", 0),
            student_data.get("num_of_prev_attempts", 0)
        ]).reshape(1, -1)
        return features

    def _predict_cluster_score(self, X: np.ndarray) -> np.ndarray:
        """
        Predict cluster assignment score (wrapper for SHAP).
        Returns negative distance to assigned cluster centroid.
        """
        if self.kmeans is None or self.scaler is None:
            raise RuntimeError("KMeans model and scaler required")
        X_scaled = self.scaler.transform(X)
        # Return negative min distance (higher = more likely assigned)
        distances = self.kmeans.transform(X_scaled)
        return -distances.min(axis=1)

    def explain(
        self,
        student_data: Dict[str, Any],
        cluster_id: int,
        cluster_name: str
    ) -> List[FeatureImportance]:
        """
        Generate SHAP feature importance for cluster assignment.

        Args:
            student_data: Dict with clustering features
            cluster_id: Assigned cluster ID
            cluster_name: Name of assigned cluster

        Returns:
            List of FeatureImportance objects sorted by importance
        """
        if not SHAP_AVAILABLE:
            raise RuntimeError("SHAP is required. Install with: pip install shap")

        features = self._encode_features(student_data)

        # Background data for SHAP (typical learner values across different profiles)
        background = np.array([
            [20, 70, 5, 120, 0],   # Typical engaged learner
            [5, 40, 2, 60, 1],     # Struggling learner
            [50, 85, 10, 180, 0],  # High achiever
            [10, 60, 4, 120, 2],   # Re-attempting learner
        ])

        explainer = shap.KernelExplainer(self._predict_cluster_score, background)
        shap_values = explainer.shap_values(features, nsamples=100)

        if isinstance(shap_values, list):
            shap_values = shap_values[0]
        shap_values = shap_values.flatten()

        descriptions = self._get_descriptions(student_data, cluster_name)
        importances = []

        for i, (name, shap_val) in enumerate(zip(PROFILE_FEATURES, shap_values)):
            importances.append(FeatureImportance(
                feature_name=name,
                value=features[0][i],
                importance=round(float(shap_val), 3),
                description=descriptions[name]
            ))

        importances.sort(key=lambda x: abs(x.importance), reverse=True)
        return importances

    def _get_descriptions(self, student_data: Dict, cluster_name: str) -> Dict[str, str]:
        """Generate human-readable descriptions for features."""
        return {
            "average_clicks": f"VLE activity: {student_data.get('average_clicks', 0):.1f} avg clicks",
            "avg_score": f"Assessment performance: {student_data.get('avg_score', 0):.1f}% average",
            "num_assessments": f"Completed {student_data.get('num_assessments', 0)} assessments",
            "studied_credits": f"Studying {student_data.get('studied_credits', 0)} credits",
            "num_of_prev_attempts": f"{student_data.get('num_of_prev_attempts', 0)} previous attempt(s)"
        }


def generate_counterfactual(
    profile: Dict[str, Any],
    current_course: str,
    alternative_course: str,
    course_features: Dict[str, Any]
) -> Counterfactual:
    """
    Generate counterfactual explanation.
    Shows what changes would lead to a different recommendation.

    Example: "If your score increased by 10%, I would recommend X"
    """
    changes = {}

    # Check level gap
    level_map = {"beginner": 0, "intermediate": 1, "advanced": 2}
    reverse_map = {0: "beginner", 1: "intermediate", 2: "advanced"}

    learner_level = level_map.get(profile.get("current_level", "intermediate"), 1)
    course_level = level_map.get(course_features.get("difficulty", "intermediate"), 1)

    if course_level > learner_level:
        changes["current_level"] = (
            reverse_map[learner_level],
            reverse_map[course_level]
        )

    # Check engagement
    engagement = profile.get("engagement_score", 0.5)
    if engagement < 0.7:
        changes["engagement_score"] = (f"{engagement:.0%}", "70%+")

    # Check quiz scores
    avg_score = profile.get("avg_quiz_score", 50)
    if avg_score < 70:
        changes["avg_quiz_score"] = (f"{avg_score:.0f}%", "70%+")

    # Build explanation
    if changes:
        change_list = [f"{k}: {old} → {new}" for k, (old, new) in changes.items()]
        explanation = f"If you had {', '.join(change_list)}, then '{alternative_course}' would be recommended."
    else:
        explanation = f"'{current_course}' is already optimal for your profile."

    return Counterfactual(
        original_outcome=current_course,
        changed_features=changes,
        new_outcome=alternative_course,
        explanation=explanation
    )


def build_reasoning_chain(
    profile: Dict[str, Any],
    course: Dict[str, Any],
    score: float
) -> List[str]:
    """
    Build step-by-step reasoning chain for a recommendation.
    Provides transparency into the decision process.
    """
    level = profile.get("current_level", "intermediate")
    course_level = course.get("difficulty", "intermediate")
    engagement = profile.get("engagement_score", 0.5)

    steps = [
        f"1. PROFILE: You are at {level} level with {engagement:.0%} engagement.",
        f"2. COURSE: '{course.get('title', 'Course')}' is {course_level} difficulty.",
    ]

    # Prerequisite check
    prereqs = course.get("prerequisites", [])
    completed = profile.get("completed_courses", [])
    if prereqs:
        met = sum(1 for p in prereqs if p in completed)
        steps.append(f"3. PREREQUISITES: {met}/{len(prereqs)} completed.")
    else:
        steps.append("3. PREREQUISITES: None required.")

    # Difficulty assessment
    level_map = {"beginner": 0, "intermediate": 1, "advanced": 2}
    diff = level_map.get(course_level, 1) - level_map.get(level, 1)
    if diff == 0:
        steps.append("4. DIFFICULTY: Perfect match for your level.")
    elif diff == 1:
        steps.append("4. DIFFICULTY: Slightly challenging (good for growth).")
    elif diff == -1:
        steps.append("4. DIFFICULTY: Reinforces your foundations.")
    else:
        steps.append("4. DIFFICULTY: Significant gap - may be too hard/easy.")

    # Final decision
    if score >= 0.7:
        decision = "HIGHLY RECOMMENDED"
    elif score >= 0.5:
        decision = "RECOMMENDED"
    else:
        decision = "CONSIDER ALTERNATIVES"

    steps.append(f"5. DECISION: {decision} (score: {score:.2f})")

    return steps


def build_path_reasoning(
    learning_path: List[Dict[str, Any]],
    completed_courses: List[str],
    prerequisite_graph: Optional[Dict[str, List[str]]] = None
) -> List[str]:
    """
    Build step-by-step reasoning for a learning path.
    Explains the prerequisite-based logic for the course sequence.

    Args:
        learning_path: Ordered list of courses [{course_id, title, prerequisites, ...}]
        completed_courses: List of already completed course IDs
        prerequisite_graph: Optional dict mapping course_id -> list of prerequisite course_ids

    Returns:
        List of reasoning steps explaining the path
    """
    steps = []
    completed_set = set(completed_courses)
    prerequisite_graph = prerequisite_graph or {}

    # Step 1: Show completed courses
    if completed_courses:
        course_list = ', '.join(completed_courses[:3])
        suffix = '...' if len(completed_courses) > 3 else ''
        steps.append(
            f"1. COMPLETED: You have already completed {len(completed_courses)} course(s): "
            f"{course_list}{suffix}."
        )
    else:
        steps.append("1. COMPLETED: You are starting fresh with no completed courses.")

    # Step 2: Analyze path structure
    steps.append(f"2. PATH LENGTH: The learning path contains {len(learning_path)} course(s).")

    # Steps 3+: Explain each course in sequence
    for i, course in enumerate(learning_path):
        course_id = course.get("course_id", "")
        title = course.get("title", course_id)
        prereqs = course.get("prerequisites", prerequisite_graph.get(course_id, []))

        if not prereqs:
            reason = f"{i+3}. {title}: No prerequisites required - can start immediately."
        else:
            met_prereqs = [p for p in prereqs if p in completed_set]
            unmet_prereqs = [p for p in prereqs if p not in completed_set]

            # Check if previous courses in path satisfy unmet prereqs
            previous_in_path = [c.get("course_id", "") for c in learning_path[:i]]
            satisfied_by_path = [p for p in unmet_prereqs if p in previous_in_path]

            if not unmet_prereqs:
                reason = f"{i+3}. {title}: Prerequisites ({', '.join(prereqs)}) already completed."
            elif satisfied_by_path:
                reason = (
                    f"{i+3}. {title}: Requires {', '.join(prereqs)}. "
                    f"Earlier courses in this path ({', '.join(satisfied_by_path)}) will prepare you."
                )
            else:
                reason = (
                    f"{i+3}. {title}: Requires {', '.join(prereqs)}. "
                    f"{len(met_prereqs)} completed, {len(unmet_prereqs)} still needed."
                )

        steps.append(reason)
        completed_set.add(course_id)  # Track as completed for next iteration

    # Final step: Summary
    if learning_path:
        final_course = learning_path[-1]
        steps.append(
            f"{len(learning_path)+3}. OUTCOME: After completing this path, you will have mastered "
            f"'{final_course.get('title', 'the goal course')}'."
        )

    return steps


# Backward compatibility
def compute_feature_importance(
    profile_features: Dict[str, Any],
    recommendation_score: float,
    course_features: Dict[str, Any]
) -> List[FeatureImportance]:
    """Compute feature importance using SHAP."""
    explainer = SHAPExplainer()
    return explainer.explain(profile_features, course_features)
