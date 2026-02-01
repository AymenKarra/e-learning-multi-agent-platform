import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Set
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.metrics.pairwise import cosine_similarity


class CollaborativeFilter:
    """
    Matrix Factorization-based Collaborative Filtering.

    Uses SVD to decompose the user-course interaction matrix into
    latent factors, then predicts ratings for user-course pairs.
    """

    def __init__(self, n_factors: int = 10, min_rating: float = 1.0, max_rating: float = 5.0):
        """
        Initialize the collaborative filter.

        Args:
            n_factors: Number of latent factors for matrix factorization
            min_rating: Minimum rating value for clipping predictions
            max_rating: Maximum rating value for clipping predictions
        """
        self.n_factors = n_factors
        self.min_rating = min_rating
        self.max_rating = max_rating

        # Mappings
        self.user_to_idx: Dict[str, int] = {}
        self.idx_to_user: Dict[int, str] = {}
        self.course_to_idx: Dict[str, int] = {}
        self.idx_to_course: Dict[int, str] = {}

        # Matrices
        self.user_factors: Optional[np.ndarray] = None
        self.course_factors: Optional[np.ndarray] = None
        self.sigma: Optional[np.ndarray] = None
        self.predicted_ratings: Optional[np.ndarray] = None

        # Original data
        self.ratings_matrix: Optional[np.ndarray] = None
        self.mean_rating: float = 0.0

        # User similarity matrix
        self.user_similarity: Optional[np.ndarray] = None

    def fit(self, ratings: List[Dict]) -> None:
        """
        Fit the model on user-course rating data.

        Args:
            ratings: List of dicts with 'user_id'/'student_id', 'course_id'/'course', 'rating'
        """
        # Normalize field names
        normalized_ratings = []
        for r in ratings:
            user_id = r.get('user_id') or r.get('student_id')
            course_id = r.get('course_id') or r.get('course')
            rating = r.get('rating')
            if user_id and course_id and rating is not None:
                normalized_ratings.append({
                    'user_id': user_id,
                    'course_id': course_id,
                    'rating': float(rating)
                })

        # Build mappings
        users = sorted(set(r['user_id'] for r in normalized_ratings))
        courses = sorted(set(r['course_id'] for r in normalized_ratings))

        self.user_to_idx = {u: i for i, u in enumerate(users)}
        self.idx_to_user = {i: u for u, i in self.user_to_idx.items()}
        self.course_to_idx = {c: i for i, c in enumerate(courses)}
        self.idx_to_course = {i: c for c, i in self.course_to_idx.items()}

        n_users = len(users)
        n_courses = len(courses)

        # Build ratings matrix
        self.ratings_matrix = np.zeros((n_users, n_courses))
        for r in normalized_ratings:
            u_idx = self.user_to_idx[r['user_id']]
            c_idx = self.course_to_idx[r['course_id']]
            self.ratings_matrix[u_idx, c_idx] = r['rating']

        # Normalize by subtracting mean
        mask = self.ratings_matrix > 0
        self.mean_rating = self.ratings_matrix[mask].mean() if mask.any() else 0.0
        normalized = self.ratings_matrix.copy()
        normalized[mask] -= self.mean_rating

        # Apply SVD
        sparse_matrix = csr_matrix(normalized)
        k = min(self.n_factors, min(n_users, n_courses) - 1)

        if k > 0:
            U, sigma, Vt = svds(sparse_matrix.astype(float), k=k)

            self.user_factors = U
            self.sigma = sigma
            self.course_factors = Vt.T

            # Compute predicted ratings
            self.predicted_ratings = (
                self.mean_rating +
                np.dot(np.dot(U, np.diag(sigma)), Vt)
            )
            self.predicted_ratings = np.clip(
                self.predicted_ratings,
                self.min_rating,
                self.max_rating
            )

            # Compute user similarity based on latent factors
            user_features = np.dot(U, np.diag(sigma))
            self.user_similarity = cosine_similarity(user_features)
        else:
            self.predicted_ratings = self.ratings_matrix.copy()
            self.user_similarity = np.eye(n_users)

    def predict_rating(self, user_id: str, course_id: str) -> float:
        """Predict rating for a user-course pair."""
        if user_id not in self.user_to_idx or course_id not in self.course_to_idx:
            return self.mean_rating

        u_idx = self.user_to_idx[user_id]
        c_idx = self.course_to_idx[course_id]

        return float(self.predicted_ratings[u_idx, c_idx])

    def get_recommendations_for_user(
        self,
        user_id: str,
        completed_courses: Set[str],
        n_recommendations: int = 10,
        available_courses: Optional[Set[str]] = None
    ) -> List[Tuple[str, float]]:
        """
        Get course recommendations for a user based on predicted ratings.

        Args:
            user_id: User identifier
            completed_courses: Set of courses the user has completed
            n_recommendations: Number of recommendations to return
            available_courses: Set of courses to consider (if None, consider all)

        Returns:
            List of (course_id, predicted_rating) tuples, sorted by rating desc
        """
        if user_id not in self.user_to_idx:
            return self._recommend_for_new_user(
                completed_courses, n_recommendations, available_courses
            )

        u_idx = self.user_to_idx[user_id]
        predictions = []

        for c_id, c_idx in self.course_to_idx.items():
            if c_id in completed_courses:
                continue
            if available_courses is not None and c_id not in available_courses:
                continue

            pred_rating = float(self.predicted_ratings[u_idx, c_idx])
            predictions.append((c_id, pred_rating))

        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:n_recommendations]

    def _recommend_for_new_user(
        self,
        completed_courses: Set[str],
        n_recommendations: int,
        available_courses: Optional[Set[str]]
    ) -> List[Tuple[str, float]]:
        """
        Recommend courses for a new user based on their completed courses.

        Uses user-based collaborative filtering by finding similar users
        who have completed the same courses.
        """
        if not completed_courses or self.ratings_matrix is None:
            return self._get_popular_courses(
                completed_courses, n_recommendations, available_courses
            )

        # Find users with similar completion patterns
        n_users = len(self.user_to_idx)
        similarity_scores = np.zeros(n_users)

        for u_id, u_idx in self.user_to_idx.items():
            user_courses = set()
            for c_id, c_idx in self.course_to_idx.items():
                if self.ratings_matrix[u_idx, c_idx] > 0:
                    user_courses.add(c_id)

            # Jaccard similarity
            intersection = len(completed_courses & user_courses)
            union = len(completed_courses | user_courses)
            if union > 0:
                similarity_scores[u_idx] = intersection / union

        # Weighted average of predictions from similar users
        course_scores: Dict[str, float] = {}
        course_weights: Dict[str, float] = {}

        for u_idx, sim in enumerate(similarity_scores):
            if sim > 0:
                for c_id, c_idx in self.course_to_idx.items():
                    if c_id in completed_courses:
                        continue
                    if available_courses is not None and c_id not in available_courses:
                        continue

                    rating = self.predicted_ratings[u_idx, c_idx]
                    if c_id not in course_scores:
                        course_scores[c_id] = 0.0
                        course_weights[c_id] = 0.0

                    course_scores[c_id] += sim * rating
                    course_weights[c_id] += sim

        predictions = []
        for c_id, score in course_scores.items():
            weight = course_weights[c_id]
            if weight > 0:
                predictions.append((c_id, score / weight))

        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:n_recommendations]

    def _get_popular_courses(
        self,
        completed_courses: Set[str],
        n_recommendations: int,
        available_courses: Optional[Set[str]]
    ) -> List[Tuple[str, float]]:
        """Get most popular courses as fallback."""
        if self.ratings_matrix is None:
            return []

        course_popularity = []
        for c_id, c_idx in self.course_to_idx.items():
            if c_id in completed_courses:
                continue
            if available_courses is not None and c_id not in available_courses:
                continue

            ratings = self.ratings_matrix[:, c_idx]
            mask = ratings > 0
            if mask.any():
                avg_rating = ratings[mask].mean()
                n_ratings = mask.sum()
                score = avg_rating * (1 + np.log1p(n_ratings))
                course_popularity.append((c_id, score))

        course_popularity.sort(key=lambda x: x[1], reverse=True)
        return course_popularity[:n_recommendations]

    def find_similar_users(self, user_id: str, n_users: int = 5) -> List[Tuple[str, float]]:
        """Find users most similar to the given user."""
        if user_id not in self.user_to_idx or self.user_similarity is None:
            return []

        u_idx = self.user_to_idx[user_id]
        similarities = self.user_similarity[u_idx]
        similar_indices = np.argsort(similarities)[::-1][1:n_users+1]

        return [
            (self.idx_to_user[idx], float(similarities[idx]))
            for idx in similar_indices
        ]

    def get_known_courses(self) -> Set[str]:
        """Get set of all courses the model knows about."""
        return set(self.course_to_idx.keys())


def load_user_ratings(json_path: Optional[str] = None) -> List[Dict]:
    """
    Load user-course ratings from JSON file.

    Args:
        json_path: Path to user_ratings.json. If None, uses default location.

    Returns:
        List of rating records with 'student_id', 'course', 'rating'
    """
    if json_path is None:
        project_root = Path(__file__).parent.parent.parent
        json_path = project_root / "data" / "user_ratings.json"
    else:
        json_path = Path(json_path)

    if not json_path.exists():
        raise FileNotFoundError(f"Ratings file not found: {json_path}")

    with open(json_path, 'r') as f:
        data = json.load(f)

    return data.get('ratings', [])
