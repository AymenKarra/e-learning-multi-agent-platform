import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


# Default paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
DEFAULT_CLUSTERS_PATH = PROJECT_ROOT / "data" / "profile_clusters.json"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "data" / "kmeans_model.pkl"
DEFAULT_SCALER_PATH = PROJECT_ROOT / "data" / "feature_scaler.pkl"


@dataclass
class ClusterProfile:
    """Represents a learner cluster profile."""
    cluster_id: int
    name: str
    level: str  # beginner, intermediate, advanced
    learning_style: str  # visual, auditory, reading_writing, kinesthetic, mixed
    engagement_level: str  # low, medium, high
    typical_score_range: str
    description: str
    # Cluster statistics
    size: int = 0
    avg_clicks: float = 0.0
    avg_score: float = 0.0


# Features used for clustering
CLUSTER_FEATURES = [
    "average_clicks",
    "avg_score",
    "num_assessments",
    "studied_credits",
    "num_of_prev_attempts"
]


def extract_features(students_df: pd.DataFrame) -> np.ndarray:
    """
    Extract features from student data for clustering.

    Args:
        students_df: DataFrame with student data

    Returns:
        Feature matrix as numpy array
    """
    features = []
    for col in CLUSTER_FEATURES:
        if col in students_df.columns:
            features.append(students_df[col].fillna(0).values)
        else:
            features.append(np.zeros(len(students_df)))

    return np.column_stack(features)


def run_clustering(
    features: np.ndarray,
    n_clusters: int = 6,
    random_state: int = 42
) -> tuple[KMeans, StandardScaler, np.ndarray]:
    """
    Run KMeans clustering on features.

    Args:
        features: Feature matrix
        n_clusters: Number of clusters
        random_state: Random seed for reproducibility

    Returns:
        Tuple of (KMeans model, Scaler, cluster labels)
    """
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = kmeans.fit_predict(features_scaled)

    return kmeans, scaler, labels


def get_cluster_samples(
    students_df: pd.DataFrame,
    labels: np.ndarray,
    n_samples: int = 5
) -> Dict[int, List[Dict]]:
    """
    Get sample students from each cluster for LLM analysis.

    Args:
        students_df: DataFrame with student data
        labels: Cluster assignments
        n_samples: Number of samples per cluster

    Returns:
        Dict mapping cluster_id to list of sample student data
    """
    samples = {}
    students_df = students_df.copy()
    students_df['cluster'] = labels

    for cluster_id in range(max(labels) + 1):
        cluster_data = students_df[students_df['cluster'] == cluster_id]
        sample_df = cluster_data.sample(min(n_samples, len(cluster_data)), random_state=42)

        samples[cluster_id] = []
        for _, row in sample_df.iterrows():
            samples[cluster_id].append({
                "average_clicks": row.get("average_clicks", 0),
                "avg_score": row.get("avg_score", 0),
                "num_assessments": row.get("num_assessments", 0),
                "studied_credits": row.get("studied_credits", 0),
                "num_of_prev_attempts": row.get("num_of_prev_attempts", 0),
                "final_result": row.get("final_result", "Unknown")
            })

    return samples


def get_cluster_stats(
    students_df: pd.DataFrame,
    labels: np.ndarray
) -> Dict[int, Dict[str, float]]:
    """
    Calculate statistics for each cluster.

    Args:
        students_df: DataFrame with student data
        labels: Cluster assignments

    Returns:
        Dict mapping cluster_id to statistics
    """
    stats = {}
    students_df = students_df.copy()
    students_df['cluster'] = labels

    for cluster_id in range(max(labels) + 1):
        cluster_data = students_df[students_df['cluster'] == cluster_id]
        stats[cluster_id] = {
            "size": len(cluster_data),
            "avg_clicks": cluster_data.get("average_clicks", pd.Series([0])).mean(),
            "avg_score": cluster_data.get("avg_score", pd.Series([0])).mean(),
            "avg_assessments": cluster_data.get("num_assessments", pd.Series([0])).mean(),
            "min_score": cluster_data.get("avg_score", pd.Series([0])).min(),
            "max_score": cluster_data.get("avg_score", pd.Series([0])).max()
        }

    return stats


def name_clusters_with_llm(
    samples: Dict[int, List[Dict]],
    stats: Dict[int, Dict[str, float]],
    openai_client: Optional[OpenAI] = None
) -> List[ClusterProfile]:
    """
    Use LLM to name and characterize each cluster.

    Args:
        samples: Sample students per cluster
        stats: Statistics per cluster
        openai_client: OpenAI client

    Returns:
        List of ClusterProfile objects
    """
    client = openai_client or OpenAI()

    # Build one prompt with all cluster data
    cluster_blocks = []
    for cluster_id in sorted(samples.keys()):
        cluster_samples = samples[cluster_id]
        cluster_stats = stats.get(cluster_id, {})

        samples_text = "\n".join([
            f"  - Clicks: {s['average_clicks']}, Score: {s['avg_score']:.1f}%, "
            f"Assessments: {s['num_assessments']}, Result: {s['final_result']}"
            for s in cluster_samples
        ])

        block = f"""
--- Cluster {cluster_id} ---
Statistics: Size={cluster_stats.get('size', 0)} students, Avg clicks={cluster_stats.get('avg_clicks', 0):.0f}, Avg score={cluster_stats.get('avg_score', 0):.1f}%, Score range={cluster_stats.get('min_score', 0):.0f}%-{cluster_stats.get('max_score', 100):.0f}%
Sample students:
{samples_text}
"""
        cluster_blocks.append(block.strip())

    prompt = f"""Analyze these learner clusters and assign characteristics to each.

{chr(10).join(cluster_blocks)}

For EACH cluster (0 through {max(samples.keys())}), assign:
1. name: A descriptive name (e.g., "Engaged High Achievers", "Struggling Beginners")
2. level: ONE of ["beginner", "intermediate", "advanced"]
3. learning_style: ONE of ["visual", "auditory", "reading_writing", "kinesthetic", "mixed"]
4. engagement_level: ONE of ["low", "medium", "high"]
5. typical_score_range: e.g. "70-90%" based on the data
6. description: A 1-2 sentence description of this learner type

Return ONLY a valid JSON array with one object per cluster in order (index 0 = cluster 0, index 1 = cluster 1, etc.).
Each object must have exactly: "name", "level", "learning_style", "engagement_level", "typical_score_range", "description".

Example format:
[{{"name": "...", "level": "...", "learning_style": "...", "engagement_level": "...", "typical_score_range": "...", "description": "..."}}, ...]"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are an educational data analyst. Analyze learner clusters and classify each. Return only a valid JSON array, no other text."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=1500,
            temperature=0.5
        )

        response_text = response.choices[0].message.content.strip()
        if "```json" in response_text:
            response_text = response_text.split("```json")[1].split("```")[0]
        elif "```" in response_text:
            response_text = response_text.split("```")[1].split("```")[0]

        data_list = json.loads(response_text)
        if not isinstance(data_list, list):
            data_list = [data_list]

        profiles = []
        for idx, cluster_id in enumerate(sorted(samples.keys())):
            cluster_stats = stats.get(cluster_id, {})
            data = data_list[idx] if idx < len(data_list) else {}

            profile = ClusterProfile(
                cluster_id=cluster_id,
                name=data.get("name", f"Cluster {cluster_id}"),
                level=data.get("level", "intermediate"),
                learning_style=data.get("learning_style", "mixed"),
                engagement_level=data.get("engagement_level", "medium"),
                typical_score_range=data.get("typical_score_range", "50-70%"),
                description=data.get("description", ""),
                size=cluster_stats.get("size", 0),
                avg_clicks=cluster_stats.get("avg_clicks", 0),
                avg_score=cluster_stats.get("avg_score", 0)
            )
            profiles.append(profile)

        return profiles

    except Exception:
        # Fallback to heuristic naming for all clusters
        return [
            _heuristic_cluster_profile(cid, stats.get(cid, {}))
            for cid in sorted(samples.keys())
        ]


def _heuristic_cluster_profile(
    cluster_id: int,
    stats: Dict[str, float]
) -> ClusterProfile:
    """Create a cluster profile using heuristics when LLM fails."""
    avg_score = stats.get("avg_score", 50)
    avg_clicks = stats.get("avg_clicks", 500)

    # Determine level
    if avg_score >= 70:
        level = "advanced"
    elif avg_score >= 50:
        level = "intermediate"
    else:
        level = "beginner"

    # Determine engagement
    if avg_clicks >= 1000:
        engagement = "high"
    elif avg_clicks >= 300:
        engagement = "medium"
    else:
        engagement = "low"

    # Determine learning style (heuristic)
    if avg_clicks > 1000 and avg_score > 60:
        learning_style = "reading_writing"
    elif avg_clicks > 500:
        learning_style = "visual"
    else:
        learning_style = "mixed"

    return ClusterProfile(
        cluster_id=cluster_id,
        name=f"{level.capitalize()} {engagement.capitalize()} Learners",
        level=level,
        learning_style=learning_style,
        engagement_level=engagement,
        typical_score_range=f"{max(0, avg_score-15):.0f}-{min(100, avg_score+15):.0f}%",
        description=f"Learners with {engagement} engagement and {level} performance.",
        size=stats.get("size", 0),
        avg_clicks=avg_clicks,
        avg_score=avg_score
    )


def save_clusters(
    profiles: List[ClusterProfile],
    kmeans: KMeans,
    scaler: StandardScaler,
    clusters_path: Optional[Path] = None,
    model_path: Optional[Path] = None,
    scaler_path: Optional[Path] = None
) -> None:
    """
    Save cluster profiles and model to disk.

    Args:
        profiles: List of ClusterProfile objects
        kmeans: Trained KMeans model
        scaler: Fitted StandardScaler
        clusters_path: Path for JSON output
        model_path: Path for KMeans model pickle
        scaler_path: Path for scaler pickle
    """
    clusters_path = clusters_path or DEFAULT_CLUSTERS_PATH
    model_path = model_path or DEFAULT_MODEL_PATH
    scaler_path = scaler_path or DEFAULT_SCALER_PATH

    # Save cluster profiles as JSON
    data = {
        "clusters": [asdict(p) for p in profiles],
        "cluster_model_path": str(model_path),
        "feature_scaler_path": str(scaler_path),
        "features_used": CLUSTER_FEATURES,
        "created_at": datetime.now().isoformat()
    }

    with open(clusters_path, 'w') as f:
        json.dump(data, f, indent=2)

    # Save KMeans model
    with open(model_path, 'wb') as f:
        pickle.dump(kmeans, f)

    # Save scaler
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)


def load_clusters(
    clusters_path: Optional[Path] = None
) -> tuple[List[ClusterProfile], Optional[KMeans], Optional[StandardScaler]]:
    """
    Load cluster profiles and model from disk.

    Args:
        clusters_path: Path to clusters JSON

    Returns:
        Tuple of (profiles, kmeans model, scaler)
    """
    clusters_path = clusters_path or DEFAULT_CLUSTERS_PATH

    if not clusters_path.exists():
        raise FileNotFoundError(
            f"Clusters file not found: {clusters_path}. "
            "Run setup_clusters.py first to generate clusters."
        )

    with open(clusters_path, 'r') as f:
        data = json.load(f)

    profiles = [
        ClusterProfile(**cluster_data)
        for cluster_data in data.get("clusters", [])
    ]

    # Load model and scaler if available
    kmeans = None
    scaler = None

    model_path = Path(data.get("cluster_model_path", DEFAULT_MODEL_PATH))
    scaler_path = Path(data.get("feature_scaler_path", DEFAULT_SCALER_PATH))

    if model_path.exists():
        with open(model_path, 'rb') as f:
            kmeans = pickle.load(f)

    if scaler_path.exists():
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)

    return profiles, kmeans, scaler


def assign_cluster(
    learner_features: Dict[str, float],
    kmeans: KMeans,
    scaler: StandardScaler
) -> int:
    """
    Assign a learner to a cluster based on their features.

    Args:
        learner_features: Dict with feature values
        kmeans: Trained KMeans model
        scaler: Fitted StandardScaler

    Returns:
        Cluster ID
    """
    # Build feature vector in correct order
    features = np.array([
        learner_features.get(f, 0) for f in CLUSTER_FEATURES
    ]).reshape(1, -1)

    # Scale and predict
    features_scaled = scaler.transform(features)
    cluster_id = kmeans.predict(features_scaled)[0]

    return int(cluster_id)


def get_cluster_profile(
    cluster_id: int,
    profiles: List[ClusterProfile]
) -> Optional[ClusterProfile]:
    """
    Get cluster profile by ID.

    Args:
        cluster_id: Cluster ID
        profiles: List of ClusterProfile objects

    Returns:
        ClusterProfile or None if not found
    """
    for profile in profiles:
        if profile.cluster_id == cluster_id:
            return profile
    return None
