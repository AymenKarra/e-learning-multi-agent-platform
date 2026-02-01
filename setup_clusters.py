#!/usr/bin/env python3

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.data.loaders.oulad_loader import download_oulad, load_oulad_tables, get_student_data
from src.data.cluster_profiles import (
    extract_features,
    run_clustering,
    get_cluster_samples,
    get_cluster_stats,
    name_clusters_with_llm,
    save_clusters,
    DEFAULT_CLUSTERS_PATH
)


def main():
    """Main function to set up learner clusters."""
    print("=" * 60)
    print("E-Learning Cluster Setup")
    print("=" * 60)

    # Check if clusters already exist
    if DEFAULT_CLUSTERS_PATH.exists():
        response = input(
            f"\nClusters file already exists at {DEFAULT_CLUSTERS_PATH}.\n"
            "Do you want to regenerate? (y/N): "
        )
        if response.lower() != 'y':
            print("Aborted. Using existing clusters.")
            return

    # Step 1: Download OULAD dataset
    print("\n[1/5] Downloading OULAD dataset...")
    try:
        data_dir = download_oulad()
        print(f"Dataset ready at: {data_dir}")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        print("\nTrying to use existing data...")
        data_dir = "./data/raw/oulad"

    # Step 2: Load and prepare student data
    print("\n[2/5] Loading student data...")
    tables = load_oulad_tables(data_dir)
    students_df = get_student_data(tables)
    print(f"Loaded {len(students_df)} student records")

    # Step 3: Extract features and cluster
    print("\n[3/5] Extracting features and clustering...")
    features = extract_features(students_df)
    print(f"Feature matrix shape: {features.shape}")

    kmeans, scaler, labels = run_clustering(features, n_clusters=6)
    print(f"Created {len(set(labels))} clusters")

    # Show cluster distribution
    unique, counts = __import__('numpy').unique(labels, return_counts=True)
    print("\nCluster distribution:")
    for cluster_id, count in zip(unique, counts):
        print(f"  Cluster {cluster_id}: {count} students ({count/len(labels)*100:.1f}%)")

    # Step 4: Get samples and stats for LLM
    print("\n[4/5] Analyzing clusters with LLM...")
    samples = get_cluster_samples(students_df, labels, n_samples=5)
    stats = get_cluster_stats(students_df, labels)

    # Name clusters with LLM
    profiles = name_clusters_with_llm(samples, stats)

    print("\nCluster profiles generated:")
    for profile in profiles:
        print(f"\n  Cluster {profile.cluster_id}: {profile.name}")
        print(f"    Level: {profile.level}")
        print(f"    Learning Style: {profile.learning_style}")
        print(f"    Engagement: {profile.engagement_level}")
        print(f"    Score Range: {profile.typical_score_range}")
        print(f"    Description: {profile.description[:80]}...")

    # Step 5: Save everything
    print("\n[5/5] Saving cluster data...")
    save_clusters(profiles, kmeans, scaler)
    print(f"\nSaved cluster profiles to: {DEFAULT_CLUSTERS_PATH}")
    print("Saved KMeans model and scaler to data/")

    print("\n" + "=" * 60)
    print("Setup complete!")
    print("You can now run the main application with: streamlit run app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
