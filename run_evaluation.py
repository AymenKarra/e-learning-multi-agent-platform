#!/usr/bin/env python3

import argparse
import asyncio
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.evaluation.runner import run_evaluation, EvaluationConfig, EvaluationRunner


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the e-learning recommendation system"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output path for JSON results (optional)"
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Train/test split ratio (default: 0.8)"
    )
    parser.add_argument(
        "--num-users",
        type=int,
        default=20,
        help="Maximum number of users to evaluate (default: 20)"
    )
    parser.add_argument(
        "--num-content",
        type=int,
        default=5,
        help="Number of content samples to evaluate (default: 5)"
    )
    parser.add_argument(
        "--num-xai",
        type=int,
        default=5,
        help="Number of XAI samples to evaluate (default: 5)"
    )

    args = parser.parse_args()

    # Run evaluation
    print("\nE-Learning System Evaluation")
    print("-" * 40)
    print(f"Train ratio: {args.train_ratio}")
    print(f"Max users: {args.num_users}")
    print(f"Content samples: {args.num_content}")
    print(f"XAI samples: {args.num_xai}")
    if args.output:
        print(f"Output: {args.output}")
    print("-" * 40)

    config = EvaluationConfig(
        train_ratio=args.train_ratio,
        num_content_samples=args.num_content,
        num_xai_samples=args.num_xai
    )

    runner = EvaluationRunner(config=config)
    results = asyncio.run(runner.run_full_evaluation())

    if args.output:
        runner.export_results(args.output)

    # Print summary
    print("\n" + "=" * 40)
    print("SUMMARY")
    print("=" * 40)
    print(f"Recommendation NDCG@5: {results.ndcg_at_5:.4f}")
    print(f"Recommendation NDCG@3: {results.ndcg_at_3:.4f}")
    print(f"Generation Embedding Similarity: {results.embedding_similarity:.4f}")
    print(f"XAI Faithfulness: {results.faithfulness:.4f}")
    print(f"XAI Plausibility: {results.plausibility:.4f}")


if __name__ == "__main__":
    main()
