from __future__ import annotations

import argparse
from pathlib import Path

from news_semantic_search.clustering import fit_fuzzy_clusters
from news_semantic_search.settings import ARTIFACTS_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit probabilistic clusters over corpus embeddings.")
    parser.add_argument("--artifacts-dir", type=str, default=str(ARTIFACTS_DIR))
    parser.add_argument("--k-min", type=int, default=12)
    parser.add_argument("--k-max", type=int, default=28)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = fit_fuzzy_clusters(
        artifacts_dir=Path(args.artifacts_dir),
        k_min=args.k_min,
        k_max=args.k_max,
        random_state=args.seed,
    )
    print("Clustering complete.")
    print(f"Selected clusters: {report['selected_clusters']}")
    print(f"Mean entropy: {report['mean_entropy']:.4f}")


if __name__ == "__main__":
    main()
