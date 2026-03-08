from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from news_semantic_search.data import load_documents_jsonl
from news_semantic_search.settings import ARTIFACTS_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description="Produce human-readable cluster summaries.")
    parser.add_argument("--artifacts-dir", type=str, default=str(ARTIFACTS_DIR))
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    artifacts = Path(args.artifacts_dir)
    docs = load_documents_jsonl(artifacts / "documents.jsonl")
    probs = np.load(artifacts / "cluster_probabilities.npy")
    dominant = np.load(artifacts / "dominant_clusters.npy")
    entropy = np.load(artifacts / "cluster_entropy.npy")

    cluster_to_categories: dict[int, Counter] = defaultdict(Counter)
    cluster_to_examples: dict[int, list[str]] = defaultdict(list)

    for d in docs:
        c = int(dominant[d.idx])
        cluster_to_categories[c][d.category] += 1
        if len(cluster_to_examples[c]) < args.top_k:
            cluster_to_examples[c].append(d.text[:160])

    boundary_idx = np.argsort(entropy)[::-1][:20]
    boundaries = []
    for i in boundary_idx:
        top = np.argsort(probs[i])[::-1][:3]
        boundaries.append(
            {
                "idx": int(i),
                "category": docs[i].category,
                "source_id": docs[i].source_id,
                "entropy": float(entropy[i]),
                "top3_membership": [{"cluster": int(c), "prob": float(probs[i, c])} for c in top],
                "text_preview": docs[i].text[:180],
            }
        )

    summary = []
    for cluster_id in sorted(cluster_to_categories.keys()):
        summary.append(
            {
                "cluster": cluster_id,
                "top_categories": cluster_to_categories[cluster_id].most_common(5),
                "examples": cluster_to_examples[cluster_id],
            }
        )

    out = {"clusters": summary, "boundary_cases": boundaries}
    out_path = artifacts / "cluster_summary.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
