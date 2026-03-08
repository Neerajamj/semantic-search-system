from __future__ import annotations

import argparse
import json
from pathlib import Path

from news_semantic_search.service import SemanticSearchEngine
from news_semantic_search.settings import ARTIFACTS_DIR


QUERY_PAIRS = [
    ("How do I fix a car battery that keeps dying?", "car battery repeatedly drains overnight"),
    ("What does Christianity say about atheism?", "Christian arguments against atheism"),
    ("How can I speed up X11 graphics?", "improve x window performance on linux"),
    ("What are the side effects of Mac hardware upgrades?", "issues after upgrading a Macintosh"),
    ("How do gun control laws impact crime?", "relationship between firearm legislation and crime"),
    ("What does NASA say about shuttle missions?", "space shuttle mission updates from nasa"),
    ("What is the best way to encrypt files?", "methods for file encryption and decryption"),
]


def run_threshold(engine: SemanticSearchEngine, threshold: float) -> dict:
    engine.cache.clear()
    engine.cache.similarity_threshold = threshold

    for q1, q2 in QUERY_PAIRS:
        engine.query(q1)
        engine.query(q2)

    stats = engine.cache_stats()
    return {
        "threshold": threshold,
        "total_entries": int(stats["total_entries"]),
        "hit_count": int(stats["hit_count"]),
        "miss_count": int(stats["miss_count"]),
        "hit_rate": float(stats["hit_rate"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate cache behavior over multiple similarity thresholds.")
    parser.add_argument("--artifacts-dir", type=str, default=str(ARTIFACTS_DIR))
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.75, 0.80, 0.84, 0.88, 0.92])
    args = parser.parse_args()

    engine = SemanticSearchEngine.from_artifacts(Path(args.artifacts_dir))
    results = [run_threshold(engine, t) for t in args.thresholds]
    output = {"threshold_experiment": results}

    out_path = Path(args.artifacts_dir) / "cache_threshold_report.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print(json.dumps(output, indent=2))
    print(f"Saved report to: {out_path}")


if __name__ == "__main__":
    main()
