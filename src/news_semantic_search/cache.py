from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Any

import numpy as np


@dataclass(slots=True)
class CacheEntry:
    query: str
    embedding: np.ndarray
    result: str
    dominant_cluster: int


class ClusterAwareSemanticCache:
    def __init__(
        self,
        similarity_threshold: float = 0.84,
        probe_top_clusters: int = 2,
        secondary_store_min_prob: float = 0.30,
    ) -> None:
        self.similarity_threshold = similarity_threshold
        self.probe_top_clusters = probe_top_clusters
        self.secondary_store_min_prob = secondary_store_min_prob
        self._entries_by_cluster: dict[int, list[CacheEntry]] = {}
        self._entry_count = 0
        self._hit_count = 0
        self._miss_count = 0
        self._lock = RLock()

    def _cosine(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12))

    def lookup(self, query_embedding: np.ndarray, cluster_probs: np.ndarray) -> dict[str, Any] | None:
        clusters = np.argsort(cluster_probs)[::-1][: self.probe_top_clusters]
        best_match = None
        best_score = -1.0

        with self._lock:
            for cluster_id in clusters:
                for entry in self._entries_by_cluster.get(int(cluster_id), []):
                    score = self._cosine(query_embedding, entry.embedding)
                    if score > best_score:
                        best_score = score
                        best_match = entry

            if best_match is not None and best_score >= self.similarity_threshold:
                self._hit_count += 1
                return {
                    "matched_query": best_match.query,
                    "similarity_score": best_score,
                    "result": best_match.result,
                    "dominant_cluster": best_match.dominant_cluster,
                }

            self._miss_count += 1
            return None

    def store(
        self,
        query: str,
        query_embedding: np.ndarray,
        result: str,
        cluster_probs: np.ndarray,
    ) -> int:
        clusters = np.argsort(cluster_probs)[::-1]
        dominant = int(clusters[0])
        entry = CacheEntry(
            query=query,
            embedding=query_embedding.astype(np.float32),
            result=result,
            dominant_cluster=dominant,
        )

        with self._lock:
            self._entries_by_cluster.setdefault(dominant, []).append(entry)
            if len(clusters) > 1 and cluster_probs[clusters[1]] >= self.secondary_store_min_prob:
                self._entries_by_cluster.setdefault(int(clusters[1]), []).append(entry)
            self._entry_count += 1
        return dominant

    def stats(self) -> dict[str, float]:
        with self._lock:
            total = self._hit_count + self._miss_count
            return {
                "total_entries": self._entry_count,
                "hit_count": self._hit_count,
                "miss_count": self._miss_count,
                "hit_rate": (self._hit_count / total) if total else 0.0,
            }

    def clear(self) -> None:
        with self._lock:
            self._entries_by_cluster.clear()
            self._entry_count = 0
            self._hit_count = 0
            self._miss_count = 0
