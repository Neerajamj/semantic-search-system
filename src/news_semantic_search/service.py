from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from .cache import ClusterAwareSemanticCache


class SemanticSearchEngine:
    def __init__(
        self,
        embedding_model_name: str,
        gmm_model_path: Path,
        qdrant_path: Path,
        collection_name: str,
        cache_threshold: float = 0.84,
    ) -> None:
        self.embedding_model_name = embedding_model_name
        self.embedder = SentenceTransformer(embedding_model_name)
        self.gmm = joblib.load(gmm_model_path)
        self.qdrant = QdrantClient(path=str(qdrant_path))
        self.collection_name = collection_name
        self.cache = ClusterAwareSemanticCache(similarity_threshold=cache_threshold)

    @classmethod
    def from_artifacts(cls, artifacts_dir: Path, cache_threshold: float = 0.84) -> "SemanticSearchEngine":
        manifest = json.loads((artifacts_dir / "manifest.json").read_text(encoding="utf-8"))
        return cls(
            embedding_model_name=manifest["embedding_model"],
            gmm_model_path=artifacts_dir / "gmm_cluster_model.joblib",
            qdrant_path=Path(manifest["qdrant_path"]),
            collection_name=manifest["collection_name"],
            cache_threshold=cache_threshold,
        )

    def _embed_query(self, query: str) -> np.ndarray:
        emb = self.embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
        return emb.astype(np.float32)

    def _retrieve(self, query_embedding: np.ndarray, dominant_cluster: int, limit: int = 5) -> str:
        hits = self.qdrant.search(
            collection_name=self.collection_name,
            query_vector=query_embedding.tolist(),
            limit=limit,
            with_payload=True,
        )

        if not hits:
            return "No relevant documents found."

        lines = []
        for i, h in enumerate(hits[:3], start=1):
            payload = h.payload or {}
            category = payload.get("category", "unknown")
            preview = payload.get("text_preview", "")
            lines.append(f"{i}. [{category}] {preview}")
        return "\n".join(lines)

    def query(self, query_text: str) -> dict:
        emb = self._embed_query(query_text)
        probs = self.gmm.predict_proba(emb.reshape(1, -1))[0]
        dominant_cluster = int(np.argmax(probs))

        cached = self.cache.lookup(emb, probs)
        if cached is not None:
            return {
                "query": query_text,
                "cache_hit": True,
                "matched_query": cached["matched_query"],
                "similarity_score": round(float(cached["similarity_score"]), 4),
                "result": cached["result"],
                "dominant_cluster": int(cached["dominant_cluster"]),
            }

        result = self._retrieve(emb, dominant_cluster=dominant_cluster)
        stored_cluster = self.cache.store(query_text, emb, result, probs)
        return {
            "query": query_text,
            "cache_hit": False,
            "matched_query": None,
            "similarity_score": None,
            "result": result,
            "dominant_cluster": stored_cluster,
        }

    def cache_stats(self) -> dict:
        return self.cache.stats()

    def clear_cache(self) -> None:
        self.cache.clear()
