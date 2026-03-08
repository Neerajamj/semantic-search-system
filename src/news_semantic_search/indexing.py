from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

from .data import iter_documents, save_documents_jsonl


def embed_corpus(
    dataset_root: Path,
    embedding_model: str,
    artifacts_dir: Path,
    collection_name: str,
    batch_size: int = 128,
) -> dict:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    docs = list(iter_documents(dataset_root))
    if not docs:
        raise ValueError(f"No documents parsed from {dataset_root}")

    model = SentenceTransformer(embedding_model)
    texts = [d.text for d in docs]
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32)

    docs_path = artifacts_dir / "documents.jsonl"
    emb_path = artifacts_dir / "embeddings.npy"
    save_documents_jsonl(docs, docs_path)
    np.save(emb_path, embeddings)

    qdrant_path = artifacts_dir / "qdrant"
    client = QdrantClient(path=str(qdrant_path))
    dim = embeddings.shape[1]
    client.recreate_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )

    points = []
    for d, e in zip(docs, embeddings):
        payload = {
            "category": d.category,
            "source_id": d.source_id,
            "text_preview": d.text[:280],
        }
        points.append(PointStruct(id=d.idx, vector=e.tolist(), payload=payload))

    for i in range(0, len(points), 1000):
        client.upsert(collection_name=collection_name, points=points[i : i + 1000], wait=True)

    manifest = {
        "documents_path": str(docs_path),
        "embeddings_path": str(emb_path),
        "qdrant_path": str(qdrant_path),
        "embedding_model": embedding_model,
        "collection_name": collection_name,
        "num_documents": len(docs),
        "embedding_dim": dim,
    }
    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
