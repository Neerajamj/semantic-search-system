from __future__ import annotations

import argparse
from pathlib import Path

from news_semantic_search.data import extract_archive
from news_semantic_search.indexing import embed_corpus
from news_semantic_search.settings import ARTIFACTS_DIR, DATA_DIR, DEFAULT_COLLECTION, DEFAULT_EMBED_MODEL


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract newsgroups archive, embed docs, and build Qdrant index.")
    parser.add_argument("--archive", type=str, required=True, help="Path to tar.gz dataset archive")
    parser.add_argument("--embedding-model", type=str, default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--collection", type=str, default=DEFAULT_COLLECTION)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--extract-dir", type=str, default=str(DATA_DIR))
    parser.add_argument("--artifacts-dir", type=str, default=str(ARTIFACTS_DIR))
    args = parser.parse_args()

    dataset_root = extract_archive(Path(args.archive), Path(args.extract_dir))
    manifest = embed_corpus(
        dataset_root=dataset_root,
        embedding_model=args.embedding_model,
        artifacts_dir=Path(args.artifacts_dir),
        collection_name=args.collection,
        batch_size=args.batch_size,
    )
    print("Index build complete.")
    print(f"Documents: {manifest['num_documents']}")
    print(f"Embeddings dim: {manifest['embedding_dim']}")
    print(f"Artifacts: {args.artifacts_dir}")


if __name__ == "__main__":
    main()
