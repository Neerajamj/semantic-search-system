# 20 Newsgroups Semantic Search (AI/ML Engineer Task)

This project implements:
1. Embedding + vector database indexing for 20 Newsgroups.
2. Fuzzy (probabilistic) clustering with per-document membership distribution.
3. Cluster-aware semantic cache built from first principles (no Redis/Memcached/cache libs).
4. FastAPI service exposing cache-backed semantic query endpoints.

## Stack
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`
- Vector DB: local `Qdrant` (`qdrant-client` embedded mode)
- Fuzzy clustering: `GaussianMixture` posterior probabilities (`predict_proba`)
- API: `FastAPI` + `uvicorn`

## Project Structure
- `scripts/build_index.py`: extract archive, clean corpus, embed documents, build Qdrant collection.
- `scripts/fit_clusters.py`: choose cluster count via BIC and fit final probabilistic model.
- `scripts/analyze_clusters.py`: cluster summaries + uncertainty/boundary cases.
- `scripts/evaluate_cache_threshold.py`: threshold sensitivity experiment for semantic cache.
- `src/news_semantic_search/api.py`: API endpoints.

## Setup (venv)
```powershell
cd d:\ai_ml
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -U pip
pip install -r requirements.txt
```

## Build Artifacts
Use your full dataset or mini dataset path.

```powershell
python scripts/build_index.py --archive "c:\Users\neera\Downloads\twenty+newsgroups1\20_newsgroups.tar.gz"
python scripts/fit_clusters.py --k-min 12 --k-max 28
python scripts/analyze_clusters.py
python scripts/evaluate_cache_threshold.py --thresholds 0.75 0.80 0.84 0.88 0.92
```

For quick smoke tests:
```powershell
python scripts/build_index.py --archive "c:\Users\neera\Downloads\twenty+newsgroups1\mini_newsgroups.tar.gz"
python scripts/fit_clusters.py --k-min 6 --k-max 14
```

## Run API
Single-command startup:
```powershell
uvicorn news_semantic_search.api:app --host 0.0.0.0 --port 8000
```

## API Contract
### `POST /query`
Body:
```json
{ "query": "natural language query" }
```
Response:
```json
{
  "query": "...",
  "cache_hit": true,
  "matched_query": "...",
  "similarity_score": 0.91,
  "result": "...",
  "dominant_cluster": 3
}
```

### `GET /cache/stats`
```json
{
  "total_entries": 42,
  "hit_count": 17,
  "miss_count": 25,
  "hit_rate": 0.405
}
```

### `DELETE /cache`
Clears all entries and resets hit/miss counters.

## Notes on Design Decisions
- Text cleaning keeps only `Subject` from headers and removes routing headers, quoted replies, and signatures to reduce metadata leakage and repeated non-semantic text.
- Cluster count is selected from a range using BIC, then the final GMM is trained on full embeddings.
- Cache lookup is restricted to top-probability clusters for the query embedding, improving lookup efficiency as cache grows.
- Main cache tuning parameter is `similarity_threshold`; the threshold script shows behavior tradeoffs across values.

## Docker (Bonus)
```powershell
docker build -t news-semantic-search .
docker run --rm -p 8000:8000 -v ${PWD}\artifacts:/app/artifacts news-semantic-search
```
