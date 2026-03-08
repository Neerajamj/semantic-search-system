from __future__ import annotations

from pathlib import Path
from threading import RLock

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .service import SemanticSearchEngine
from .settings import ARTIFACTS_DIR


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)


class QueryResponse(BaseModel):
    query: str
    cache_hit: bool
    matched_query: str | None
    similarity_score: float | None
    result: str
    dominant_cluster: int


class CacheStatsResponse(BaseModel):
    total_entries: int
    hit_count: int
    miss_count: int
    hit_rate: float


app = FastAPI(title="20 Newsgroups Semantic Cache API", version="0.1.0")
app.state.engine = None
app.state.state_lock = RLock()


@app.on_event("startup")
def startup() -> None:
    artifacts_dir = Path(ARTIFACTS_DIR)
    if not (artifacts_dir / "manifest.json").exists() or not (artifacts_dir / "gmm_cluster_model.joblib").exists():
        raise RuntimeError(
            "Artifacts missing. Run indexing and clustering scripts before starting the API."
        )
    app.state.engine = SemanticSearchEngine.from_artifacts(artifacts_dir=artifacts_dir)


@app.post("/query", response_model=QueryResponse)
def query_endpoint(req: QueryRequest) -> QueryResponse:
    with app.state.state_lock:
        if app.state.engine is None:
            raise HTTPException(status_code=500, detail="Search engine is not initialized.")
        response = app.state.engine.query(req.query)
        return QueryResponse(**response)


@app.get("/cache/stats", response_model=CacheStatsResponse)
def cache_stats_endpoint() -> CacheStatsResponse:
    with app.state.state_lock:
        if app.state.engine is None:
            raise HTTPException(status_code=500, detail="Search engine is not initialized.")
        stats = app.state.engine.cache_stats()
        return CacheStatsResponse(**stats)


@app.delete("/cache")
def clear_cache_endpoint() -> dict:
    with app.state.state_lock:
        if app.state.engine is None:
            raise HTTPException(status_code=500, detail="Search engine is not initialized.")
        app.state.engine.clear_cache()
        return {"status": "cache cleared"}
