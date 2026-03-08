from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.mixture import GaussianMixture

from .data import load_documents_jsonl


def _pick_cluster_count(
    embeddings: np.ndarray,
    k_min: int,
    k_max: int,
    random_state: int,
    sample_size: int = 5000,
) -> tuple[int, list[dict]]:
    rng = np.random.default_rng(random_state)
    if embeddings.shape[0] > sample_size:
        idx = rng.choice(embeddings.shape[0], size=sample_size, replace=False)
        fit_data = embeddings[idx]
    else:
        fit_data = embeddings

    scores = []
    best_k = k_min
    best_bic = float("inf")
    for k in range(k_min, k_max + 1):
        gmm = GaussianMixture(
            n_components=k,
            covariance_type="diag",
            random_state=random_state,
            max_iter=200,
            reg_covar=1e-5,
        )
        gmm.fit(fit_data)
        bic = gmm.bic(fit_data)
        scores.append({"k": k, "bic": bic})
        if bic < best_bic:
            best_bic = bic
            best_k = k
    return best_k, scores


def fit_fuzzy_clusters(
    artifacts_dir: Path,
    k_min: int = 12,
    k_max: int = 28,
    random_state: int = 42,
) -> dict:
    embeddings = np.load(artifacts_dir / "embeddings.npy")
    manifest = json.loads((artifacts_dir / "manifest.json").read_text(encoding="utf-8"))
    docs = load_documents_jsonl(Path(manifest["documents_path"]))

    best_k, bic_scores = _pick_cluster_count(embeddings, k_min=k_min, k_max=k_max, random_state=random_state)

    gmm = GaussianMixture(
        n_components=best_k,
        covariance_type="diag",
        random_state=random_state,
        max_iter=300,
        reg_covar=1e-5,
    )
    gmm.fit(embeddings)

    probs = gmm.predict_proba(embeddings)
    dominant = probs.argmax(axis=1).astype(int)
    entropy = -(probs * np.log(probs + 1e-12)).sum(axis=1)

    np.save(artifacts_dir / "cluster_probabilities.npy", probs)
    np.save(artifacts_dir / "dominant_clusters.npy", dominant)
    np.save(artifacts_dir / "cluster_entropy.npy", entropy)
    joblib.dump(gmm, artifacts_dir / "gmm_cluster_model.joblib")

    analysis_rows = []
    for d in docs:
        row_probs = probs[d.idx]
        top = np.argsort(row_probs)[::-1][:3]
        analysis_rows.append(
            {
                "idx": d.idx,
                "category": d.category,
                "source_id": d.source_id,
                "dominant_cluster": int(dominant[d.idx]),
                "entropy": float(entropy[d.idx]),
                "top3": [{"cluster": int(c), "prob": float(row_probs[c])} for c in top],
                "text_preview": d.text[:260],
            }
        )
    (artifacts_dir / "cluster_analysis.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=True) for r in analysis_rows),
        encoding="utf-8",
    )

    clustering_report = {
        "selected_clusters": best_k,
        "selection_metric": "BIC on GaussianMixture(diag covariance)",
        "bic_scores": bic_scores,
        "mean_entropy": float(entropy.mean()),
        "max_entropy": float(entropy.max()),
    }
    (artifacts_dir / "clustering_report.json").write_text(
        json.dumps(clustering_report, indent=2), encoding="utf-8"
    )
    return clustering_report
