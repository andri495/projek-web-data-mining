"""Clustering evaluation metrics: Elbow, Silhouette, Davies-Bouldin, and Calinski-Harabasz."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler


def evaluate_clustering_result(
    x_scaled: np.ndarray,
    labels: np.ndarray,
    inertia: float,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Compute Silhouette, Davies-Bouldin, and Calinski-Harabasz scores for a fitted clustering."""
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2 or len(x_scaled) <= len(unique_labels):
        return {
            "silhouette_score": None,
            "davies_bouldin_score": None,
            "calinski_harabasz_score": None,
            "inertia": float(inertia),
        }

    # Subsample for Silhouette if > 5000 rows to keep evaluation fast
    if len(x_scaled) > 5000:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(x_scaled), size=5000, replace=False)
        sil = float(silhouette_score(x_scaled[idx], labels[idx]))
    else:
        sil = float(silhouette_score(x_scaled, labels))

    dbi = float(davies_bouldin_score(x_scaled, labels))
    chi = float(calinski_harabasz_score(x_scaled, labels))

    return {
        "silhouette_score": round(sil, 4),
        "davies_bouldin_score": round(dbi, 4),
        "calinski_harabasz_score": round(chi, 2),
        "inertia": round(float(inertia), 2),
    }


def compute_elbow_comparison(
    df: pd.DataFrame,
    feature_cols: List[str],
    scaling_method: str = "StandardScaler",
    k_values: List[int] = [2, 3, 4, 5, 6],
    random_state: int = 42,
    n_init: int = 10,
    max_iter: int = 300,
) -> pd.DataFrame:
    """Evaluate Elbow (Inertia), Silhouette, and Davies-Bouldin across candidate K values."""
    work = df[feature_cols].apply(pd.to_numeric, errors="coerce").dropna()
    if len(work) < 4:
        return pd.DataFrame()

    if scaling_method == "MinMaxScaler":
        x_scaled = MinMaxScaler().fit_transform(work.values)
    elif scaling_method == "RobustScaler":
        x_scaled = RobustScaler().fit_transform(work.values)
    elif scaling_method == "StandardScaler":
        x_scaled = StandardScaler().fit_transform(work.values)
    else:
        x_scaled = work.values.astype(float)

    sample_idx = None
    if len(x_scaled) > 5000:
        rng = np.random.default_rng(random_state)
        sample_idx = rng.choice(len(x_scaled), size=5000, replace=False)

    rows = []
    for k in k_values:
        if k >= len(x_scaled):
            continue
        km = KMeans(n_clusters=k, random_state=random_state, n_init=n_init, max_iter=max_iter)
        labels = km.fit_predict(x_scaled)
        sil = float(silhouette_score(x_scaled[sample_idx], labels[sample_idx])) if sample_idx is not None else float(silhouette_score(x_scaled, labels))
        dbi = float(davies_bouldin_score(x_scaled, labels))
        chi = float(calinski_harabasz_score(x_scaled, labels))
        rows.append(
            {
                "K": k,
                "Inertia (SSE)": round(float(km.inertia_), 2),
                "Silhouette Score": round(sil, 4),
                "Davies-Bouldin Index": round(dbi, 4),
                "Calinski-Harabasz Index": round(chi, 2),
            }
        )
    return pd.DataFrame(rows)

