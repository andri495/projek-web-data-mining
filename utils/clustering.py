"""K-Means Clustering module for BAPENDA Revenue Analytics."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler


def _get_tier_labels_desc(k: int) -> List[str]:
    """Return Indonesian revenue tier labels ordered from HIGHEST to LOWEST revenue."""
    if k == 2:
        return ["Tingkat Pendapatan Tinggi", "Tingkat Pendapatan Rendah"]
    if k == 3:
        return ["Tingkat Pendapatan Tinggi", "Tingkat Pendapatan Sedang", "Tingkat Pendapatan Rendah"]
    if k == 4:
        return [
            "Tingkat Pendapatan Sangat Tinggi",
            "Tingkat Pendapatan Tinggi",
            "Tingkat Pendapatan Sedang",
            "Tingkat Pendapatan Rendah",
        ]
    if k == 5:
        return [
            "Tingkat Pendapatan Sangat Tinggi",
            "Tingkat Pendapatan Tinggi",
            "Tingkat Pendapatan Sedang",
            "Tingkat Pendapatan Rendah",
            "Tingkat Pendapatan Sangat Rendah",
        ]
    return [f"Tingkat Pendapatan {i + 1}" for i in range(k)]


def _build_scaler(method: str):
    if method == "MinMaxScaler":
        return MinMaxScaler()
    if method == "RobustScaler":
        return RobustScaler()
    if method == "StandardScaler":
        return StandardScaler()
    return None


def run_kmeans_pipeline(
    df: pd.DataFrame,
    revenue_col: str,
    feature_cols: List[str],
    n_clusters: int = 3,
    random_state: int = 42,
    n_init: int = 10,
    max_iter: int = 300,
    scaling_method: str = "StandardScaler",
    identity_cols: Optional[List[str]] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Execute full 10-step K-Means clustering pipeline using Scikit-learn.
    Preserves original algorithm labels ('Cluster_Asli') while assigning
    semantic revenue tier labels based on actual cluster mean revenue.
    """
    if not feature_cols:
        return None, "Pilih minimal 1 variabel numerik untuk proses K-Means Clustering."
    if revenue_col not in feature_cols:
        feature_cols = [revenue_col] + [c for c in feature_cols if c != revenue_col]

    work = df.copy()
    for col in feature_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    valid_df = work.dropna(subset=feature_cols).copy()
    if len(valid_df) < n_clusters:
        return None, f"Jumlah data valid ({len(valid_df)}) lebih sedikit daripada jumlah cluster K={n_clusters}."

    x_raw = valid_df[feature_cols].values.astype(float)
    scaler = _build_scaler(scaling_method)
    x_scaled = scaler.fit_transform(x_raw) if scaler is not None else x_raw.copy()

    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=int(random_state),
        n_init=int(n_init),
        max_iter=int(max_iter),
    )
    raw_labels = kmeans.fit_predict(x_scaled)

    # Preserve original K-Means labels
    valid_df["Cluster_Asli"] = raw_labels

    # Order clusters by ACTUAL mean revenue DESCENDING (highest revenue = Rank 0)
    mean_rev_by_raw = (
        valid_df.groupby("Cluster_Asli")[revenue_col]
        .mean()
        .sort_values(ascending=False)
    )
    ordered_raw_ids = mean_rev_by_raw.index.tolist()
    tier_labels = _get_tier_labels_desc(n_clusters)

    raw_to_rank = {raw_id: rank for rank, raw_id in enumerate(ordered_raw_ids)}
    raw_to_label = {raw_id: tier_labels[rank] for rank, raw_id in enumerate(ordered_raw_ids)}

    valid_df["Peringkat_Cluster"] = valid_df["Cluster_Asli"].map(raw_to_rank) + 1
    valid_df["Interpretasi_Cluster"] = valid_df["Cluster_Asli"].map(raw_to_label)

    # Distance to assigned centroid (in scaled space)
    centers_scaled = kmeans.cluster_centers_
    distances = np.linalg.norm(x_scaled - centers_scaled[raw_labels], axis=1)
    valid_df["Jarak_Centroid"] = distances

    # Centroids in original scale and scaled space
    centers_original = scaler.inverse_transform(centers_scaled) if scaler is not None else centers_scaled
    centroids_orig_df = pd.DataFrame(centers_original, columns=feature_cols)
    centroids_orig_df.insert(0, "Cluster_Asli", range(n_clusters))
    centroids_orig_df.insert(1, "Interpretasi_Cluster", [raw_to_label[i] for i in range(n_clusters)])
    centroids_orig_df = centroids_orig_df.sort_values(revenue_col, ascending=False).reset_index(drop=True)

    centroids_scaled_df = pd.DataFrame(centers_scaled, columns=feature_cols)
    centroids_scaled_df.insert(0, "Cluster_Asli", range(n_clusters))
    centroids_scaled_df.insert(1, "Interpretasi_Cluster", [raw_to_label[i] for i in range(n_clusters)])

    # PCA 2D projection for visualization when >= 2 features
    if len(feature_cols) >= 2:
        pca = PCA(n_components=2, random_state=int(random_state))
        coords = pca.fit_transform(x_scaled)
        valid_df["PCA_1"] = coords[:, 0]
        valid_df["PCA_2"] = coords[:, 1]
        pca_centers = pca.transform(centers_scaled)
        centroids_orig_df["PCA_1"] = [pca_centers[cid, 0] for cid in centroids_orig_df["Cluster_Asli"]]
        centroids_orig_df["PCA_2"] = [pca_centers[cid, 1] for cid in centroids_orig_df["Cluster_Asli"]]
        explained_var = float(pca.explained_variance_ratio_.sum() * 100)
    else:
        valid_df["PCA_1"] = valid_df[revenue_col]
        valid_df["PCA_2"] = 0.0
        centroids_orig_df["PCA_1"] = centroids_orig_df[revenue_col]
        centroids_orig_df["PCA_2"] = 0.0
        explained_var = 100.0

    # Summary table per cluster (ordered highest -> lowest revenue)
    total_rev_all = float(valid_df[revenue_col].sum())
    summary_rows = []
    for raw_id in ordered_raw_ids:
        sub = valid_df[valid_df["Cluster_Asli"] == raw_id]
        rev_s = sub[revenue_col]
        row_dict: Dict[str, Any] = {
            "Cluster_Asli": int(raw_id),
            "Interpretasi_Cluster": raw_to_label[raw_id],
            "Jumlah_Anggota": int(len(sub)),
            "Persentase_Anggota": round(len(sub) / len(valid_df) * 100, 2),
            "Total_Pendapatan": float(rev_s.sum()),
            "Kontribusi_Pct": round(float(rev_s.sum()) / total_rev_all * 100, 2) if total_rev_all != 0 else 0.0,
            "Rata_Rata_Pendapatan": float(rev_s.mean()),
            "Pendapatan_Tertinggi": float(rev_s.max()),
            "Pendapatan_Terendah": float(rev_s.min()),
        }
        for fcol in feature_cols:
            if fcol != revenue_col:
                row_dict[f"Rata2_{fcol}"] = float(sub[fcol].mean())
        summary_rows.append(row_dict)

    cluster_summary_df = pd.DataFrame(summary_rows)

    # Human-readable interpretations
    interpretations = [
        f"**{r['Interpretasi_Cluster']}** (Cluster Asli `{r['Cluster_Asli']}`): "
        f"beranggotakan **{r['Jumlah_Anggota']:,}** data ({r['Persentase_Anggota']}%), "
        f"rata-rata pendapatan **{r['Rata_Rata_Pendapatan']:,.2f}**, rentang "
        f"**{r['Pendapatan_Terendah']:,.2f}** s/d **{r['Pendapatan_Tertinggi']:,.2f}**, "
        f"berkontribusi **{r['Kontribusi_Pct']}%** dari total pendapatan."
        for r in summary_rows
    ]

    return {
        "clustered_df": valid_df,
        "x_scaled": x_scaled,
        "raw_labels": raw_labels,
        "feature_cols": feature_cols,
        "revenue_col": revenue_col,
        "identity_cols": [c for c in (identity_cols or []) if c in valid_df.columns],
        "params": {
            "n_clusters": int(n_clusters),
            "random_state": int(random_state),
            "n_init": int(n_init),
            "max_iter": int(max_iter),
            "scaling_method": scaling_method,
        },
        "inertia": float(kmeans.inertia_),
        "n_iter_": int(kmeans.n_iter_),
        "pca_explained_var_pct": round(explained_var, 2),
        "cluster_summary": cluster_summary_df,
        "centroids_original": centroids_orig_df,
        "centroids_scaled": centroids_scaled_df,
        "interpretations": interpretations,
    }, None



def build_regional_clustering_dataset(
    df: pd.DataFrame,
    region_col: str,
    revenue_col: str,
    time_col: Optional[str] = None,
    target_col: Optional[str] = None,
) -> Tuple[Optional[pd.DataFrame], List[str], Optional[str]]:
    """
    Aggregate dataset to 1 row per region (daerah) with total/average revenue
    and period-over-period growth (NAIK / TURUN / STABIL) for easy-to-understand
    regional K-Means clustering.
    """
    if not region_col or region_col not in df.columns:
        return None, [], "Kolom wilayah/daerah tidak ditemukan."

    work = df.copy()
    work[revenue_col] = pd.to_numeric(work[revenue_col], errors="coerce")
    work = work.dropna(subset=[region_col, revenue_col])
    if work.empty:
        return None, [], "Tidak ada data valid untuk agregasi per daerah."

    reg_agg = (
        work.groupby(region_col, as_index=False)
        .agg(
            Total_Pendapatan=(revenue_col, "sum"),
            Rata_Rata_Pendapatan=(revenue_col, "mean"),
            Jumlah_Data=(revenue_col, "count"),
        )
    )
    feature_cols = ["Total_Pendapatan", "Rata_Rata_Pendapatan"]

    if target_col and target_col in work.columns:
        work[target_col] = pd.to_numeric(work[target_col], errors="coerce")
        tgt_agg = work.groupby(region_col, as_index=False)[target_col].sum().rename(columns={target_col: "Total_Target"})
        reg_agg = reg_agg.merge(tgt_agg, on=region_col, how="left")
        reg_agg["Capaian_Target_Pct"] = np.where(
            reg_agg["Total_Target"] != 0,
            (reg_agg["Total_Pendapatan"] / reg_agg["Total_Target"]) * 100.0,
            0.0,
        ).round(2)
        feature_cols.append("Capaian_Target_Pct")

    if time_col and time_col in work.columns:
        # Compute latest period vs previous period per region
        t_series = work[time_col]
        if not pd.api.types.is_numeric_dtype(t_series):
            parsed = pd.to_datetime(t_series, errors="coerce")
            work["_t_key"] = parsed.dt.year if parsed.notna().mean() > 0.7 else t_series.astype(str)
        else:
            work["_t_key"] = t_series

        per_reg_time = (
            work.groupby([region_col, "_t_key"], as_index=False)[revenue_col]
            .sum()
            .sort_values([region_col, "_t_key"])
        )

        trend_rows = []
        for reg_name, grp in per_reg_time.groupby(region_col):
            grp = grp.sort_values("_t_key")
            if len(grp) >= 2:
                prev_p = grp["_t_key"].iloc[-2]
                curr_p = grp["_t_key"].iloc[-1]
                prev_v = float(grp[revenue_col].iloc[-2])
                curr_v = float(grp[revenue_col].iloc[-1])
                chg_nom = curr_v - prev_v
                chg_pct = (chg_nom / abs(prev_v) * 100.0) if prev_v != 0 else 0.0
                status = "NAIK" if chg_pct > 0.5 else ("TURUN" if chg_pct < -0.5 else "STABIL")
                trend_rows.append(
                    {
                        region_col: reg_name,
                        "Periode_Pembanding": f"{prev_p} -> {curr_p}",
                        "Pendapatan_Periode_Lalu": prev_v,
                        "Pendapatan_Periode_Terakhir": curr_v,
                        "Perubahan_Nominal": chg_nom,
                        "Pertumbuhan_Pct": round(chg_pct, 2),
                        "Tren_Daerah": status,
                    }
                )
            else:
                curr_v = float(grp[revenue_col].iloc[-1])
                trend_rows.append(
                    {
                        region_col: reg_name,
                        "Periode_Pembanding": str(grp["_t_key"].iloc[-1]),
                        "Pendapatan_Periode_Lalu": curr_v,
                        "Pendapatan_Periode_Terakhir": curr_v,
                        "Perubahan_Nominal": 0.0,
                        "Pertumbuhan_Pct": 0.0,
                        "Tren_Daerah": "STABIL",
                    }
                )
        trend_df = pd.DataFrame(trend_rows)
        reg_agg = reg_agg.merge(trend_df, on=region_col, how="left")
        feature_cols.append("Pertumbuhan_Pct")

    reg_agg = reg_agg.sort_values("Total_Pendapatan", ascending=False).reset_index(drop=True)
    return reg_agg, feature_cols, None
