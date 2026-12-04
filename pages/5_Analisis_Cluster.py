"""Halaman 5: Analisis Detail Cluster, Daftar Wilayah/UPTD, Centroid & Visualisasi."""

from __future__ import annotations

import streamlit as st

from utils.sidebar import render_shared_sidebar
from utils.theme import apply_bapenda_theme, init_session_state, render_page_header
from utils.visualization import (
    plot_bar_chart,
    plot_cluster_characteristics_heatmap,
    plot_cluster_with_centroids,
)

st.set_page_config(page_title="Analisis Cluster | BAPENDA Revenue Analytics", page_icon="🔍", layout="wide")
apply_bapenda_theme()
init_session_state()
render_shared_sidebar()
render_page_header("Analisis Cluster — Karakteristik, Centroid & Daftar Wilayah per Cluster")

res = st.session_state.get("clustering_result")
if res is None:
    st.info("Belum ada hasil K-Means Clustering. Silakan jalankan clustering terlebih dahulu pada menu **4_KMeans_Clustering**.")
    st.stop()

summary_df = res["cluster_summary"]
clustered_df = res["clustered_df"]
centroids_orig = res["centroids_original"]
centroids_scaled = res["centroids_scaled"]
roles = st.session_state.get("column_roles", {})
region_col = roles.get("region_col")

st.markdown('<div class="section-banner">Tabel Karakteristik & Anggota Setiap Cluster</div>', unsafe_allow_html=True)
st.dataframe(summary_df, use_container_width=True)

v1, v2 = st.columns(2)
with v1:
    st.plotly_chart(
        plot_bar_chart(
            summary_df,
            x_col="Interpretasi_Cluster",
            y_col="Jumlah_Anggota",
            color_col="Interpretasi_Cluster",
            title="Grafik Jumlah Anggota Setiap Cluster",
        ),
        use_container_width=True,
    )
with v2:
    st.plotly_chart(
        plot_bar_chart(
            summary_df,
            x_col="Interpretasi_Cluster",
            y_col="Rata_Rata_Pendapatan",
            color_col="Interpretasi_Cluster",
            title="Perbandingan Rata-Rata Pendapatan per Cluster",
        ),
        use_container_width=True,
    )

st.markdown('<div class="section-banner">Visualisasi Scatter Plot, Karakteristik & Centroid</div>', unsafe_allow_html=True)
avail_axes = res["feature_cols"] + (["PCA_1", "PCA_2"] if len(res["feature_cols"]) >= 2 else [])
ax1, ax2 = st.columns(2)
x_axis = ax1.selectbox("Sumbu X Scatter Plot", avail_axes, index=avail_axes.index("PCA_1") if "PCA_1" in avail_axes else 0)
y_axis = ax2.selectbox("Sumbu Y Scatter Plot", avail_axes, index=avail_axes.index("PCA_2") if "PCA_2" in avail_axes else min(1, len(avail_axes) - 1))

st.plotly_chart(
    plot_cluster_with_centroids(
        clustered_df,
        centroids_orig,
        x_col=x_axis,
        y_col=y_axis,
        hover_cols=res.get("identity_cols", []),
        title=f"Scatter Plot Clustering & Centroid ({x_axis} vs {y_axis})",
    ),
    use_container_width=True,
)

c_hm, c_cent = st.columns(2)
with c_hm:
    st.plotly_chart(
        plot_cluster_characteristics_heatmap(centroids_scaled, res["feature_cols"]),
        use_container_width=True,
    )
with c_cent:
    st.subheader("Nilai Centroid Setiap Cluster (Skala Asli)")
    st.dataframe(centroids_orig, use_container_width=True, height=340)

# Daftar Wilayah / UPTD dalam setiap cluster jika tersedia
if region_col and region_col in clustered_df.columns:
    st.markdown(f'<div class="section-banner">Daftar Wilayah / UPTD ({region_col}) per Cluster</div>', unsafe_allow_html=True)
    selected_tier = st.selectbox("Pilih Kelompok Cluster", summary_df["Interpretasi_Cluster"].tolist())
    sub_reg = clustered_df[clustered_df["Interpretasi_Cluster"] == selected_tier]
    reg_summary = (
        sub_reg.groupby(region_col, as_index=False)
        .agg(
            Jumlah_Record=(res["revenue_col"], "count"),
            Total_Pendapatan=(res["revenue_col"], "sum"),
            Rata_Rata_Pendapatan=(res["revenue_col"], "mean"),
        )
        .sort_values("Total_Pendapatan", ascending=False)
    )
    st.dataframe(reg_summary, use_container_width=True)

