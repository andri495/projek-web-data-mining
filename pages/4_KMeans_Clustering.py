"""Halaman 4: K-Means Clustering (Mode Perbandingan Daerah Naik/Turun & Mode Detail)."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from utils.clustering import build_regional_clustering_dataset, run_kmeans_pipeline
from utils.data_loader import format_number
from utils.evaluation import evaluate_clustering_result
from utils.sidebar import render_shared_sidebar
from utils.theme import (
    CLUSTER_COLORS,
    apply_bapenda_theme,
    get_active_df,
    init_session_state,
    render_page_header,
)
from utils.visualization import plot_bar_chart, plot_cluster_with_centroids

st.set_page_config(page_title="K-Means Clustering | BAPENDA Revenue Analytics", page_icon="🎯", layout="wide")
apply_bapenda_theme()
init_session_state()
render_shared_sidebar()
render_page_header("K-Means Clustering — Pengelompokan & Perbandingan Daerah (Naik / Turun)")

df = get_active_df()
if df is None:
    st.error("Dataset tidak ditemukan di folder `Assets/`.")
    st.stop()

roles = st.session_state.get("column_roles", {})
revenue_col = roles.get("revenue_col")
target_col = roles.get("target_col")
time_col = roles.get("time_col")
region_col = roles.get("region_col")
is_currency = st.session_state.get("is_currency", True)
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

if not num_cols or not revenue_col:
    st.error("Kolom numerik pendapatan tidak ditemukan pada dataset.")
    st.stop()

# Mode selector: Regional Comparison (Default & Easy to Understand) vs Raw Transaction Rows
mode_options = ["Perbandingan Daerah (Naik / Turun)", "Detail Semua Baris Data"] if region_col else ["Detail Semua Baris Data"]
cluster_mode = st.radio(
    "Pilih Mode Pengelompokan K-Means",
    mode_options,
    horizontal=True,
    help="Mode Perbandingan Daerah mengelompokkan setiap kota/kabupaten/UPTD dan langsung menunjukkan daerah mana yang NAIK atau TURUN.",
)

if cluster_mode == "Perbandingan Daerah (Naik / Turun)" and region_col:
    reg_df, default_reg_feats, reg_err = build_regional_clustering_dataset(
        df=df,
        region_col=region_col,
        revenue_col=revenue_col,
        time_col=time_col,
        target_col=target_col,
    )
    if reg_err or reg_df is None:
        st.error(reg_err or "Gagal menyiapkan data per daerah.")
        st.stop()

    st.markdown('<div class="section-banner">A. Pengaturan Pengelompokan Daerah</div>', unsafe_allow_html=True)
    avail_reg_num = [c for c in reg_df.select_dtypes(include=[np.number]).columns if c != "Jumlah_Data"]
    selected_features = st.multiselect(
        "Variabel Perbandingan Daerah untuk K-Means",
        options=avail_reg_num,
        default=default_reg_feats,
    )
    active_input_df = reg_df
    active_rev_col = "Total_Pendapatan"
    identity_cols = [region_col] + (["Tren_Daerah", "Periode_Pembanding"] if "Tren_Daerah" in reg_df.columns else [])
    max_k_allowed = min(5, max(2, len(reg_df) - 1))
else:
    st.markdown('<div class="section-banner">A. Pemilihan Variabel Clustering & Kolom Identitas</div>', unsafe_allow_html=True)
    default_feats = [revenue_col]
    for c in num_cols:
        if c != revenue_col and all(k not in c.lower() for k in ("tahun", "year", "id", "bulan")):
            default_feats.append(c)
        if len(default_feats) >= 4:
            break
    c_var1, c_var2 = st.columns(2)
    with c_var1:
        selected_features = st.multiselect("Pilih Variabel Numerik untuk K-Means", options=num_cols, default=default_feats)
    with c_var2:
        default_ids = [c for c in [region_col, roles.get("category_col"), time_col] if c and c in df.columns]
        identity_cols = st.multiselect("Kolom Identitas Hasil", options=df.columns.tolist(), default=default_ids)
    active_input_df = df
    active_rev_col = revenue_col
    max_k_allowed = 5

st.markdown('<div class="section-banner">B. Pengaturan Parameter Algoritma K-Means</div>', unsafe_allow_html=True)
k_choices = [k for k in [2, 3, 4, 5] if k <= max_k_allowed] or [2]
p1, p2, p3, p4, p5 = st.columns(5)
with p1:
    k_clusters = st.selectbox("Jumlah Cluster (K)", k_choices, index=min(1, len(k_choices) - 1))
with p2:
    scaling_method = st.selectbox("Metode Normalisasi", ["StandardScaler", "MinMaxScaler", "RobustScaler", "Tanpa Scaling"])
with p3:
    random_state = st.number_input("Random State", min_value=0, max_value=9999, value=42, step=1)
with p4:
    n_init = st.number_input("Inisialisasi Centroid (n_init)", min_value=1, max_value=50, value=10, step=1)
with p5:
    max_iter = st.number_input("Maksimum Iterasi", min_value=50, max_value=1000, value=300, step=50)

if st.button("Jalankan K-Means Clustering", type="primary", use_container_width=True):
    if active_rev_col not in selected_features:
        selected_features = [active_rev_col] + selected_features

    with st.spinner("Menjalankan K-Means Clustering..."):
        res, err = run_kmeans_pipeline(
            df=active_input_df,
            revenue_col=active_rev_col,
            feature_cols=selected_features,
            n_clusters=int(k_clusters),
            random_state=int(random_state),
            n_init=int(n_init),
            max_iter=int(max_iter),
            scaling_method=scaling_method,
            identity_cols=identity_cols,
        )
        if err:
            st.error(err)
        else:
            res["mode"] = cluster_mode
            eval_res = evaluate_clustering_result(
                res["x_scaled"], res["raw_labels"], res["inertia"], random_state=int(random_state)
            )
            st.session_state["clustering_result"] = res
            st.session_state["evaluation_result"] = eval_res
            st.success("K-Means Clustering selesai!")

res = st.session_state.get("clustering_result")
eval_res = st.session_state.get("evaluation_result")

if res is not None:
    st.markdown('<div class="section-banner">C. Hasil Pengelompokan & Status Naik / Turun</div>', unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Jumlah Cluster (K)", res["params"]["n_clusters"])
    m2.metric("Jumlah Data / Daerah", f"{len(res['clustered_df']):,}")
    m3.metric("Silhouette Score", f"{eval_res['silhouette_score']}" if eval_res else "-")
    m4.metric("Inertia (SSE)", f"{res['inertia']:,.2f}")

    out_df = res["clustered_df"]

    # If regional mode with Tren_Daerah, show super clear NAIK vs TURUN summary!
    if "Tren_Daerah" in out_df.columns and region_col and region_col in out_df.columns:
        n_naik = int((out_df["Tren_Daerah"] == "NAIK").sum())
        n_turun = int((out_df["Tren_Daerah"] == "TURUN").sum())
        n_stabil = int((out_df["Tren_Daerah"] == "STABIL").sum())

        t1, t2, t3 = st.columns(3)
        t1.success(f"**Daerah NAIK:** {n_naik} daerah")
        t2.error(f"**Daerah TURUN:** {n_turun} daerah")
        t3.info(f"**Daerah STABIL:** {n_stabil} daerah")

        # Interactive Scatter: Total Pendapatan vs Pertumbuhan (%) with Region labels
        if "Pertumbuhan_Pct" in out_df.columns:
            fig_reg = px.scatter(
                out_df,
                x="Total_Pendapatan",
                y="Pertumbuhan_Pct",
                color="Interpretasi_Cluster",
                symbol="Tren_Daerah",
                text=region_col,
                hover_data=[region_col, "Pendapatan_Periode_Lalu", "Pendapatan_Periode_Terakhir", "Pertumbuhan_Pct", "Tren_Daerah"],
                title=f"Peta Kelompok Daerah ({region_col}): Total Pendapatan vs Pertumbuhan (%)",
                color_discrete_sequence=CLUSTER_COLORS,
                height=500,
            )
            fig_reg.update_traces(textposition="top center", marker=dict(size=12))
            fig_reg.add_hline(y=0, line_dash="dash", line_color="#64748B", annotation_text="Batas Naik/Turun (0%)")
            fig_reg.update_layout(paper_bgcolor="#FFFFFF", plot_bgcolor="#F8FAFC")
            st.plotly_chart(fig_reg, use_container_width=True)

        st.subheader("Daftar Lengkap Daerah, Kelompok Cluster & Status Naik/Turun")
        display_cols = [
            c
            for c in [
                region_col,
                "Interpretasi_Cluster",
                "Tren_Daerah",
                "Pertumbuhan_Pct",
                "Total_Pendapatan",
                "Pendapatan_Periode_Lalu",
                "Pendapatan_Periode_Terakhir",
                "Periode_Pembanding",
                "Cluster_Asli",
            ]
            if c in out_df.columns
        ]
        st.dataframe(out_df[display_cols], use_container_width=True)
    else:
        x_vis = "PCA_1" if len(res["feature_cols"]) >= 2 else res["revenue_col"]
        y_vis = "PCA_2" if len(res["feature_cols"]) >= 2 else "Jarak_Centroid"
        st.plotly_chart(
            plot_cluster_with_centroids(
                out_df,
                res["centroids_original"],
                x_col=x_vis,
                y_col=y_vis,
                hover_cols=res.get("identity_cols", []),
                title=f"Visualisasi Cluster & Centroid (PCA Varians: {res['pca_explained_var_pct']}%)",
            ),
            use_container_width=True,
        )

    st.subheader("Interpretasi Otomatis Setiap Kelompok")
    for interp in res["interpretations"]:
        st.markdown(f"- {interp}")

    st.subheader("Ringkasan Statistik per Cluster")
    st.dataframe(res["cluster_summary"], use_container_width=True)

    st.subheader("Download Hasil Clustering")
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "Download Hasil Clustering (CSV)",
            data=out_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="hasil_kmeans_bapenda.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl2:
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            res["cluster_summary"].to_excel(writer, index=False, sheet_name="Ringkasan_Cluster")
            res["centroids_original"].to_excel(writer, index=False, sheet_name="Centroid")
            out_df.head(50000).to_excel(writer, index=False, sheet_name="Data_Terkluster")
        buf.seek(0)
        st.download_button(
            "Download Hasil Clustering (Excel)",
            data=buf.getvalue(),
            file_name="hasil_kmeans_bapenda.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
