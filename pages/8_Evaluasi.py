"""Halaman 8: Evaluasi Kualitas K-Means Clustering & Model Prediksi."""

from __future__ import annotations

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from utils.evaluation import compute_elbow_comparison
from utils.sidebar import render_shared_sidebar
from utils.theme import apply_bapenda_theme, get_active_df, init_session_state, render_page_header
from utils.visualization import plot_histogram

st.set_page_config(page_title="Evaluasi | BAPENDA Revenue Analytics", page_icon="📏", layout="wide")
apply_bapenda_theme()
init_session_state()
render_shared_sidebar()
render_page_header("Evaluasi Algoritma — Elbow Method, Silhouette, Davies-Bouldin & Calinski-Harabasz")

df = get_active_df()
res = st.session_state.get("clustering_result")
eval_res = st.session_state.get("evaluation_result")

if res is None or eval_res is None:
    st.info("Belum ada hasil clustering untuk dievaluasi. Jalankan K-Means pada menu **4_KMeans_Clustering** terlebih dahulu.")
else:
    st.markdown('<div class="section-banner">Metrik Evaluasi Clustering Aktif</div>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Silhouette Score", f"{eval_res.get('silhouette_score', '-')}", help="Mendekati +1 berarti pemisahan cluster sangat baik.")
    m2.metric("Davies-Bouldin Index", f"{eval_res.get('davies_bouldin_score', '-')}", help="Semakin kecil (mendekati 0) semakin baik.")
    m3.metric("Calinski-Harabasz Index", f"{eval_res.get('calinski_harabasz_score', '-')}", help="Semakin besar semakin padat & terpisah cluster.")
    m4.metric("Inertia (SSE)", f"{eval_res.get('inertia', 0):,.2f}", help="Total jarak kuadrat anggota ke centroidnya.")

    st.plotly_chart(
        plot_histogram(res["clustered_df"], "Jarak_Centroid", "Distribusi Jarak Data ke Centroid Masing-Masing"),
        use_container_width=True,
    )

    if df is not None and st.button("Hitung Perbandingan K = 2, 3, 4, 5, 6 (Elbow & Silhouette)", type="primary"):
        with st.spinner("Mengevaluasi K=2..6..."):
            comp_df = compute_elbow_comparison(
                df,
                res["feature_cols"],
                scaling_method=res["params"]["scaling_method"],
                k_values=[2, 3, 4, 5, 6],
                random_state=res["params"]["random_state"],
                n_init=res["params"]["n_init"],
                max_iter=res["params"]["max_iter"],
            )
            st.session_state["elbow_comp_df"] = comp_df

    comp_df = st.session_state.get("elbow_comp_df")
    if comp_df is not None and not comp_df.empty:
        st.dataframe(comp_df, use_container_width=True)
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(x=comp_df["K"], y=comp_df["Inertia (SSE)"], mode="lines+markers", name="Inertia (Elbow)", line=dict(color="#1E3A8A", width=2.5)), secondary_y=False)
        fig.add_trace(go.Scatter(x=comp_df["K"], y=comp_df["Silhouette Score"], mode="lines+markers", name="Silhouette Score", line=dict(color="#0284C7", width=2.5, dash="dash")), secondary_y=True)
        fig.update_layout(title="Kurva Elbow & Silhouette Score untuk Pemilihan K Optimal", paper_bgcolor="#FFFFFF", plot_bgcolor="#F8FAFC", height=380)
        st.plotly_chart(fig, use_container_width=True)

pred_res = st.session_state.get("prediction_result")
if pred_res:
    st.markdown('<div class="section-banner">Ringkasan Evaluasi Model Prediksi</div>', unsafe_allow_html=True)
    p1, p2, p3 = st.columns(3)
    p1.metric("MAE", f"{pred_res['mae']:,.2f}")
    p2.metric("RMSE", f"{pred_res['rmse']:,.2f}")
    p3.metric("R² Score", f"{pred_res['r2']:.4f}")

