"""BAPENDA REVENUE ANALYTICS — Entry Point."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="BAPENDA REVENUE ANALYTICS | Provinsi Lampung",
    page_icon=":material/account_balance:",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = [
    st.Page("pages/1_Dashboard.py", title="Dashboard", icon=":material/dashboard:", default=True),
    st.Page("pages/2_Dataset.py", title="Dataset", icon=":material/table_chart:"),
    st.Page("pages/4_KMeans_Clustering.py", title="K-Means Clustering", icon=":material/scatter_plot:"),
    st.Page("pages/5_Analisis_Cluster.py", title="Analisis Cluster", icon=":material/workspaces:"),
    st.Page("pages/6_Analisis_Pendapatan.py", title="Analisis Pendapatan", icon=":material/trending_up:"),
    st.Page("pages/7_Prediksi.py", title="Prediksi Pendapatan", icon=":material/insights:"),
    st.Page("pages/8_Evaluasi.py", title="Evaluasi", icon=":material/analytics:"),
    st.Page("pages/9_Laporan.py", title="Laporan", icon=":material/description:"),
]

pg = st.navigation(pages)
pg.run()
