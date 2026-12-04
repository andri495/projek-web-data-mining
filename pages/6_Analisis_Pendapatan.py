"""Halaman 6: Analisis Pendapatan Tambahan (dinamis sesuai kolom yang tersedia)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.data_loader import format_number
from utils.sidebar import render_shared_sidebar
from utils.theme import apply_bapenda_theme, get_active_df, init_session_state, render_page_header
from utils.visualization import plot_bar_chart, plot_line_chart

st.set_page_config(page_title="Analisis Pendapatan | BAPENDA Revenue Analytics", page_icon="📈", layout="wide")
apply_bapenda_theme()
init_session_state()
render_shared_sidebar()
render_page_header("Analisis Pendapatan — Target vs Realisasi, Tren & Perbandingan Dimensi")

df = get_active_df()
if df is None:
    st.info("Silakan unggah dataset terlebih dahulu pada menu **2_Dataset**.")
    st.stop()

roles = st.session_state.get("column_roles", {})
revenue_col = roles.get("revenue_col")
target_col = roles.get("target_col")
time_col = roles.get("time_col")
category_col = roles.get("category_col")
region_col = roles.get("region_col")
is_currency = st.session_state.get("is_currency", True)

if not revenue_col or revenue_col not in df.columns:
    st.error("Kolom pendapatan utama belum dipetakan.")
    st.stop()

# 1. Perbandingan Target & Realisasi + Persentase Pencapaian Target (jika tersedia)
if target_col and target_col in df.columns:
    st.markdown('<div class="section-banner">Perbandingan Target & Realisasi Pendapatan</div>', unsafe_allow_html=True)
    tot_target = float(pd.to_numeric(df[target_col], errors="coerce").sum())
    tot_real = float(pd.to_numeric(df[revenue_col], errors="coerce").sum())
    capaian_pct = (tot_real / tot_target * 100.0) if tot_target != 0 else 0.0

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Target", format_number(tot_target, is_currency))
    m2.metric("Total Realisasi", format_number(tot_real, is_currency))
    m3.metric("Persentase Pencapaian Target", f"{capaian_pct:.2f}%")

    if time_col and time_col in df.columns:
        tr_agg = df.groupby(time_col, as_index=False)[[target_col, revenue_col]].sum().sort_values(time_col)
        fig_tr = go.Figure()
        fig_tr.add_trace(go.Bar(x=tr_agg[time_col], y=tr_agg[target_col], name="Target", marker_color="#93C5FD"))
        fig_tr.add_trace(go.Bar(x=tr_agg[time_col], y=tr_agg[revenue_col], name="Realisasi", marker_color="#1E3A8A"))
        fig_tr.update_layout(barmode="group", title="Perbandingan Target vs Realisasi per Periode", paper_bgcolor="#FFFFFF", plot_bgcolor="#F8FAFC", height=390)
        st.plotly_chart(fig_tr, use_container_width=True)

# 2. Tren Pendapatan & Analisis Pertumbuhan (jika kolom waktu tersedia)
if time_col and time_col in df.columns:
    st.markdown('<div class="section-banner">Tren & Analisis Pertumbuhan Pendapatan</div>', unsafe_allow_html=True)
    t_df = df[[time_col, revenue_col]].dropna().copy()
    t_df[revenue_col] = pd.to_numeric(t_df[revenue_col], errors="coerce")
    t_agg = t_df.groupby(time_col, as_index=False)[revenue_col].sum().sort_values(time_col)
    t_agg["Pertumbuhan_Pct"] = t_agg[revenue_col].pct_change() * 100.0

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(plot_line_chart(t_agg, time_col, revenue_col, f"Tren Pendapatan ({time_col})"), use_container_width=True)
    with c2:
        chg_df = t_agg.dropna(subset=["Pertumbuhan_Pct"])
        if not chg_df.empty:
            st.plotly_chart(plot_bar_chart(chg_df, time_col, "Pertumbuhan_Pct", "Pertumbuhan Pendapatan (%)"), use_container_width=True)
    st.dataframe(t_agg, use_container_width=True)

# 3. Perbandingan Jenis Pajak / Kategori (jika tersedia)
if category_col and category_col in df.columns:
    st.markdown(f'<div class="section-banner">Perbandingan Berdasarkan Kategori ({category_col})</div>', unsafe_allow_html=True)
    cat_agg = (
        df.groupby(category_col, as_index=False)[revenue_col]
        .agg(["sum", "mean", "count"])
        .reset_index()
        .rename(columns={"sum": "Total_Pendapatan", "mean": "Rata_Rata", "count": "Jumlah_Data"})
        .sort_values("Total_Pendapatan", ascending=False)
    )
    st.plotly_chart(plot_bar_chart(cat_agg.head(15), category_col, "Total_Pendapatan", f"Perbandingan {category_col}", horizontal=True), use_container_width=True)
    st.dataframe(cat_agg, use_container_width=True)

# 4. Perbandingan Penerimaan Antar-UPTD / Wilayah (jika tersedia)
if region_col and region_col in df.columns:
    st.markdown(f'<div class="section-banner">Perbandingan Penerimaan Antar-Wilayah / UPTD ({region_col})</div>', unsafe_allow_html=True)
    reg_agg = (
        df.groupby(region_col, as_index=False)[revenue_col]
        .agg(["sum", "mean", "count"])
        .reset_index()
        .rename(columns={"sum": "Total_Pendapatan", "mean": "Rata_Rata", "count": "Jumlah_Data"})
        .sort_values("Total_Pendapatan", ascending=False)
    )
    st.plotly_chart(plot_bar_chart(reg_agg.head(15), region_col, "Total_Pendapatan", f"Penerimaan per {region_col}"), use_container_width=True)
    st.dataframe(reg_agg, use_container_width=True)

