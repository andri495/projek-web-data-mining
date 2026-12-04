"""Halaman 1: Dashboard Utama BAPENDA Revenue Analytics."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.data_loader import format_number
from utils.prediction import analyze_next_year_outlook
from utils.sidebar import render_shared_sidebar
from utils.theme import (
    CLUSTER_COLORS,
    NAVY_DARK,
    NAVY_PRIMARY,
    apply_bapenda_theme,
    get_active_df,
    init_session_state,
    render_page_header,
)
from utils.visualization import plot_bar_chart, plot_histogram, plot_pie_chart

st.set_page_config(page_title="Dashboard | BAPENDA Revenue Analytics", page_icon="📊", layout="wide")
apply_bapenda_theme()
init_session_state()
render_shared_sidebar()
render_page_header("Dashboard Utama — Ringkasan Eksekutif Pendapatan Daerah")

df = get_active_df()
if df is None:
    st.error("Dataset tidak ditemukan di folder `Assets/`. Pastikan file dataset tersedia.")
    st.stop()

roles = st.session_state.get("column_roles", {})
revenue_col = roles.get("revenue_col")
target_col = roles.get("target_col")
time_col = roles.get("time_col")
category_col = roles.get("category_col")
region_col = roles.get("region_col")
is_currency = st.session_state.get("is_currency", True)

if not revenue_col or revenue_col not in df.columns:
    st.error("Kolom pendapatan numerik tidak ditemukan. Silakan pilih kolom pendapatan pada sidebar kiri.")
    st.stop()


def _styled_kpi(icon: str, label: str, value: str, sub: str, accent: str = NAVY_PRIMARY) -> None:
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top: 4px solid {accent};">
            <div class="kpi-label">{icon} {label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------
# Interactive Filter Bar
# ------------------------------------------------------------------
with st.expander("Filter Tampilan Dashboard", expanded=False):
    f_cols = st.columns(3)
    filtered_df = df.copy()
    if time_col and time_col in filtered_df.columns:
        t_vals = sorted(filtered_df[time_col].dropna().unique().tolist())
        if len(t_vals) <= 50:
            sel_t = f_cols[0].multiselect(f"Filter {time_col}", t_vals, default=t_vals)
            if sel_t:
                filtered_df = filtered_df[filtered_df[time_col].isin(sel_t)]
    if region_col and region_col in filtered_df.columns:
        r_vals = sorted(filtered_df[region_col].dropna().unique().tolist())
        if len(r_vals) <= 100:
            sel_r = f_cols[1].multiselect(f"Filter {region_col}", r_vals)
            if sel_r:
                filtered_df = filtered_df[filtered_df[region_col].isin(sel_r)]
    if category_col and category_col in filtered_df.columns:
        c_vals = sorted(filtered_df[category_col].dropna().unique().tolist())
        if len(c_vals) <= 100:
            sel_c = f_cols[2].multiselect(f"Filter {category_col}", c_vals)
            if sel_c:
                filtered_df = filtered_df[filtered_df[category_col].isin(sel_c)]

if "filtered_df" not in locals() or filtered_df.empty:
    filtered_df = df.copy()

rev_s = pd.to_numeric(filtered_df[revenue_col], errors="coerce").dropna()
cluster_res = st.session_state.get("clustering_result")
n_clusters_formed = cluster_res["params"]["n_clusters"] if cluster_res else 0
n_regions = int(filtered_df[region_col].nunique(dropna=True)) if (region_col and region_col in filtered_df.columns) else None

# ------------------------------------------------------------------
# 7 Kartu Statistik Utama
# ------------------------------------------------------------------
r1_c1, r1_c2, r1_c3, r1_c4 = st.columns(4)
with r1_c1:
    _styled_kpi("💰", "Total Pendapatan", format_number(rev_s.sum(), is_currency), f"Sumber: {revenue_col}", "#1E3A8A")
with r1_c2:
    _styled_kpi("📊", "Rata-rata Pendapatan", format_number(rev_s.mean(), is_currency), f"Median: {format_number(rev_s.median(), is_currency)}", "#0284C7")
with r1_c3:
    _styled_kpi("🏆", "Pendapatan Tertinggi", format_number(rev_s.max(), is_currency), "Realisasi maksimum aktual", "#059669")
with r1_c4:
    _styled_kpi("📉", "Pendapatan Terendah", format_number(rev_s.min(), is_currency), "Realisasi minimum aktual", "#D97706")

st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

r2_c1, r2_c2, r2_c3 = st.columns(3)
with r2_c1:
    _styled_kpi("🗂️", "Jumlah Data", f"{len(filtered_df):,}", f"{filtered_df.shape[1]} kolom aktif", "#1E40AF")
with r2_c2:
    wil_val = f"{n_regions:,}" if n_regions is not None else "Tidak tersedia"
    wil_sub = f"Kolom: {region_col}" if region_col else "Kolom wilayah belum dipetakan"
    _styled_kpi("🏛️", "Jumlah Wilayah / UPTD", wil_val, wil_sub, "#0EA5E9")
with r2_c3:
    cl_val = f"{n_clusters_formed} Cluster" if n_clusters_formed > 0 else "Belum Dijalankan"
    cl_sub = "Jalankan di menu 4_KMeans_Clustering" if n_clusters_formed == 0 else "K-Means aktif & tersimpan"
    _styled_kpi("🎯", "Jumlah Cluster Terbentuk", cl_val, cl_sub, "#6366F1")

# ------------------------------------------------------------------
# Ringkasan Proyeksi Tahun Depan (Mudah Dimengerti)
# ------------------------------------------------------------------
if time_col and time_col in filtered_df.columns:
    outlook, _ = analyze_next_year_outlook(filtered_df, revenue_col, time_col, region_col=region_col)
    if outlook is not None:
        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
        msg = (
            f"**Proyeksi Tahun Depan ({outlook['next_period']}):** Pendapatan diprediksi **{outlook['direction']} "
            f"({outlook['diff_pct']:+.2f}%)** menjadi **{format_number(outlook['predicted_revenue'], is_currency)}** "
            f"dibandingkan {outlook['last_period']} ({format_number(outlook['last_revenue'], is_currency)})."
        )
        if outlook["direction"] == "NAIK":
            st.success(msg)
        elif outlook["direction"] == "TURUN":
            st.error(msg)
        else:
            st.info(msg)

# ------------------------------------------------------------------
# Grafik Visualisasi Utama
# ------------------------------------------------------------------
st.markdown('<div class="section-banner">Visualisasi Kinerja Pendapatan Daerah</div>', unsafe_allow_html=True)

v1, v2 = st.columns([1.25, 1])
with v1:
    if time_col and time_col in filtered_df.columns:
        t_df = filtered_df[[time_col, revenue_col]].dropna().copy()
        t_df[revenue_col] = pd.to_numeric(t_df[revenue_col], errors="coerce")
        t_agg = t_df.groupby(time_col, as_index=False)[revenue_col].sum().sort_values(time_col)
        fig_area = px.area(
            t_agg,
            x=time_col,
            y=revenue_col,
            markers=True,
            title=f"Perkembangan Pendapatan per Periode ({time_col})",
            color_discrete_sequence=[NAVY_PRIMARY],
        )
        fig_area.update_layout(paper_bgcolor="#FFFFFF", plot_bgcolor="#F8FAFC", height=400, margin=dict(l=40, r=20, t=50, b=40))
        st.plotly_chart(fig_area, use_container_width=True)
    else:
        seq_df = rev_s.reset_index(drop=True).head(300).to_frame(name=revenue_col)
        seq_df["Urutan"] = seq_df.index + 1
        fig_seq = px.line(seq_df, x="Urutan", y=revenue_col, title="Perkembangan Pendapatan per Record", color_discrete_sequence=[NAVY_PRIMARY])
        fig_seq.update_layout(paper_bgcolor="#FFFFFF", plot_bgcolor="#F8FAFC", height=400)
        st.plotly_chart(fig_seq, use_container_width=True)

with v2:
    st.plotly_chart(
        plot_histogram(filtered_df, revenue_col, f"Distribusi Pendapatan ({revenue_col})"),
        use_container_width=True,
    )

v3, v4 = st.columns(2)
with v3:
    if category_col and category_col in filtered_df.columns:
        c_agg = (
            filtered_df[[category_col, revenue_col]]
            .dropna()
            .groupby(category_col, as_index=False)[revenue_col]
            .sum()
            .sort_values(revenue_col, ascending=False)
            .head(10)
        )
        st.plotly_chart(
            plot_bar_chart(c_agg, category_col, revenue_col, f"Top Pendapatan Berdasarkan {category_col}", horizontal=True),
            use_container_width=True,
        )
    else:
        st.info("Kolom kategori tidak tersedia pada dataset.")

with v4:
    if category_col and category_col in filtered_df.columns:
        c_pie = (
            filtered_df[[category_col, revenue_col]]
            .dropna()
            .groupby(category_col, as_index=False)[revenue_col]
            .sum()
            .sort_values(revenue_col, ascending=False)
            .head(7)
        )
        st.plotly_chart(
            plot_pie_chart(c_pie, category_col, revenue_col, f"Proporsi Kontribusi per {category_col}"),
            use_container_width=True,
        )

v5, v6 = st.columns(2)
with v5:
    if region_col and region_col in filtered_df.columns:
        r_agg = (
            filtered_df[[region_col, revenue_col]]
            .dropna()
            .groupby(region_col, as_index=False)[revenue_col]
            .sum()
            .sort_values(revenue_col, ascending=False)
            .head(12)
        )
        st.plotly_chart(
            plot_bar_chart(r_agg, region_col, revenue_col, f"Top 12 Wilayah / UPTD ({region_col})"),
            use_container_width=True,
        )
    else:
        st.info("Kolom wilayah/UPTD tidak tersedia pada dataset.")

with v6:
    if target_col and target_col in filtered_df.columns and time_col and time_col in filtered_df.columns:
        tr_agg = filtered_df.groupby(time_col, as_index=False)[[target_col, revenue_col]].sum().sort_values(time_col)
        fig_tr = go.Figure()
        fig_tr.add_trace(go.Bar(x=tr_agg[time_col], y=tr_agg[target_col], name="Target", marker_color="#93C5FD"))
        fig_tr.add_trace(go.Bar(x=tr_agg[time_col], y=tr_agg[revenue_col], name="Realisasi", marker_color=NAVY_PRIMARY))
        fig_tr.update_layout(
            barmode="group",
            title="Perbandingan Target vs Realisasi per Periode",
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#F8FAFC",
            height=420,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_tr, use_container_width=True)

# ------------------------------------------------------------------
# Ringkasan Hasil Clustering
# ------------------------------------------------------------------
st.markdown('<div class="section-banner">Ringkasan Hasil K-Means Clustering</div>', unsafe_allow_html=True)
if cluster_res is not None:
    c_left, c_right = st.columns([1.25, 1])
    with c_left:
        st.dataframe(cluster_res["cluster_summary"], use_container_width=True)
    with c_right:
        st.plotly_chart(
            plot_pie_chart(
                cluster_res["cluster_summary"],
                names_col="Interpretasi_Cluster",
                values_col="Jumlah_Anggota",
                title="Proporsi Anggota per Cluster",
            ),
            use_container_width=True,
        )
else:
    st.info("Belum ada hasil K-Means Clustering. Buka menu **4_KMeans_Clustering** di sidebar kiri untuk menjalankan pengelompokan.")
