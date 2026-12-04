"""Halaman 2: Pengelolaan & Pemeriksaan Struktur Dataset dari Folder Assets."""

from __future__ import annotations

import io

import pandas as pd
import streamlit as st

from utils.data_loader import (
    detect_column_roles,
    get_dataset_profile,
    list_local_datasets,
    load_dataset_from_path,
)
from utils.sidebar import render_shared_sidebar
from utils.theme import apply_bapenda_theme, init_session_state, render_page_header

st.set_page_config(page_title="Dataset | BAPENDA Revenue Analytics", page_icon="📁", layout="wide")
apply_bapenda_theme()
init_session_state()
render_shared_sidebar()
render_page_header("Manajemen Dataset — Sumber Data Folder Assets, Inspeksi Struktur, Pencarian & Filter")

local_files = list_local_datasets()
if not local_files:
    st.error("Tidak ada file dataset (CSV/Excel/JSON) ditemukan di folder `Assets/` atau `data/`.")
    st.stop()

if len(local_files) > 1:
    st.markdown('<div class="section-banner">Pilih Dataset dari Folder Assets</div>', unsafe_allow_html=True)
    chosen_local = st.selectbox("File Dataset", local_files, format_func=lambda p: p.name)
    if st.session_state.get("dataset_name") != chosen_local.name:
        df_loaded, err = load_dataset_from_path(chosen_local)
        if err:
            st.error(err)
        else:
            st.session_state["raw_df"] = df_loaded
            st.session_state["dataset_name"] = chosen_local.name
            st.session_state["processed_df"] = None
            st.session_state["prep_report"] = None
            st.session_state["clustering_result"] = None
            st.session_state["evaluation_result"] = None
            st.session_state["prediction_result"] = None
            st.session_state["column_roles"] = detect_column_roles(df_loaded)
            st.rerun()

df = st.session_state.get("raw_df")
if df is None:
    st.error("Gagal memuat dataset dari folder Assets.")
    st.stop()

profile = get_dataset_profile(df)
st.markdown('<div class="section-banner">Ringkasan Kualitas & Struktur Dataset</div>', unsafe_allow_html=True)
st.caption(f"Dataset aktif: **{st.session_state.get('dataset_name')}** (Dimuat otomatis dari folder `Assets/`)")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Jumlah Baris", f"{profile['n_rows']:,}")
m2.metric("Jumlah Kolom", f"{profile['n_cols']}")
m3.metric("Missing Values", f"{profile['total_missing']:,}")
m4.metric("Data Duplikat", f"{profile['duplicate_count']:,}")

tab_preview, tab_schema, tab_stats = st.tabs(
    ["Preview, Pencarian & Filter Data", "Nama Kolom, Tipe Data & Missing", "Statistik Deskriptif"]
)

with tab_preview:
    s1, s2 = st.columns([2, 1])
    with s1:
        search_q = st.text_input("Cari Data (seluruh kolom)", placeholder="Ketik kata kunci...")
    with s2:
        filter_col = st.selectbox("Filter Kolom", ["(Semua)"] + df.columns.tolist())

    filtered = df.copy()
    if filter_col != "(Semua)":
        uniq = filtered[filter_col].dropna().unique().tolist()
        if len(uniq) <= 200:
            sel_vals = st.multiselect(f"Pilih nilai pada '{filter_col}'", uniq)
            if sel_vals:
                filtered = filtered[filtered[filter_col].isin(sel_vals)]
        else:
            st.caption(f"Kolom '{filter_col}' memiliki {len(uniq):,} nilai unik; gunakan pencarian teks.")

    if search_q.strip():
        mask = filtered.astype(str).apply(lambda c: c.str.contains(search_q.strip(), case=False, na=False)).any(axis=1)
        filtered = filtered[mask]

    st.write(f"Menampilkan **{len(filtered):,}** dari **{len(df):,}** baris.")
    st.dataframe(filtered.head(1000), use_container_width=True, height=380)

    d1, d2 = st.columns(2)
    base_name = (st.session_state.get("dataset_name") or "dataset").rsplit(".", 1)[0]
    with d1:
        st.download_button(
            "Download Dataset (CSV)",
            data=filtered.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"filtered_{base_name}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with d2:
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            filtered.head(50000).to_excel(writer, index=False, sheet_name="Dataset")
        buf.seek(0)
        st.download_button(
            "Download Dataset (Excel)",
            data=buf.getvalue(),
            file_name=f"filtered_{base_name}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

with tab_schema:
    st.dataframe(profile["col_table"], use_container_width=True)

with tab_stats:
    num_df = df.select_dtypes(include="number")
    if not num_df.empty:
        st.subheader("Statistik Kolom Numerik")
        st.dataframe(num_df.describe().T, use_container_width=True)
    cat_df = df.select_dtypes(exclude="number")
    if not cat_df.empty:
        st.subheader("Statistik Kolom Kategorikal")
        st.dataframe(cat_df.describe().T, use_container_width=True)
