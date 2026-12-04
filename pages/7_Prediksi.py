"""Halaman 7: Prediksi Pendapatan (Proyeksi Tahun Depan Naik/Turun + Linear & Random Forest Regression)."""

from __future__ import annotations

import numpy as np
import streamlit as st

from utils.data_loader import format_number
from utils.prediction import MODEL_OPTIONS, analyze_next_year_outlook, run_revenue_prediction
from utils.sidebar import render_shared_sidebar
from utils.theme import apply_bapenda_theme, get_active_df, init_session_state, render_page_header
from utils.visualization import plot_bar_chart, plot_prediction_comparison

st.set_page_config(page_title="Prediksi Pendapatan | BAPENDA Revenue Analytics", page_icon="🔮", layout="wide")
apply_bapenda_theme()
init_session_state()
render_shared_sidebar()
render_page_header("Prediksi Pendapatan — Proyeksi Tahun Depan & Evaluasi Regresi")

df = get_active_df()
if df is None:
    st.info("Silakan unggah dataset terlebih dahulu pada menu **2_Dataset**.")
    st.stop()

roles = st.session_state.get("column_roles", {})
revenue_col = roles.get("revenue_col")
time_col = roles.get("time_col")
region_col = roles.get("region_col")
is_currency = st.session_state.get("is_currency", True)

if not revenue_col or revenue_col not in df.columns:
    st.error("Kolom pendapatan numerik belum dipetakan.")
    st.stop()

tab_outlook, tab_ml = st.tabs(["Proyeksi Tahun Depan (Naik / Turun)", "Pelatihan & Evaluasi Model (Linear & Random Forest)"])

with tab_outlook:
    outlook_model = st.selectbox("Algoritma Proyeksi", list(MODEL_OPTIONS), index=0)
    outlook, err_out = analyze_next_year_outlook(df, revenue_col, time_col, region_col=region_col, model_name=outlook_model)
    if err_out:
        st.warning(err_out)
    elif outlook:
        direction = outlook["direction"]
        if direction == "NAIK":
            st.success(f"KESIMPULAN PROYEKSI {outlook['next_period']}: **PENDAPATAN DIPREDIKSI NAIK (+{outlook['diff_pct']:.2f}%)**")
        elif direction == "TURUN":
            st.error(f"KESIMPULAN PROYEKSI {outlook['next_period']}: **PENDAPATAN DIPREDIKSI TURUN ({outlook['diff_pct']:.2f}%)**")
        else:
            st.info(f"KESIMPULAN PROYEKSI {outlook['next_period']}: **PENDAPATAN DIPREDIKSI STABIL ({outlook['diff_pct']:+.2f}%)**")

        k1, k2, k3 = st.columns(3)
        k1.metric(f"Aktual ({outlook['last_period']})", format_number(outlook["last_revenue"], is_currency))
        k2.metric(f"Prediksi ({outlook['next_period']})", format_number(outlook["predicted_revenue"], is_currency), delta=f"{outlook['diff_pct']:+.2f}%")
        k3.metric("Selisih Nominal", format_number(outlook["diff_nominal"], is_currency), delta=direction)

        st.plotly_chart(
            plot_bar_chart(outlook["combined_df"], "Periode", "Pendapatan", f"Aktual vs Proyeksi {outlook['next_period']}", color_col="Jenis"),
            use_container_width=True,
        )

        reg_df = outlook.get("region_outlook_df")
        if reg_df is not None and not reg_df.empty and region_col:
            st.subheader(f"Proyeksi Naik/Turun per Wilayah ({region_col})")
            st.dataframe(reg_df, use_container_width=True)

with tab_ml:
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    c1, c2, c3 = st.columns(3)
    with c1:
        target_col = st.selectbox("Variabel Target", num_cols, index=num_cols.index(revenue_col) if revenue_col in num_cols else 0)
    with c2:
        model_name = st.selectbox("Algoritma Prediksi", list(MODEL_OPTIONS), index=1)
    with c3:
        test_size = st.slider("Proporsi Data Testing", 0.1, 0.4, 0.2, 0.05)

    mode_opts = ["timeseries_agg", "record"] if time_col else ["record"]
    pred_mode = st.selectbox("Mode Prediksi", mode_opts, format_func=lambda x: "Deret Waktu (Agregat Periode)" if x == "timeseries_agg" else "Berbasis Fitur (Record-Level)")

    pred_feats = []
    if pred_mode == "record":
        avail_feats = [c for c in num_cols if c != target_col]
        pred_feats = st.multiselect("Variabel Prediktor", avail_feats, default=[c for c in avail_feats if "id" not in c.lower()][:5])

    if st.button("Jalankan Prediksi", type="primary"):
        with st.spinner(f"Melatih {model_name}..."):
            res, err = run_revenue_prediction(df, target_col, pred_feats, model_name=model_name, time_col=time_col, test_size=float(test_size), mode=pred_mode)
            if err:
                st.error(err)
            else:
                st.session_state["prediction_result"] = res
                st.success("Prediksi selesai!")

    res = st.session_state.get("prediction_result")
    if res:
        st.caption(f"**Strategi Split:** {res['split_strategy']} | Train: {res['train_size']:,} | Test: {res['test_size']:,}")
        m1, m2, m3 = st.columns(3)
        m1.metric("MAE", format_number(res["mae"], is_currency))
        m2.metric("RMSE", format_number(res["rmse"], is_currency))
        m3.metric("R² Score", f"{res['r2']:.4f}")

        x_col = "Periode" if res["mode"] == "timeseries_agg" else "Index"
        st.plotly_chart(plot_prediction_comparison(res["eval_df"].head(200), x_col, future_df=res.get("future_df")), use_container_width=True)
        st.dataframe(res["eval_df"].head(200), use_container_width=True)

