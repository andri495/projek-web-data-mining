"""Halaman 9: Laporan Otomatis (12 Bagian Lengkap + Download PDF, Excel, CSV)."""

from __future__ import annotations

import streamlit as st

from utils.export import (
    build_report_table,
    export_csv_bytes,
    export_excel_bytes,
    export_pdf_bytes,
)
from utils.sidebar import render_shared_sidebar
from utils.theme import apply_bapenda_theme, get_active_df, init_session_state, render_page_header

st.set_page_config(page_title="Laporan | BAPENDA Revenue Analytics", page_icon="📄", layout="wide")
apply_bapenda_theme()
init_session_state()
render_shared_sidebar()
render_page_header("Laporan Otomatis — Ekspor PDF, Excel & CSV")

df = get_active_df()
if df is None:
    st.info("Silakan unggah dataset terlebih dahulu pada menu **2_Dataset**.")
    st.stop()

dataset_name = st.session_state.get("dataset_name") or "dataset"
prep_report = None
clustering_result = st.session_state.get("clustering_result")
evaluation_result = st.session_state.get("evaluation_result")
prediction_result = st.session_state.get("prediction_result")

summary_df = build_report_table(
    dataset_name=dataset_name,
    df=df,
    prep_report=prep_report,
    clustering_result=clustering_result,
    evaluation_result=evaluation_result,
    prediction_result=prediction_result,
)

st.markdown('<div class="section-banner">Pratinjau 12 Komponen Laporan Otomatis</div>', unsafe_allow_html=True)
st.dataframe(summary_df, use_container_width=True)

if clustering_result:
    st.subheader("Interpretasi & Kesimpulan Analisis")
    for interp in clustering_result["interpretations"]:
        st.markdown(f"- {interp}")
    top_c = clustering_result["cluster_summary"].iloc[0]
    st.success(
        f"**Kesimpulan:** Kelompok **{top_c['Interpretasi_Cluster']}** menyumbang **{top_c['Kontribusi_Pct']}%** "
        f"dari total pendapatan daerah pada dataset '{dataset_name}'."
    )

st.markdown('<div class="section-banner">Download Laporan</div>', unsafe_allow_html=True)
base_name = dataset_name.rsplit(".", 1)[0]
d1, d2, d3 = st.columns(3)

with d1:
    pdf_bytes = export_pdf_bytes(dataset_name, df, prep_report, clustering_result, evaluation_result, prediction_result)
    st.download_button(
        "Download Laporan PDF",
        data=pdf_bytes,
        file_name=f"Laporan_BAPENDA_{base_name}.pdf",
        mime="application/pdf",
        type="primary",
        use_container_width=True,
    )

with d2:
    xlsx_bytes = export_excel_bytes(summary_df, clustering_result, prediction_result, df)
    st.download_button(
        "Download Laporan Excel",
        data=xlsx_bytes,
        file_name=f"Laporan_BAPENDA_{base_name}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )

with d3:
    csv_bytes = export_csv_bytes(summary_df)
    st.download_button(
        "Download Laporan CSV",
        data=csv_bytes,
        file_name=f"Laporan_BAPENDA_{base_name}.csv",
        mime="text/csv",
        use_container_width=True,
    )

