"""Report export (PDF, Excel, CSV) and persistent analysis history snapshots."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
import io
import json
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from fpdf import FPDF


HISTORY_PATH = Path(__file__).resolve().parent.parent / "data" / "analysis_history.json"


def _safe_text(text: Any) -> str:
    s = str(text)
    for k, v in {
        "\u2013": "-",
        "\u2014": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
        "\u00b2": "2",
        "\u2265": ">=",
        "\u2264": "<=",
    }.items():
        s = s.replace(k, v)
    return s.encode("latin-1", errors="replace").decode("latin-1")


def build_report_table(
    dataset_name: str,
    df: pd.DataFrame,
    prep_report: Optional[Dict[str, Any]],
    clustering_result: Optional[Dict[str, Any]],
    evaluation_result: Optional[Dict[str, Any]],
    prediction_result: Optional[Dict[str, Any]],
) -> pd.DataFrame:
    """Build structured summary table of all 12 report sections."""
    rows: List[Dict[str, str]] = [
        {"Bagian": "1. Identitas Dataset", "Item": "Nama Dataset", "Nilai": dataset_name},
        {"Bagian": "1. Identitas Dataset", "Item": "Tanggal Laporan", "Nilai": datetime.now().strftime("%Y-%m-%d %H:%M:%S")},
        {"Bagian": "2. Jumlah Data", "Item": "Jumlah Baris x Kolom", "Nilai": f"{df.shape[0]:,} baris x {df.shape[1]} kolom"},
        {"Bagian": "2. Jumlah Data", "Item": "Total Missing Values", "Nilai": f"{int(df.isna().sum().sum()):,}"},
        {"Bagian": "2. Jumlah Data", "Item": "Total Data Duplikat", "Nilai": f"{int(df.duplicated().sum()):,}"},
    ]

    if prep_report:
        rows.append({"Bagian": "4. Preprocessing", "Item": "Baris Sebelum -> Sesudah", "Nilai": f"{prep_report['before']['rows']:,} -> {prep_report['after']['rows']:,}"})
        rows.append({"Bagian": "4. Preprocessing", "Item": "Tahapan", "Nilai": "; ".join(prep_report.get("steps_log", []))})
    else:
        rows.append({"Bagian": "4. Preprocessing", "Item": "Status", "Nilai": "Menggunakan dataset asli (atau preprocessing default pada K-Means)"})

    if clustering_result:
        p = clustering_result["params"]
        rows.append({"Bagian": "3. Variabel Digunakan", "Item": "Variabel Numerik Clustering", "Nilai": ", ".join(clustering_result["feature_cols"])})
        rows.append({"Bagian": "5. Metode K-Means", "Item": "Algoritma", "Nilai": "K-Means Clustering (Scikit-learn)"})
        rows.append(
            {
                "Bagian": "6. Parameter Algoritma",
                "Item": "K / Random State / n_init / max_iter / Scaling",
                "Nilai": f"K={p['n_clusters']}, random_state={p['random_state']}, n_init={p['n_init']}, max_iter={p['max_iter']}, scaling={p['scaling_method']}",
            }
        )
        rows.append({"Bagian": "7. Hasil Clustering", "Item": "Iterasi Konvergensi", "Nilai": str(clustering_result.get("n_iter_", "-"))})
        for _, cr in clustering_result["cluster_summary"].iterrows():
            rows.append(
                {
                    "Bagian": "8. Karakteristik Cluster",
                    "Item": f"{cr['Interpretasi_Cluster']} (Asli: {cr['Cluster_Asli']})",
                    "Nilai": f"{cr['Jumlah_Anggota']:,} data ({cr['Persentase_Anggota']}%), Rata-rata: {cr['Rata_Rata_Pendapatan']:,.2f}",
                }
            )

    if evaluation_result:
        rows.append({"Bagian": "9. Hasil Evaluasi", "Item": "Silhouette Score", "Nilai": str(evaluation_result.get("silhouette_score", "-"))})
        rows.append({"Bagian": "9. Hasil Evaluasi", "Item": "Davies-Bouldin Index", "Nilai": str(evaluation_result.get("davies_bouldin_score", "-"))})
        rows.append({"Bagian": "9. Hasil Evaluasi", "Item": "Calinski-Harabasz Index", "Nilai": str(evaluation_result.get("calinski_harabasz_score", "-"))})
        rows.append({"Bagian": "9. Hasil Evaluasi", "Item": "Inertia (SSE)", "Nilai": str(evaluation_result.get("inertia", "-"))})

    if prediction_result:
        rows.append(
            {
                "Bagian": "9. Hasil Evaluasi Prediksi",
                "Item": f"{prediction_result['model_name']}",
                "Nilai": f"MAE={prediction_result['mae']:,.2f}, RMSE={prediction_result['rmse']:,.2f}, R2={prediction_result['r2']:.4f}",
            }
        )

    return pd.DataFrame(rows)


def export_csv_bytes(df_table: pd.DataFrame) -> bytes:
    return df_table.to_csv(index=False).encode("utf-8-sig")


def export_excel_bytes(
    summary_df: pd.DataFrame,
    clustering_result: Optional[Dict[str, Any]] = None,
    prediction_result: Optional[Dict[str, Any]] = None,
    raw_sample: Optional[pd.DataFrame] = None,
) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Ringkasan_Laporan", index=False)
        if clustering_result:
            clustering_result["cluster_summary"].to_excel(writer, sheet_name="Karakteristik_Cluster", index=False)
            clustering_result["centroids_original"].to_excel(writer, sheet_name="Centroid_Cluster", index=False)
            clustering_result["clustered_df"].head(5000).to_excel(writer, sheet_name="Data_Hasil_Clustering", index=False)
        if prediction_result and prediction_result.get("eval_df") is not None:
            prediction_result["eval_df"].to_excel(writer, sheet_name="Evaluasi_Prediksi", index=False)
        if raw_sample is not None:
            raw_sample.head(1000).to_excel(writer, sheet_name="Sampel_Dataset", index=False)
    buf.seek(0)
    return buf.getvalue()


def _render_cluster_bar_png(clustering_result: Dict[str, Any]) -> Optional[str]:
    summary = clustering_result["cluster_summary"]
    if summary.empty:
        return None
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.bar(summary["Interpretasi_Cluster"], summary["Rata_Rata_Pendapatan"], color="#1E3A8A")
    ax.set_title("Rata-Rata Pendapatan per Cluster", fontsize=11, fontweight="bold", color="#0B1F3A")
    ax.set_ylabel("Rata-rata Pendapatan", fontsize=9)
    plt.xticks(rotation=15, ha="right", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    fig.savefig(tmp.name, dpi=140)
    plt.close(fig)
    return tmp.name


def export_pdf_bytes(
    dataset_name: str,
    df: pd.DataFrame,
    prep_report: Optional[Dict[str, Any]],
    clustering_result: Optional[Dict[str, Any]],
    evaluation_result: Optional[Dict[str, Any]],
    prediction_result: Optional[Dict[str, Any]],
) -> bytes:
    """Generate complete 12-section BAPENDA PDF report with embedded chart."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Header
    pdf.set_fill_color(11, 31, 58)
    pdf.rect(10, 10, 190, 24, style="F")
    pdf.set_xy(14, 14)
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 7, _safe_text("BAPENDA REVENUE ANALYTICS - PROVINSI LAMPUNG"), ln=True)
    pdf.set_x(14)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.cell(0, 6, _safe_text(f"Laporan Analisis & K-Means Clustering | Dataset: {dataset_name}"), ln=True)
    pdf.ln(10)

    def sec(title: str) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_fill_color(239, 246, 255)
        pdf.set_text_color(11, 31, 58)
        pdf.cell(0, 7.5, _safe_text(title), ln=True, fill=True)
        pdf.ln(1.5)
        pdf.set_font("Helvetica", "", 9.5)
        pdf.set_text_color(30, 41, 59)

    def write_line(text: str) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 5.2, _safe_text(text))

    sec("1 & 2. Identitas dan Jumlah Data")
    write_line(f"- Nama Dataset: {dataset_name} | Tanggal: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    write_line(f"- Jumlah Data: {df.shape[0]:,} baris x {df.shape[1]} kolom | Missing: {int(df.isna().sum().sum()):,} | Duplikat: {int(df.duplicated().sum()):,}")
    pdf.ln(2)

    sec("3 & 4. Variabel & Tahapan Preprocessing")
    if clustering_result:
        write_line(f"- Variabel Clustering: {', '.join(clustering_result['feature_cols'])}")
    if prep_report:
        write_line(f"- Perubahan Data: {prep_report['before']['rows']:,} -> {prep_report['after']['rows']:,} baris")
        for s in prep_report.get("steps_log", [])[:5]:
            write_line(f"  * {s}")
    else:
        write_line("- Menggunakan dataset aktual tanpa modifikasi preprocessing terpisah.")
    pdf.ln(2)

    sec("5, 6, 7 & 8. Metode K-Means, Parameter, Hasil & Karakteristik Cluster")
    if clustering_result:
        p = clustering_result["params"]
        write_line(
            f"- Parameter: K={p['n_clusters']}, random_state={p['random_state']}, "
            f"n_init={p['n_init']}, max_iter={p['max_iter']}, scaling={p['scaling_method']}"
        )
        for _, cr in clustering_result["cluster_summary"].iterrows():
            write_line(
                f"  * {cr['Interpretasi_Cluster']} (Cluster Asli {cr['Cluster_Asli']}): "
                f"{cr['Jumlah_Anggota']:,} anggota ({cr['Persentase_Anggota']}%), "
                f"Rata-rata={cr['Rata_Rata_Pendapatan']:,.2f}, Max={cr['Pendapatan_Tertinggi']:,.2f}, Min={cr['Pendapatan_Terendah']:,.2f}"
            )
    else:
        write_line("- K-Means Clustering belum dijalankan pada sesi ini.")
    pdf.ln(2)

    sec("9. Hasil Evaluasi")
    if evaluation_result:
        write_line(
            f"- Clustering: Silhouette={evaluation_result.get('silhouette_score')}, "
            f"Davies-Bouldin={evaluation_result.get('davies_bouldin_score')}, "
            f"Calinski-Harabasz={evaluation_result.get('calinski_harabasz_score')}, "
            f"Inertia={evaluation_result.get('inertia')}"
        )
    if prediction_result:
        write_line(
            f"- Prediksi ({prediction_result['model_name']}): "
            f"MAE={prediction_result['mae']:,.2f}, RMSE={prediction_result['rmse']:,.2f}, R2={prediction_result['r2']:.4f}"
        )
    pdf.ln(2)

    sec("10. Grafik Visualisasi")
    if clustering_result:
        png = _render_cluster_bar_png(clustering_result)
        if png:
            pdf.image(png, x=15, w=175)
            pdf.ln(3)
    else:
        write_line("- Grafik clustering akan tampil setelah K-Means dijalankan.")

    sec("11 & 12. Interpretasi Hasil & Kesimpulan Analisis")
    if clustering_result:
        for interp in clustering_result["interpretations"]:
            write_line(f"- {interp.replace('**', '').replace('`', '')}")
        top_c = clustering_result["cluster_summary"].iloc[0]
        write_line(
            f"Kesimpulan: Kelompok pendapatan tertinggi ({top_c['Interpretasi_Cluster']}) "
            f"menyumbang {top_c['Kontribusi_Pct']}% dari total pendapatan daerah pada dataset yang dianalisis."
        )
    else:
        write_line("Kesimpulan: Dataset telah dimuat dan siap untuk dilakukan pengelompokan K-Means.")

    return bytes(pdf.output())


def load_history_records() -> List[Dict[str, Any]]:
    if not HISTORY_PATH.exists():
        return []
    try:
        data = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_history_snapshot(
    dataset_name: str,
    clustering_result: Dict[str, Any],
    evaluation_result: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Save a complete clustering & evaluation snapshot so the user can reopen it later."""
    records = load_history_records()
    snapshot = {
        "id": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "tanggal_analisis": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "nama_dataset": dataset_name,
        "variabel": clustering_result["feature_cols"],
        "revenue_col": clustering_result["revenue_col"],
        "identity_cols": clustering_result.get("identity_cols", []),
        "jumlah_cluster": clustering_result["params"]["n_clusters"],
        "parameter_kmeans": clustering_result["params"],
        "hasil_evaluasi": evaluation_result or {},
        "ringkasan_cluster": clustering_result["cluster_summary"].to_dict(orient="records"),
        "interpretasi": clustering_result["interpretations"],
    }
    updated = [snapshot] + records
    updated = updated[:50]
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_PATH.write_text(json.dumps(updated, indent=2, ensure_ascii=False), encoding="utf-8")
    return updated


def clear_history_records() -> List[Dict[str, Any]]:
    try:
        if HISTORY_PATH.exists():
            HISTORY_PATH.unlink()
    except Exception:
        pass
    return []

