"""Dataset upload (CSV, Excel, JSON), security validation, and dynamic schema inspection."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import io
import os

import numpy as np
import pandas as pd

ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls", ".json"}
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB security limit


def list_local_datasets(base_dir: Optional[Path] = None) -> List[Path]:
    """List CSV/Excel/JSON datasets in Assets/ or data/, excluding internal history JSON and duplicates."""
    root = base_dir or Path(__file__).resolve().parent.parent
    seen_resolved = set()
    files: List[Path] = []
    for folder_name in ("Assets", "assets", "data"):
        folder = root / folder_name
        if not folder.is_dir():
            continue
        for ext in ("*.csv", "*.xlsx", "*.xls", "*.json"):
            for p in folder.glob(ext):
                if p.name == "analysis_history.json":
                    continue
                resolved = str(p.resolve()).lower()
                if resolved not in seen_resolved:
                    seen_resolved.add(resolved)
                    files.append(p)
    return sorted(files, key=lambda p: (0 if p.parent.name.lower() == "assets" else 1, p.name.lower()))


def load_dataset_from_path(file_path: Path) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Safely load a CSV, Excel, or JSON dataset from disk."""
    try:
        suffix = file_path.suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            return None, f"Ekstensi file '{suffix}' tidak diizinkan."
        if suffix == ".csv":
            try:
                df = pd.read_csv(file_path)
            except UnicodeDecodeError:
                df = pd.read_csv(file_path, encoding="latin-1")
        elif suffix in (".xlsx", ".xls"):
            df = pd.read_excel(file_path, engine="openpyxl" if suffix == ".xlsx" else None)
        elif suffix == ".json":
            df = pd.read_json(file_path)
        else:
            return None, "Format tidak didukung."
        if df.empty:
            return None, "Dataset kosong (0 baris)."
        return df, None
    except Exception as exc:
        return None, f"Gagal membaca dataset '{file_path.name}': {exc}"


def load_uploaded_dataset(uploaded_file: Any) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Validate and load an uploaded CSV, Excel, or JSON file securely."""
    if uploaded_file is None:
        return None, "Tidak ada file yang dipilih."

    safe_name = Path(uploaded_file.name).name
    suffix = Path(safe_name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        return None, f"Format file '{suffix}' tidak diizinkan. Gunakan CSV, Excel (.xlsx/.xls), atau JSON."

    raw_bytes = uploaded_file.getvalue()
    if len(raw_bytes) == 0:
        return None, "File yang diunggah kosong (0 bytes)."
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        return None, "Ukuran file melebihi batas maksimum 50 MB."

    buffer = io.BytesIO(raw_bytes)
    try:
        if suffix == ".csv":
            try:
                df = pd.read_csv(buffer)
            except UnicodeDecodeError:
                buffer.seek(0)
                df = pd.read_csv(buffer, encoding="latin-1")
        elif suffix in (".xlsx", ".xls"):
            df = pd.read_excel(buffer, engine="openpyxl" if suffix == ".xlsx" else None)
        elif suffix == ".json":
            try:
                df = pd.read_json(buffer)
            except ValueError:
                buffer.seek(0)
                df = pd.read_json(buffer, lines=True)
        else:
            return None, "Format file tidak didukung."

        if df.empty or df.shape[1] == 0:
            return None, "Dataset tidak memiliki baris atau kolom yang valid."
        return df, None
    except Exception as exc:
        return None, f"Gagal memproses file '{safe_name}': {exc}"


def get_dataset_profile(df: pd.DataFrame) -> Dict[str, Any]:
    """Inspect dataset dimensions, column types, missing values, and duplicates."""
    n_rows, n_cols = df.shape
    missing_counts = df.isna().sum()
    col_table = pd.DataFrame(
        {
            "Nama Kolom": df.columns,
            "Tipe Data": [str(dt) for dt in df.dtypes],
            "Terisi": [int(df[c].notna().sum()) for c in df.columns],
            "Missing": [int(missing_counts[c]) for c in df.columns],
            "Missing (%)": [round(float(missing_counts[c]) / max(n_rows, 1) * 100, 2) for c in df.columns],
            "Unik": [int(df[c].nunique(dropna=True)) for c in df.columns],
        }
    )
    return {
        "n_rows": int(n_rows),
        "n_cols": int(n_cols),
        "total_missing": int(missing_counts.sum()),
        "duplicate_count": int(df.duplicated().sum()),
        "col_table": col_table,
        "numeric_cols": df.select_dtypes(include=[np.number]).columns.tolist(),
        "categorical_cols": df.select_dtypes(exclude=[np.number]).columns.tolist(),
    }


def _find_col_by_keywords(cols: List[str], keywords: Tuple[str, ...]) -> Optional[str]:
    lowered = [(c, c.lower()) for c in cols]
    for kw in keywords:
        for orig, low in lowered:
            if kw in low:
                return orig
    return None


def detect_column_roles(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """
    Automatically inspect dataset columns and suggest semantic roles
    without assuming any fixed schema.
    """
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    non_num_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    all_cols = df.columns.tolist()

    revenue_col = _find_col_by_keywords(
        num_cols,
        ("realisasi_penerimaan", "realisasi", "total_pendapatan", "pendapatan", "penerimaan", "revenue", "omzet", "amount", "total"),
    )
    if revenue_col is None and num_cols:
        non_id_num = [c for c in num_cols if c.lower() not in ("id", "tahun", "year", "bulan", "month")]
        revenue_col = non_id_num[0] if non_id_num else num_cols[0]

    target_col = _find_col_by_keywords(num_cols, ("target_penerimaan", "target_pendapatan", "target"))
    if target_col == revenue_col:
        target_col = None

    achievement_col = _find_col_by_keywords(num_cols, ("persentase_capaian", "capaian", "realisasi_pct", "pencapaian"))

    # Time column
    time_col: Optional[str] = None
    dt_cols = df.select_dtypes(include=["datetime64", "datetimetz"]).columns.tolist()
    if dt_cols:
        time_col = dt_cols[0]
    else:
        cand_time = _find_col_by_keywords(all_cols, ("tanggal", "date", "periode", "tahun", "year", "bulan", "month"))
        if cand_time is not None:
            if pd.api.types.is_numeric_dtype(df[cand_time]):
                time_col = cand_time
            else:
                parsed = pd.to_datetime(df[cand_time], errors="coerce")
                if parsed.notna().mean() > 0.7:
                    time_col = cand_time

    category_col = _find_col_by_keywords(
        non_num_cols,
        ("jenis_pajak", "kategori_pajak", "kategori", "jenis", "category", "type", "sektor", "pajak"),
    )

    region_col = _find_col_by_keywords(
        non_num_cols,
        ("uptd", "samsat", "kota_kabupaten", "kabupaten", "kota", "wilayah", "provinsi", "region", "daerah"),
    )

    return {
        "revenue_col": revenue_col,
        "target_col": target_col,
        "achievement_col": achievement_col,
        "time_col": time_col,
        "category_col": category_col,
        "region_col": region_col,
    }


def format_number(value: Any, is_currency: bool = True) -> str:
    """Format numeric values cleanly for KPIs and summaries."""
    if value is None:
        return "-"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "-"
    if np.isnan(num):
        return "-"
    prefix = "Rp " if is_currency else ""
    abs_val = abs(num)
    if abs_val >= 1e12:
        return f"{prefix}{num / 1e12:,.2f} T"
    if abs_val >= 1e9:
        return f"{prefix}{num / 1e9:,.2f} M"
    if abs_val >= 1e6:
        return f"{prefix}{num / 1e6:,.2f} Jt"
    return f"{prefix}{num:,.2f}"

