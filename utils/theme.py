"""Shared UI theme, CSS styling, and session state helpers for BAPENDA Revenue Analytics."""

from __future__ import annotations

import streamlit as st

APP_NAME = "BAPENDA REVENUE ANALYTICS"
APP_TAGLINE = "Sistem Data Mining & Pengelompokan Pendapatan Daerah — BAPENDA Provinsi Lampung"

NAVY_DARK = "#0B1F3A"
NAVY_PRIMARY = "#1E3A8A"
BLUE_LIGHT = "#38BDF8"
BLUE_SOFT = "#EFF6FF"
WHITE = "#FFFFFF"
BG_PAGE = "#F8FAFC"
BORDER_COLOR = "#DBEAFE"
TEXT_DARK = "#0F172A"
TEXT_MUTED = "#64748B"

CLUSTER_COLORS = [
    "#1E3A8A",
    "#0284C7",
    "#10B981",
    "#F59E0B",
    "#EF4444",
    "#6366F1",
]


def apply_bapenda_theme() -> None:
    """Apply Navy Blue, White, and Light Blue government BI styling."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {BG_PAGE};
            color: {TEXT_DARK};
        }}

        [data-testid="stSidebar"] {{
            background-color: #0F172A;
            color: {WHITE};
            border-right: 1px solid #1E293B;
        }}
        [data-testid="stSidebar"] * {{
            color: #F8FAFC;
        }}

        /* Sidebar Navigation Menu Items (Clean Enterprise BI Style) */
        [data-testid="stSidebarNav"] {{
            padding-top: 0.75rem;
        }}
        [data-testid="stSidebarNav"] ul {{
            gap: 0.22rem;
        }}
        [data-testid="stSidebarNavLink"] {{
            border-radius: 6px !important;
            padding: 0.52rem 0.75rem !important;
            margin: 0.06rem 0.45rem !important;
            border-left: 3px solid transparent;
            transition: background-color 0.15s ease, color 0.15s ease, box-shadow 0.15s ease !important;
            background: transparent;
            font-size: 0.92rem !important;
            font-weight: 500 !important;
        }}
        [data-testid="stSidebarNavLink"] span {{
            color: #F1F5F9 !important;
        }}
        [data-testid="stSidebarNavLink"]:hover {{
            background-color: rgba(59, 130, 246, 0.18) !important;
        }}
        [data-testid="stSidebarNavLink"]:hover span {{
            color: #FFFFFF !important;
            text-shadow: 0 0 8px rgba(255, 255, 255, 0.28);
        }}
        [data-testid="stSidebarNavLink"][aria-current="page"] {{
            background-color: #2563EB !important;
            border-left: 3px solid #93C5FD !important;
            box-shadow: 0 2px 10px rgba(37, 99, 235, 0.35);
        }}
        [data-testid="stSidebarNavLink"][aria-current="page"] span {{
            color: #FFFFFF !important;
            font-weight: 600 !important;
            text-shadow: 0 0 10px rgba(255, 255, 255, 0.35);
        }}

        .bapenda-header {{
            background: linear-gradient(135deg, {NAVY_DARK} 0%, {NAVY_PRIMARY} 65%, #0284C7 100%);
            padding: 1.4rem 1.8rem;
            border-radius: 14px;
            color: {WHITE};
            margin-bottom: 1.4rem;
            box-shadow: 0 4px 16px rgba(11, 31, 58, 0.16);
            border-left: 6px solid {BLUE_LIGHT};
        }}
        .bapenda-header h1 {{
            margin: 0;
            font-size: 1.65rem;
            font-weight: 700;
            color: {WHITE};
            letter-spacing: -0.01em;
            text-shadow: 0 1px 10px rgba(255, 255, 255, 0.25);
        }}
        .bapenda-header p {{
            margin: 0.35rem 0 0 0;
            font-size: 0.92rem;
            color: #E0F2FE;
        }}

        .kpi-card {{
            background-color: {WHITE};
            border: 1px solid #BFDBFE;
            border-top: 4px solid {NAVY_PRIMARY};
            border-radius: 12px;
            padding: 1rem 1.15rem;
            box-shadow: 0 3px 12px rgba(30, 58, 138, 0.07);
            transition: box-shadow 0.2s ease, border-color 0.2s ease;
            height: 100%;
        }}
        .kpi-card:hover {{
            border-color: #60A5FA;
            box-shadow: 0 6px 18px rgba(37, 99, 235, 0.14);
        }}
        .kpi-label {{
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #1E40AF;
            margin-bottom: 0.35rem;
        }}
        .kpi-value {{
            font-size: 1.38rem;
            font-weight: 800;
            color: #0B1F3A;
            line-height: 1.25;
            word-break: break-word;
        }}
        .kpi-sub {{
            font-size: 0.78rem;
            color: #475569;
            margin-top: 0.3rem;
        }}

        .section-banner {{
            background-color: {BLUE_SOFT};
            border-left: 4px solid {NAVY_PRIMARY};
            padding: 0.65rem 1rem;
            border-radius: 0 8px 8px 0;
            font-weight: 700;
            color: {NAVY_DARK};
            margin: 0.75rem 0 1rem 0;
            font-size: 1.05rem;
        }}

        .stButton > button[kind="primary"] {{
            background-color: {NAVY_PRIMARY};
            border-color: {NAVY_PRIMARY};
            color: {WHITE};
            border-radius: 8px;
            font-weight: 600;
        }}
        .stButton > button[kind="primary"]:hover {{
            background-color: {NAVY_DARK};
            border-color: {NAVY_DARK};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(subtitle: str = APP_TAGLINE) -> None:
    """Render the consistent BAPENDA Revenue Analytics header."""
    st.markdown(
        f"""
        <div class="bapenda-header">
            <h1>{APP_NAME}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str = "") -> None:
    """Render a white & navy blue KPI card."""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    """Ensure all shared session_state keys exist and auto-load dataset from Assets/."""
    defaults = {
        "raw_df": None,
        "dataset_name": None,
        "column_roles": {},
        "is_currency": True,
        "clustering_result": None,
        "evaluation_result": None,
        "prediction_result": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    if st.session_state["raw_df"] is None or st.session_state.get("dataset_name") == "analysis_history.json":
        from utils.data_loader import detect_column_roles, list_local_datasets, load_dataset_from_path

        local_files = list_local_datasets()
        if local_files:
            df_loaded, err = load_dataset_from_path(local_files[0])
            if err is None and df_loaded is not None:
                st.session_state["raw_df"] = df_loaded
                st.session_state["dataset_name"] = local_files[0].name
                st.session_state["column_roles"] = detect_column_roles(df_loaded)


def get_active_df():
    """Return active dataset from session state."""
    return st.session_state.get("raw_df")

