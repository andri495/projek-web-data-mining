"""Shared sidebar helper (background column-role detection without extra sidebar blocks)."""

from __future__ import annotations

import streamlit as st

from utils.data_loader import detect_column_roles


def render_shared_sidebar() -> None:
    """Ensure column roles are detected automatically without extra sidebar clutter."""
    raw_df = st.session_state.get("raw_df")
    if raw_df is not None and not st.session_state.get("column_roles"):
        st.session_state["column_roles"] = detect_column_roles(raw_df)
