"""Interactive Plotly and Matplotlib/Seaborn visualizations for BAPENDA Revenue Analytics."""

from __future__ import annotations

from typing import List, Optional

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

from utils.theme import CLUSTER_COLORS, NAVY_DARK, NAVY_PRIMARY


def _style_plotly(fig: go.Figure, title: str, height: int = 420) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=NAVY_DARK)),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(color="#1E293B", size=12),
        height=height,
        margin=dict(l=40, r=25, t=55, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#E2E8F0", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#E2E8F0", zeroline=False)
    return fig


def plot_line_chart(df: pd.DataFrame, x_col: str, y_col: str, title: str, color_col: Optional[str] = None) -> go.Figure:
    fig = px.line(df, x=x_col, y=y_col, color=color_col, markers=True, color_discrete_sequence=CLUSTER_COLORS)
    return _style_plotly(fig, title)


def plot_bar_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    color_col: Optional[str] = None,
    horizontal: bool = False,
) -> go.Figure:
    if horizontal:
        fig = px.bar(df, x=y_col, y=x_col, color=color_col, orientation="h", color_discrete_sequence=CLUSTER_COLORS)
    else:
        fig = px.bar(df, x=x_col, y=y_col, color=color_col, color_discrete_sequence=CLUSTER_COLORS)
    return _style_plotly(fig, title)


def plot_pie_chart(df: pd.DataFrame, names_col: str, values_col: str, title: str) -> go.Figure:
    fig = px.pie(df, names=names_col, values=values_col, hole=0.42, color_discrete_sequence=CLUSTER_COLORS)
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return _style_plotly(fig, title)


def plot_histogram(df: pd.DataFrame, col: str, title: str, nbins: int = 35) -> go.Figure:
    fig = px.histogram(df, x=col, nbins=nbins, color_discrete_sequence=[NAVY_PRIMARY])
    return _style_plotly(fig, title)


def plot_box_chart(df: pd.DataFrame, y_col: str, title: str, x_col: Optional[str] = None) -> go.Figure:
    fig = px.box(df, x=x_col, y=y_col, color=x_col, color_discrete_sequence=CLUSTER_COLORS)
    return _style_plotly(fig, title)


def plot_cluster_with_centroids(
    clustered_df: pd.DataFrame,
    centroids_df: pd.DataFrame,
    x_col: str,
    y_col: str,
    hover_cols: Optional[List[str]] = None,
    title: str = "Scatter Plot Hasil K-Means Clustering & Centroid",
) -> go.Figure:
    sample_df = clustered_df.sample(min(len(clustered_df), 4000), random_state=42) if len(clustered_df) > 4000 else clustered_df
    h_cols = [c for c in (hover_cols or []) if c in sample_df.columns] + ["Cluster_Asli"]

    fig = px.scatter(
        sample_df,
        x=x_col,
        y=y_col,
        color="Interpretasi_Cluster",
        hover_data=h_cols,
        opacity=0.72,
        color_discrete_sequence=CLUSTER_COLORS,
    )

    if x_col in centroids_df.columns and y_col in centroids_df.columns:
        fig.add_trace(
            go.Scatter(
                x=centroids_df[x_col],
                y=centroids_df[y_col],
                mode="markers+text",
                name="Centroid",
                text=[f"C{c}" for c in centroids_df["Cluster_Asli"]],
                textposition="top center",
                marker=dict(
                    symbol="diamond",
                    size=16,
                    color="#0B1F3A",
                    line=dict(width=2, color="#FFFFFF"),
                ),
            )
        )
    return _style_plotly(fig, title, height=470)


def plot_cluster_characteristics_heatmap(centroids_scaled_df: pd.DataFrame, feature_cols: List[str]) -> go.Figure:
    """Visualize standardized cluster centroids across features as an interactive heatmap."""
    z_data = centroids_scaled_df[feature_cols].values.round(2)
    y_labels = centroids_scaled_df["Interpretasi_Cluster"].tolist()
    fig = px.imshow(
        z_data,
        x=feature_cols,
        y=y_labels,
        text_auto=True,
        color_continuous_scale="Blues",
        aspect="auto",
    )
    return _style_plotly(fig, "Karakteristik Centroid Setiap Cluster (Skala Terstandarisasi)", height=380)


def plot_prediction_comparison(
    eval_df: pd.DataFrame,
    x_col: str,
    title: str = "Perbandingan Nilai Aktual vs Prediksi",
    future_df: Optional[pd.DataFrame] = None,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=eval_df[x_col],
            y=eval_df["Aktual"],
            mode="lines+markers",
            name="Nilai Aktual",
            line=dict(color=NAVY_DARK, width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=eval_df[x_col],
            y=eval_df["Prediksi"],
            mode="lines+markers",
            name="Nilai Prediksi",
            line=dict(color="#0284C7", width=2.5, dash="dash"),
        )
    )
    if future_df is not None and not future_df.empty:
        fig.add_trace(
            go.Scatter(
                x=future_df["Periode"],
                y=future_df["Prediksi_Masa_Depan"],
                mode="lines+markers",
                name="Proyeksi Mendatang",
                line=dict(color="#10B981", width=2.5, dash="dot"),
            )
        )
    return _style_plotly(fig, title, height=430)


def plot_seaborn_heatmap(df: pd.DataFrame, numeric_cols: List[str], title: str = "Heatmap Korelasi Variabel"):
    corr = df[numeric_cols].corr()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="Blues", linewidths=0.5, ax=ax)
    ax.set_title(title, fontsize=12, fontweight="bold", color=NAVY_DARK)
    plt.tight_layout()
    return fig

