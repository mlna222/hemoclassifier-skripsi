"""
Shared utilities: custom CSS, Plotly chart helpers, metric formatting.
"""

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import pandas as pd


# ─── Custom CSS ───────────────────────────────────────────────────

def inject_custom_css():
    """Inject premium custom CSS into the Streamlit app."""
    st.markdown("""
    <style>
    /* ── Import Google Font ─────────────────────────── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    * { font-family: 'Inter', sans-serif; }

    /* ── Main container ─────────────────────────────── */
    .main .block-container {
        padding-top: 2rem;
        max-width: 1200px;
    }

    /* ── Glassmorphism metric cards ──────────────────── */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, rgba(0,180,216,0.08) 0%, rgba(0,180,216,0.02) 100%);
        border: 1px solid rgba(0,180,216,0.15);
        border-radius: 16px;
        padding: 1.2rem 1.4rem;
        backdrop-filter: blur(12px);
        box-shadow: 0 4px 24px rgba(0,0,0,0.2);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 32px rgba(0,180,216,0.15);
    }

    /* ── Sidebar styling ────────────────────────────── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1321 0%, #0a0e17 100%);
        border-right: 1px solid rgba(0,180,216,0.1);
    }

    /* ── Buttons ────────────────────────────────────── */
    .stButton > button {
        background: linear-gradient(135deg, #00B4D8 0%, #0077B6 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.6rem 1.5rem;
        font-weight: 600;
        font-size: 0.95rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 16px rgba(0,180,216,0.25);
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 24px rgba(0,180,216,0.35);
    }

    /* ── Selectbox & Inputs ─────────────────────────── */
    .stSelectbox > div > div,
    .stMultiSelect > div > div,
    .stNumberInput > div > div > input,
    .stTextInput > div > div > input {
        border-radius: 10px !important;
        border: 1px solid rgba(0,180,216,0.2) !important;
        background-color: rgba(17,24,39,0.8) !important;
    }

    /* ── Tabs ───────────────────────────────────────── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 8px 20px;
        font-weight: 500;
    }

    /* ── Expanders ──────────────────────────────────── */
    .streamlit-expanderHeader {
        background: rgba(0,180,216,0.05);
        border-radius: 12px;
        font-weight: 600;
    }

    /* ── Dataframes ─────────────────────────────────── */
    .stDataFrame {
        border-radius: 12px;
        overflow: hidden;
    }

    /* ── Success / Info / Warning boxes ──────────────── */
    .stAlert {
        border-radius: 12px;
    }

    /* ── Header gradient ────────────────────────────── */
    .gradient-header {
        background: linear-gradient(135deg, #00B4D8 0%, #0077B6 50%, #023E8A 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-weight: 800;
        font-size: 2.4rem;
        margin-bottom: 0.5rem;
    }

    .sub-header {
        color: #94a3b8;
        font-size: 1.1rem;
        font-weight: 300;
        margin-bottom: 2rem;
    }

    /* ── Card container ─────────────────────────────── */
    .glass-card {
        background: linear-gradient(135deg, rgba(17,24,39,0.9) 0%, rgba(10,14,23,0.9) 100%);
        border: 1px solid rgba(0,180,216,0.12);
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        backdrop-filter: blur(12px);
        box-shadow: 0 4px 24px rgba(0,0,0,0.15);
    }

    /* ── Feature badge ──────────────────────────────── */
    .feature-badge {
        display: inline-block;
        background: rgba(0,180,216,0.12);
        color: #00B4D8;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        margin: 2px;
    }

    /* ── Animated pulse dot ─────────────────────────── */
    .pulse-dot {
        display: inline-block;
        width: 8px; height: 8px;
        background: #00B4D8;
        border-radius: 50%;
        margin-right: 8px;
        animation: pulse 2s infinite;
    }
    @keyframes pulse {
        0% { box-shadow: 0 0 0 0 rgba(0,180,216,0.5); }
        70% { box-shadow: 0 0 0 10px rgba(0,180,216,0); }
        100% { box-shadow: 0 0 0 0 rgba(0,180,216,0); }
    }

    /* ── Divider ────────────────────────────────────── */
    .styled-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent 0%, rgba(0,180,216,0.3) 50%, transparent 100%);
        margin: 2rem 0;
        border: none;
    }
    </style>
    """, unsafe_allow_html=True)


def page_header(title, subtitle=""):
    """Render a styled page header."""
    st.markdown(f'<h1 class="gradient-header">{title}</h1>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<p class="sub-header">{subtitle}</p>', unsafe_allow_html=True)
    st.markdown('<div class="styled-divider"></div>', unsafe_allow_html=True)


def glass_card(content_html):
    """Render content inside a glass card."""
    st.markdown(f'<div class="glass-card">{content_html}</div>', unsafe_allow_html=True)


# ─── Plotly Chart Helpers ─────────────────────────────────────────

PLOTLY_TEMPLATE = {
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(0,0,0,0)",
    "font": {"color": "#e2e8f0", "family": "Inter"},
    "xaxis": {"gridcolor": "rgba(148,163,184,0.08)", "zerolinecolor": "rgba(148,163,184,0.1)"},
    "yaxis": {"gridcolor": "rgba(148,163,184,0.08)", "zerolinecolor": "rgba(148,163,184,0.1)"},
}

COLORS = ["#00B4D8", "#0077B6", "#023E8A", "#48CAE4", "#90E0EF", "#CAF0F8",
          "#ADE8F4", "#0096C7", "#005F73", "#03045E"]


def style_plotly_fig(fig, height=450):
    """Apply the app's dark theme to a Plotly figure."""
    fig.update_layout(
        **PLOTLY_TEMPLATE,
        height=height,
        margin=dict(l=40, r=40, t=50, b=40),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            bordercolor="rgba(0,180,216,0.15)",
            borderwidth=1,
            font=dict(size=12)
        ),
    )
    return fig


def plot_class_distribution(y, title="Class Distribution"):
    """Bar chart of class counts."""
    counts = pd.Series(y).value_counts().sort_index()
    fig = px.bar(
        x=counts.index.astype(str), y=counts.values,
        labels={"x": "Class", "y": "Count"},
        title=title,
        color=counts.index.astype(str),
        color_discrete_sequence=COLORS,
    )
    fig.update_traces(
        marker_line_width=0,
        opacity=0.9,
        texttemplate="%{y}",
        textposition="outside",
    )
    return style_plotly_fig(fig)


def plot_confusion_matrix(cm, class_names):
    """Heatmap of a confusion matrix."""
    class_names = [str(c) for c in class_names]
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=class_names,
        y=class_names,
        colorscale=[[0, "#0a0e17"], [0.5, "#0077B6"], [1, "#00B4D8"]],
        text=cm,
        texttemplate="%{text}",
        textfont={"size": 16, "color": "white"},
        hoverongaps=False,
        showscale=True,
        colorbar=dict(title="Count"),
    ))
    fig.update_layout(
        title="Confusion Matrix",
        xaxis_title="Predicted",
        yaxis_title="Actual",
        xaxis=dict(tickmode="array", tickvals=list(range(len(class_names))), ticktext=class_names),
        yaxis=dict(tickmode="array", tickvals=list(range(len(class_names))), ticktext=class_names, autorange="reversed"),
    )
    return style_plotly_fig(fig, height=500)


def plot_feature_importance(importances, feature_names, title="Feature Importance"):
    """Horizontal bar chart of feature importances."""
    df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
    df = df.sort_values("Importance", ascending=True)
    fig = px.bar(
        df, x="Importance", y="Feature", orientation="h",
        title=title,
        color="Importance",
        color_continuous_scale=["#023E8A", "#0077B6", "#00B4D8", "#48CAE4"],
    )
    fig.update_traces(marker_line_width=0)
    fig.update_layout(coloraxis_showscale=False)
    return style_plotly_fig(fig, height=max(300, len(feature_names) * 35))


def plot_correlation_heatmap(df, title="Feature Correlation"):
    """Plotly heatmap of feature correlations."""
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()
    fig = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.columns.tolist(),
        colorscale=[[0, "#023E8A"], [0.5, "#0a0e17"], [1, "#00B4D8"]],
        text=np.round(corr.values, 2),
        texttemplate="%{text}",
        textfont={"size": 11},
        zmin=-1, zmax=1,
        colorbar=dict(title="r"),
    ))
    fig.update_layout(title=title)
    return style_plotly_fig(fig, height=550)


def plot_metrics_comparison(runs_df, metric_col="accuracy", title="Model Accuracy Comparison"):
    """Bar chart comparing a metric across multiple training runs."""
    fig = px.bar(
        runs_df, x="algorithm", y=metric_col,
        title=title,
        color="algorithm",
        color_discrete_sequence=COLORS,
        text=metric_col,
    )
    fig.update_traces(
        texttemplate="%{text:.4f}",
        textposition="outside",
        marker_line_width=0,
        opacity=0.9,
    )
    fig.update_layout(showlegend=False, xaxis_title="Model", yaxis_title=metric_col.replace("_", " ").title())
    return style_plotly_fig(fig)


def plot_cv_results_heatmap(cv_results_df, param_x, param_y, score_col="mean_test_score"):
    """Heatmap of grid search CV results across two parameters."""
    if param_y and param_x != param_y:
        pivot = cv_results_df.pivot_table(
            values=score_col, index=param_y, columns=param_x, aggfunc="mean"
        )
        fig = go.Figure(data=go.Heatmap(
            z=pivot.values,
            x=[str(c) for c in pivot.columns],
            y=[str(r) for r in pivot.index],
            colorscale=[[0, "#023E8A"], [0.5, "#0077B6"], [1, "#00B4D8"]],
            text=np.round(pivot.values, 4),
            texttemplate="%{text}",
            textfont={"size": 13},
            colorbar=dict(title="Score"),
        ))
        fig.update_layout(
            title=f"Grid Search: {param_x} vs {param_y}",
            xaxis_title=param_x,
            yaxis_title=param_y,
        )
    else:
        fig = px.bar(
            cv_results_df.sort_values(score_col, ascending=False).head(20),
            x=param_x, y=score_col,
            title=f"Grid Search Scores by {param_x}",
            color=score_col,
            color_continuous_scale=["#023E8A", "#0077B6", "#00B4D8"],
        )
        fig.update_layout(coloraxis_showscale=False)
    return style_plotly_fig(fig, height=480)


def plot_probability_distribution(probas, class_names):
    """Bar chart of prediction probabilities."""
    class_names = [str(c) for c in class_names]
    fig = px.bar(
        x=class_names, y=probas,
        labels={"x": "Class", "y": "Probability"},
        title="Prediction Confidence",
        color=class_names,
        color_discrete_sequence=COLORS,
    )
    fig.update_traces(
        texttemplate="%{y:.2%}",
        textposition="outside",
        marker_line_width=0,
        opacity=0.9,
    )
    fig.update_layout(showlegend=False, yaxis_range=[0, 1.1])
    return style_plotly_fig(fig, height=380)


# ─── Metric Display Helpers ──────────────────────────────────────

def display_metrics_row(metrics_dict):
    """Display metrics in a row of Streamlit metric cards."""
    cols = st.columns(len(metrics_dict))
    for col, (label, value) in zip(cols, metrics_dict.items()):
        with col:
            if isinstance(value, float):
                st.metric(label=label, value=f"{value:.4f}")
            else:
                st.metric(label=label, value=str(value))
