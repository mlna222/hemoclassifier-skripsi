"""
Shared utilities: custom CSS, Plotly chart helpers, metric formatting,
and specialized research visualizations matching Klasifikasi_RF_Final_Merged (1).ipynb.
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

    /* ── Clinical tag ──────────────────────────────── */
    .tag-normal {
        background: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.3);
        padding: 4px 12px;
        border-radius: 12px;
        font-weight: 600;
    }
    .tag-anemia {
        background: rgba(239, 68, 68, 0.15);
        color: #ef4444;
        border: 1px solid rgba(239, 68, 68, 0.3);
        padding: 4px 12px;
        border-radius: 12px;
        font-weight: 600;
    }
    .tag-polisitemia {
        background: rgba(245, 158, 11, 0.15);
        color: #f59e0b;
        border: 1px solid rgba(245, 158, 11, 0.3);
        padding: 4px 12px;
        border-radius: 12px;
        font-weight: 600;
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

COLORS = ["#00B4D8", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6", "#EC4899",
          "#48CAE4", "#0077B6", "#023E8A", "#0096C7"]

CLASS_COLOR_MAP = {
    "Normal": "#10B981",       # Emerald Green
    "Anemia": "#EF4444",       # Crimson Red
    "Polisitemia": "#F59E0B",   # Amber / Orange
}


def style_plotly_fig(fig, height=450):
    """Apply the app's dark theme to a Plotly figure."""
    fig.update_layout(
        **PLOTLY_TEMPLATE,
        height=height,
        margin=dict(l=40, r=40, t=50, b=40),
        legend=dict(
            bgcolor="rgba(15,23,42,0.8)",
            bordercolor="rgba(0,180,216,0.2)",
            borderwidth=1,
            font=dict(size=12, color="#e2e8f0")
        ),
    )
    return fig


# ─── 1. Multi-class ROC Curve ─────────────────────────────────────

def plot_multiclass_roc_curve(roc_curves, macro_auc=None, title="Multi-Class ROC Curves (One-vs-Rest)"):
    """
    Plot ROC curves for each target class (Anemia, Normal, Polisitemia) with AUC values.
    """
    fig = go.Figure()

    # Diagonal random guess line
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode="lines",
        line=dict(color="rgba(148,163,184,0.4)", dash="dash", width=1.5),
        name="Baseline (AUC = 0.50)",
        hoverinfo="none"
    ))

    # Add each class curve
    for i, (cls_name, data) in enumerate(roc_curves.items()):
        cls_color = CLASS_COLOR_MAP.get(cls_name, COLORS[i % len(COLORS)])
        auc_val = data.get("auc", 0.0)
        fig.add_trace(go.Scatter(
            x=data["fpr"],
            y=data["tpr"],
            mode="lines",
            line=dict(color=cls_color, width=2.5),
            name=f"{cls_name} (AUC = {auc_val:.3f})",
            hovertemplate=f"<b>{cls_name}</b><br>FPR: %{{x:.3f}}<br>TPR: %{{y:.3f}}<extra></extra>"
        ))

    auc_title = f"{title} | Macro AUC: {macro_auc:.4f}" if macro_auc is not None else title
    fig.update_layout(
        title=auc_title,
        xaxis_title="False Positive Rate (1 - Specificity)",
        yaxis_title="True Positive Rate (Sensitivity / Recall)",
        xaxis=dict(range=[-0.02, 1.02]),
        yaxis=dict(range=[-0.02, 1.05]),
    )
    return style_plotly_fig(fig, height=480)


# ─── 2. Learning Curve (Train vs Validation CV) ───────────────────

def plot_learning_curve(lc_data, title="Learning Curve (Training vs Validation Score)"):
    """
    Plot cross-validation learning curve to diagnose overfitting vs underfitting.
    """
    if not lc_data:
        return go.Figure()

    train_sizes = lc_data["train_sizes"]
    train_mean = np.array(lc_data["train_mean"])
    train_std = np.array(lc_data["train_std"])
    test_mean = np.array(lc_data["test_mean"])
    test_std = np.array(lc_data["test_std"])

    fig = go.Figure()

    # Training score band
    fig.add_trace(go.Scatter(
        x=train_sizes + train_sizes[::-1],
        y=(train_mean + train_std).tolist() + (train_mean - train_std)[::-1].tolist(),
        fill="toself",
        fillcolor="rgba(0,180,216,0.15)",
        line=dict(color="rgba(255,255,255,0)"),
        showlegend=False,
        name="Train Std Dev"
    ))

    # Cross-validation score band
    fig.add_trace(go.Scatter(
        x=train_sizes + train_sizes[::-1],
        y=(test_mean + test_std).tolist() + (test_mean - test_std)[::-1].tolist(),
        fill="toself",
        fillcolor="rgba(16,185,129,0.15)",
        line=dict(color="rgba(255,255,255,0)"),
        showlegend=False,
        name="Validation Std Dev"
    ))

    # Training Mean Line
    fig.add_trace(go.Scatter(
        x=train_sizes, y=train_mean,
        mode="lines+markers",
        line=dict(color="#00B4D8", width=2.5),
        marker=dict(size=7),
        name="Training Score",
        hovertemplate="Sampel: %{x}<br>Train F1-Macro: %{y:.4f}<extra></extra>"
    ))

    # Validation Mean Line
    fig.add_trace(go.Scatter(
        x=train_sizes, y=test_mean,
        mode="lines+markers",
        line=dict(color="#10B981", width=2.5),
        marker=dict(size=7),
        name="Cross-Validation Score (5-Fold)",
        hovertemplate="Sampel: %{x}<br>Val F1-Macro: %{y:.4f}<extra></extra>"
    ))

    fig.update_layout(
        title=title,
        xaxis_title="Ukuran Data Latih (Jumlah Sampel)",
        yaxis_title="Skor F1-Macro",
        yaxis=dict(range=[0.5, 1.02]),
    )
    return style_plotly_fig(fig, height=450)


# ─── 3. Feature Importance with % Contribution ────────────────────

def plot_feature_importance(df_or_importances, feature_names=None, title="Feature Importance (% Kontribusi)"):
    """
    Horizontal bar chart of feature importances annotated with percentage contribution.
    Accepts DataFrame with ['Fitur', 'Importance', 'Kontribusi_Pct'] or raw lists.
    """
    if isinstance(df_or_importances, pd.DataFrame):
        df = df_or_importances.copy()
        if "Fitur" not in df.columns:
            df.rename(columns={df.columns[0]: "Fitur", df.columns[1]: "Importance"}, inplace=True)
        if "Kontribusi_Pct" not in df.columns:
            df["Kontribusi_Pct"] = (df["Importance"] / df["Importance"].sum() * 100).round(2)
    else:
        df = pd.DataFrame({
            "Fitur": feature_names,
            "Importance": df_or_importances,
            "Kontribusi_Pct": (np.array(df_or_importances) / np.sum(df_or_importances) * 100).round(2),
        })

    df = df.sort_values("Importance", ascending=True)

    fig = px.bar(
        df,
        x="Importance",
        y="Fitur",
        orientation="h",
        title=title,
        color="Importance",
        color_continuous_scale=["#023E8A", "#0077B6", "#00B4D8", "#48CAE4"],
        text="Kontribusi_Pct"
    )

    fig.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside",
        textfont=dict(color="#e2e8f0", size=12),
        marker_line_width=0,
        hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<br>Kontribusi: %{text:.2f}%<extra></extra>"
    )
    fig.update_layout(
        coloraxis_showscale=False,
        xaxis_title="Gini Impurity Importance",
        yaxis_title="Parameter Darah",
    )
    return style_plotly_fig(fig, height=max(320, len(df) * 55))


# ─── 4. Subgroup Evaluation (Pria vs Wanita Fairness) ─────────────

def plot_subgroup_evaluation(subgroup_df, title="Evaluasi Subkelompok Berdasarkan Gender"):
    """
    Grouped bar chart comparing Akurasi (%) and F1-Macro (%) between Pria and Wanita.
    """
    if subgroup_df is None or len(subgroup_df) == 0:
        return go.Figure()

    df = pd.DataFrame(subgroup_df)
    
    # Check column names
    col_name = "Subkelompok" if "Subkelompok" in df.columns else df.columns[0]
    
    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=df[col_name],
        y=(df["Akurasi"] * 100).round(2),
        name="Akurasi (%)",
        marker_color="#00B4D8",
        text=(df["Akurasi"] * 100).round(2),
        texttemplate="%{text:.1f}%",
        textposition="outside",
    ))

    fig.add_trace(go.Bar(
        x=df[col_name],
        y=(df["F1_Macro"] * 100).round(2),
        name="F1-Macro (%)",
        marker_color="#10B981",
        text=(df["F1_Macro"] * 100).round(2),
        texttemplate="%{text:.1f}%",
        textposition="outside",
    ))

    if "G_Mean" in df.columns:
        fig.add_trace(go.Bar(
            x=df[col_name],
            y=(df["G_Mean"] * 100).round(2),
            name="G-Mean (%)",
            marker_color="#8B5CF6",
            text=(df["G_Mean"] * 100).round(2),
            texttemplate="%{text:.1f}%",
            textposition="outside",
        ))

    fig.update_layout(
        barmode="group",
        title=title,
        xaxis_title="Subkelompok Pasien",
        yaxis_title="Performa Model (%)",
        yaxis=dict(range=[0, 115]),
    )
    return style_plotly_fig(fig, height=450)


plot_subgroup_comparison = plot_subgroup_evaluation


# ─── 5. Confusion Matrix ──────────────────────────────────────────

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
        colorbar=dict(title="Jumlah"),
    ))
    fig.update_layout(
        title="Confusion Matrix (Tingkat Klasifikasi)",
        xaxis_title="Prediksi Model (Predicted)",
        yaxis_title="Kondisi Sebenarnya (Actual)",
        xaxis=dict(tickmode="array", tickvals=list(range(len(class_names))), ticktext=class_names),
        yaxis=dict(tickmode="array", tickvals=list(range(len(class_names))), ticktext=class_names, autorange="reversed"),
    )
    return style_plotly_fig(fig, height=480)


# ─── 6. Class Distribution ────────────────────────────────────────

def plot_class_distribution(y, title="Distribusi Kelas Target"):
    """Bar chart of class counts with customized clinical palette."""
    counts = pd.Series(y).value_counts().sort_index()
    fig = px.bar(
        x=counts.index.astype(str), y=counts.values,
        labels={"x": "Kategori Diagnosis", "y": "Jumlah Pasien"},
        title=title,
        color=counts.index.astype(str),
        color_discrete_map=CLASS_COLOR_MAP,
    )
    fig.update_traces(
        marker_line_width=0,
        opacity=0.9,
        texttemplate="%{y:,} pasien",
        textposition="outside",
    )
    fig.update_layout(showlegend=False, yaxis=dict(range=[0, max(counts.values) * 1.15]))
    return style_plotly_fig(fig)


# ─── 7. Feature Correlation Heatmap ───────────────────────────────

def plot_correlation_heatmap(df, title="Korelasi Antar Parameter Laboratorium"):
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
        textfont={"size": 12},
        zmin=-1, zmax=1,
        colorbar=dict(title="Pearson r"),
    ))
    fig.update_layout(title=title)
    return style_plotly_fig(fig, height=500)


# ─── 8. Erythrocyte Indices Spider/Radar Chart ────────────────────

def plot_erythrocyte_indices_radar(patient_data, title="Profil Indeks Eritrosit (MCH, MCHC, MCV)"):
    """
    Radar chart comparing a patient's erythrocyte indices against normal reference ranges:
    - MCH: 27.0 - 33.0 pg
    - MCHC: 32.0 - 36.0 g/dL
    - MCV: 80.0 - 100.0 fL
    """
    categories = ["MCH (pg)", "MCHC (g/dL)", "MCV (fL)"]

    # Normal bounds
    min_normals = [27.0, 32.0, 80.0]
    max_normals = [33.0, 36.0, 100.0]
    patient_vals = [
        float(patient_data.get("MCH", 29.0)),
        float(patient_data.get("MCHC", 33.0)),
        float(patient_data.get("MCV", 90.0)),
    ]

    # Close the radar loop
    cat_loop = categories + [categories[0]]
    min_loop = min_normals + [min_normals[0]]
    max_loop = max_normals + [max_normals[0]]
    pat_loop = patient_vals + [patient_vals[0]]

    fig = go.Figure()

    # Normal Range Upper Bound (Filled)
    fig.add_trace(go.Scatterpolar(
        r=max_loop,
        theta=cat_loop,
        fill="toself",
        fillcolor="rgba(16,185,129,0.12)",
        line=dict(color="rgba(16,185,129,0.4)", dash="dot"),
        name="Rentang Normal Atas",
        hoverinfo="none"
    ))

    # Normal Range Lower Bound
    fig.add_trace(go.Scatterpolar(
        r=min_loop,
        theta=cat_loop,
        line=dict(color="rgba(16,185,129,0.4)", dash="dot"),
        name="Rentang Normal Bawah",
        hoverinfo="none"
    ))

    # Patient Values
    fig.add_trace(go.Scatterpolar(
        r=pat_loop,
        theta=cat_loop,
        fill="toself",
        fillcolor="rgba(0,180,216,0.3)",
        line=dict(color="#00B4D8", width=3),
        marker=dict(size=8, color="#00B4D8"),
        name="Hasil Pasien",
        hovertemplate="%{theta}: <b>%{r:.1f}</b><extra></extra>"
    ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, gridcolor="rgba(148,163,184,0.15)"),
            angularaxis=dict(gridcolor="rgba(148,163,184,0.15)"),
            bgcolor="rgba(0,0,0,0)"
        ),
        title=title,
    )
    return style_plotly_fig(fig, height=450)


plot_radar_erythrocyte = plot_erythrocyte_indices_radar


# ─── 9. Grid Search 2D Heatmap ────────────────────────────────────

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
            colorbar=dict(title="F1-Macro"),
        ))
        fig.update_layout(
            title=f"Optimasi Hyperparameter: {param_x} vs {param_y}",
            xaxis_title=param_x,
            yaxis_title=param_y,
        )
    else:
        fig = px.bar(
            cv_results_df.sort_values(score_col, ascending=False).head(20),
            x=param_x, y=score_col,
            title=f"Skor Cross-Validation berdasarkan {param_x}",
            color=score_col,
            color_continuous_scale=["#023E8A", "#0077B6", "#00B4D8"],
        )
        fig.update_layout(coloraxis_showscale=False)
    return style_plotly_fig(fig, height=480)


# ─── 10. Probability Distribution ─────────────────────────────────

def plot_probability_distribution(probas, class_names):
    """Bar chart of prediction probabilities with clinical colors."""
    class_names = [str(c) for c in class_names]
    bar_colors = [CLASS_COLOR_MAP.get(c, "#00B4D8") for c in class_names]

    fig = px.bar(
        x=class_names, y=probas,
        labels={"x": "Kategori Prediksi", "y": "Probabilitas Keyakinan"},
        title="Tingkat Keyakinan Prediksi Model (Probabilitas)",
        color=class_names,
        color_discrete_map=CLASS_COLOR_MAP,
    )
    fig.update_traces(
        texttemplate="%{y:.1%}",
        textposition="outside",
        marker_line_width=0,
        opacity=0.9,
    )
    fig.update_layout(showlegend=False, yaxis_range=[0, 1.15])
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


# ─── Metric Comparison Plots ─────────────────────────────────────

def plot_metrics_comparison(df, metric_col, title="Model Performance Comparison"):
    """
    Bar chart comparing models by a specific metric (e.g. accuracy, f1).
    """
    df_plot = df.copy()
    if metric_col not in df_plot.columns:
        return go.Figure()
    
    df_plot = df_plot.sort_values(metric_col, ascending=False)
    fig = px.bar(
        df_plot,
        x="algorithm",
        y=metric_col,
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
    fig.update_layout(
        showlegend=False,
        xaxis_title="Algoritma / Model",
        yaxis_title=metric_col.replace("_", " ").title(),
        yaxis=dict(range=[0, min(1.15, max(df_plot[metric_col].max() * 1.18, 1.0)) if not df_plot[metric_col].isna().all() else 1.0]),
    )
    return style_plotly_fig(fig, height=400)


# ─── Backward-compatible Aliases ─────────────────────────────────
plot_roc_multiclass_curve = plot_multiclass_roc_curve
plot_feature_importance_with_percentages = plot_feature_importance
plot_subgroup_comparison = plot_subgroup_evaluation


