"""
Page 1 — Data Explorer
Upload CSV datasets, explore statistics, and visualize hemoglobin data.
"""

import streamlit as st
import pandas as pd
import numpy as np
import os, sys
import plotly.express as px

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils import inject_custom_css, page_header, style_plotly_fig, COLORS, plot_class_distribution, plot_correlation_heatmap
from database import init_db, save_dataset_info
from seed_data import generate_dataset, OUTPUT_FILE, get_cached_dataset
from models import auto_impute_erythrocyte_indices
from auth import check_admin, show_sidebar_user_info

st.set_page_config(page_title="Data Explorer — HemoClassifier", page_icon="📊", layout="wide")
init_db()
inject_custom_css()

# ─── Auth Gate (Admin Only) ───────────────────────────────────────
check_admin()
show_sidebar_user_info()

page_header("📊 Data Explorer & Analytics", "Exploratory data analysis, distributions, and feature correlations")

# ─── Data Loading ─────────────────────────────────────────────────

data_source = st.sidebar.radio(
    "📂 Data Source",
    ["Dataset Skripsi (8.544 CBC)", "Upload CSV"],
    help="Gunakan dataset CBC asli dari skripsi atau upload file CSV lain."
)

df = None

if data_source == "Dataset Skripsi (8.544 CBC)":
    df = get_cached_dataset()
    st.sidebar.success(f"Loaded skripsi dataset: {len(df):,} rows")
else:
    uploaded = st.sidebar.file_uploader("Upload CSV", type=["csv"])
    if uploaded:
        df = pd.read_csv(uploaded)
        st.sidebar.success(f"Loaded: {len(df)} rows × {len(df.columns)} cols")

if df is not None:
    # Auto-impute missing erythrocyte index columns
    orig_cols = set(df.columns)
    df = auto_impute_erythrocyte_indices(df)
    new_cols = set(df.columns) - orig_cols
    if new_cols:
        st.sidebar.info(f"⚡ Kolom dihitung otomatis: {', '.join(new_cols)}")
        st.toast(f"⚡ Kolom {', '.join(new_cols)} berhasil dihitung otomatis menggunakan rumus hematologi!", icon="🩺")

    # Store in session state for other pages
    st.session_state["dataset"] = df

    # Auto-detect target column
    target_candidates = [c for c in df.columns if c.lower() in ["classification", "class", "target", "label", "diagnosis"]]
    if target_candidates:
        default_target = target_candidates[0]
    else:
        default_target = df.columns[-1]

    target_col = st.sidebar.selectbox(
        "🎯 Target Column",
        df.columns.tolist(),
        index=df.columns.tolist().index(default_target),
    )
    st.session_state["target_col"] = target_col

    # Save dataset info to DB
    class_dist = df[target_col].value_counts().to_dict()
    feature_names = [c for c in df.columns if c != target_col]
    save_dataset_info(
        name=data_source, num_rows=len(df), num_cols=len(df.columns),
        feature_names=feature_names, target_name=target_col,
        class_dist={str(k): int(v) for k, v in class_dist.items()}
    )

    # ─── Overview Metrics ─────────────────────────────────────────
    st.markdown("### 📋 Dataset Overview")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Features", len(df.columns) - 1)
    c3.metric("Classes", df[target_col].nunique())
    c4.metric("Missing Values", df.isnull().sum().sum())
    c5.metric("Duplicates", df.duplicated().sum())

    # ─── Tabs ─────────────────────────────────────────────────────
    tab_preview, tab_stats, tab_dist, tab_corr, tab_features = st.tabs(
        ["📄 Preview", "📊 Statistics", "📊 Class Distribution", "🔗 Correlations", "📈 Feature Analysis"]
    )

    with tab_preview:
        st.dataframe(df, use_container_width=True, height=400)

        # Data types
        with st.expander("🔍 Column Data Types"):
            dtype_df = pd.DataFrame({
                "Column": df.columns,
                "Type": df.dtypes.astype(str).values,
                "Non-Null": df.count().values,
                "Null %": (df.isnull().mean() * 100).round(2).values,
                "Unique": df.nunique().values,
            })
            st.dataframe(dtype_df, use_container_width=True, hide_index=True)

    with tab_stats:
        st.markdown("#### Descriptive Statistics")
        st.dataframe(df.describe().round(3), use_container_width=True)

        with st.expander("📊 Per-class Statistics"):
            for cls in df[target_col].unique():
                st.markdown(f"**{cls}**")
                st.dataframe(
                    df[df[target_col] == cls].describe().round(3),
                    use_container_width=True
                )

    with tab_dist:
        st.plotly_chart(
            plot_class_distribution(df[target_col], "Hemoglobin Classification Distribution"),
            use_container_width=True,
        )

        # Pie chart
        counts = df[target_col].value_counts()
        fig_pie = px.pie(
            values=counts.values, names=counts.index.astype(str),
            title="Class Proportion",
            color_discrete_sequence=COLORS,
            hole=0.4,
        )
        fig_pie.update_traces(textposition="inside", textinfo="percent+label",
                              textfont_size=13)
        st.plotly_chart(style_plotly_fig(fig_pie, 420), use_container_width=True)

    with tab_corr:
        st.plotly_chart(
            plot_correlation_heatmap(df, "Feature Correlation Heatmap"),
            use_container_width=True,
        )

    with tab_features:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            selected_feature = st.selectbox("Select feature", numeric_cols)

            col_a, col_b = st.columns(2)

            with col_a:
                # Histogram by class
                fig_hist = px.histogram(
                    df, x=selected_feature, color=target_col,
                    title=f"{selected_feature} Distribution by Class",
                    color_discrete_sequence=COLORS,
                    barmode="overlay", opacity=0.7,
                    marginal="box",
                )
                st.plotly_chart(style_plotly_fig(fig_hist, 420), use_container_width=True)

            with col_b:
                # Box plot
                fig_box = px.box(
                    df, x=target_col, y=selected_feature,
                    title=f"{selected_feature} Box Plot",
                    color=target_col,
                    color_discrete_sequence=COLORS,
                )
                st.plotly_chart(style_plotly_fig(fig_box, 420), use_container_width=True)

            # Scatter matrix of top features
            if len(numeric_cols) >= 2:
                st.markdown("#### Feature Pair Plot")
                scatter_features = st.multiselect(
                    "Select features for scatter matrix",
                    numeric_cols,
                    default=numeric_cols[:4] if len(numeric_cols) >= 4 else numeric_cols,
                )
                if len(scatter_features) >= 2:
                    fig_scatter = px.scatter_matrix(
                        df, dimensions=scatter_features, color=target_col,
                        color_discrete_sequence=COLORS,
                        opacity=0.6,
                        title="Feature Scatter Matrix",
                    )
                    fig_scatter.update_traces(diagonal_visible=False, marker=dict(size=3))
                    st.plotly_chart(style_plotly_fig(fig_scatter, 700), use_container_width=True)

else:
    st.info("👈 Select a data source from the sidebar to get started.")
    st.markdown("""
    <div class="glass-card" style="text-align:center; padding:3rem;">
        <span style="font-size:4rem;">📂</span>
        <h3 style="color:#94a3b8; margin-top:1rem;">No Dataset Loaded</h3>
        <p style="color:#64748b;">Pilih <strong>Dataset Skripsi (8.544 CBC)</strong> atau upload file CSV.</p>
    </div>
    """, unsafe_allow_html=True)
