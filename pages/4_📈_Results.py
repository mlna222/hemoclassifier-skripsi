"""
Page 4 — Results Dashboard
Historical view of all training runs and grid search optimizations stored in SQLite.
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import os, sys
import plotly.express as px
import plotly.graph_objects as go

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils import (inject_custom_css, page_header, style_plotly_fig,
                   COLORS, plot_metrics_comparison, plot_subgroup_comparison)
from database import init_db, get_all_training_runs, get_all_grid_search_runs, clear_all_runs
from auth import check_auth, show_sidebar_user_info

st.set_page_config(page_title="Results — HemoClassifier", page_icon="📈", layout="wide")
init_db()
inject_custom_css()

# ─── Auth Gate ────────────────────────────────────────────────────
check_auth()
show_sidebar_user_info()

page_header("📈 Results Dashboard", "Review historical training, G-Mean, fairness subgroup analyses, and grid search optimizations from SQLite")

# ─── Load Data from SQLite ────────────────────────────────────────

training_runs = get_all_training_runs()
gs_runs = get_all_grid_search_runs()

# ─── Quick Stats ──────────────────────────────────────────────────

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Training Runs", len(training_runs))
col2.metric("Grid Search Runs", len(gs_runs))

if training_runs:
    best_f1 = max(r.get("f1", 0) or 0 for r in training_runs)
    best_algo = next((r["algorithm"] for r in training_runs if (r.get("f1", 0) or 0) == best_f1), "N/A")
    col3.metric("Best F1-Macro", f"{best_f1:.4f}")
    col4.metric("Best Model", best_algo)
else:
    col3.metric("Best F1-Macro", "—")
    col4.metric("Best Model", "—")

st.markdown("---")

# ─── Tabs ─────────────────────────────────────────────────────────

tab_training, tab_gs, tab_timeline = st.tabs(
    ["🤖 Training Runs", "🔧 Grid Search Runs", "📅 Timeline"]
)

# ─── Training Runs ────────────────────────────────────────────────

with tab_training:
    if training_runs:
        runs_df = pd.DataFrame(training_runs)

        # Display columns
        display_cols = ["id", "algorithm", "accuracy", "precision_score", "recall", "f1",
                        "gmean", "roc_auc", "test_size", "created_at"]
        available = [c for c in display_cols if c in runs_df.columns]

        st.markdown("#### All Training Runs")
        st.dataframe(
            runs_df[available].style.format({
                "accuracy": "{:.4f}", "precision_score": "{:.4f}",
                "recall": "{:.4f}", "f1": "{:.4f}",
                "gmean": "{:.4f}", "roc_auc": "{:.4f}",
            }, na_rep="—").background_gradient(
                subset=["accuracy", "f1"] if "f1" in runs_df.columns else ["accuracy"], cmap="YlGnBu"
            ),
            use_container_width=True,
            height=320,
        )

        # ─── Comparison Charts ────────────────────────────────────
        st.markdown("#### 📊 Model Performance Comparison")

        # Group by algorithm, take best of each
        best_per_algo = runs_df.loc[runs_df.groupby("algorithm")["accuracy"].idxmax()]

        col_a, col_b = st.columns(2)

        with col_a:
            fig_acc = plot_metrics_comparison(best_per_algo, "accuracy", "Best Accuracy by Model")
            st.plotly_chart(fig_acc, use_container_width=True)

        with col_b:
            fig_f1 = plot_metrics_comparison(best_per_algo, "f1", "Best F1 Score by Model")
            st.plotly_chart(fig_f1, use_container_width=True)

        # Radar chart
        st.markdown("#### 🕸️ Multi-Metric Radar (Accuracy, Precision, Recall, F1, G-Mean)")
        metrics_for_radar = ["accuracy", "precision_score", "recall", "f1", "gmean"]
        avail_metrics = [m for m in metrics_for_radar if m in best_per_algo.columns]

        if avail_metrics:
            fig_radar = go.Figure()
            for i, (_, row) in enumerate(best_per_algo.iterrows()):
                values = [row[m] if pd.notna(row[m]) else 0 for m in avail_metrics]
                values.append(values[0])  # Close the polygon
                fig_radar.add_trace(go.Scatterpolar(
                    r=values,
                    theta=[m.replace("_score", "").replace("_", " ").title() for m in avail_metrics] + [avail_metrics[0].replace("_score", "").replace("_", " ").title()],
                    fill="toself",
                    name=row["algorithm"],
                    line_color=COLORS[i % len(COLORS)],
                    opacity=0.7,
                ))

            fig_radar.update_layout(
                polar=dict(
                    radialaxis=dict(visible=True, range=[0, 1],
                                    gridcolor="rgba(148,163,184,0.1)"),
                    bgcolor="rgba(0,0,0,0)",
                    angularaxis=dict(gridcolor="rgba(148,163,184,0.1)"),
                ),
                title="Model Performance Radar",
                showlegend=True,
            )
            st.plotly_chart(style_plotly_fig(fig_radar, 450), use_container_width=True)

        # ─── Detailed Run Inspector ──────────────────────────────
        st.markdown("#### 🔍 Historical Run Deep Dive & Fairness Subgroup Review")
        selected_run_id = st.selectbox(
            "Select Run ID to Inspect:",
            options=runs_df["id"].tolist(),
            format_func=lambda x: f"Run #{x} - {runs_df.loc[runs_df['id'] == x, 'algorithm'].values[0]} ({runs_df.loc[runs_df['id'] == x, 'created_at'].values[0]})"
        )
        
        if selected_run_id:
            sel_run = runs_df[runs_df["id"] == selected_run_id].iloc[0]
            with st.expander(f"Detailed Analysis for Run #{selected_run_id}", expanded=True):
                sub_c1, sub_c2 = st.columns(2)
                with sub_c1:
                    st.markdown("**Hyperparameters:**")
                    try:
                        params_obj = json.loads(sel_run["params"]) if isinstance(sel_run["params"], str) else sel_run["params"]
                        st.json(params_obj)
                    except Exception:
                        st.write(sel_run.get("params", "N/A"))
                
                with sub_c2:
                    st.markdown("**Classification Report:**")
                    st.code(sel_run.get("classification_report", "N/A"), language="text")
                
                # Check subgroup metrics
                if "subgroup_metrics" in sel_run and pd.notna(sel_run["subgroup_metrics"]):
                    try:
                        sg_data = json.loads(sel_run["subgroup_metrics"]) if isinstance(sel_run["subgroup_metrics"], str) else sel_run["subgroup_metrics"]
                        if sg_data and isinstance(sg_data, list):
                            st.markdown("##### 👥 Subgroup Fairness Metrics")
                            sg_df = pd.DataFrame(sg_data)
                            st.dataframe(sg_df, use_container_width=True)
                            fig_sg = plot_subgroup_comparison(sg_df)
                            st.plotly_chart(fig_sg, use_container_width=True)
                    except Exception:
                        pass

    else:
        st.markdown("""
        <div class="glass-card" style="text-align:center; padding:3rem;">
            <span style="font-size:3rem;">🤖</span>
            <h3 style="color:#94a3b8; margin-top:1rem;">No Training Runs Yet</h3>
            <p style="color:#64748b;">Train models on the <strong>Model Training</strong> page to see results here.</p>
        </div>
        """, unsafe_allow_html=True)

# ─── Grid Search Runs ─────────────────────────────────────────────

with tab_gs:
    if gs_runs:
        st.markdown("#### Grid Search History")

        for run in gs_runs:
            with st.expander(
                f"🔧 {run['algorithm']} — Best Score: {run['best_score']:.4f} — ({run['created_at']})",
                expanded=False
            ):
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Best Score", f"{run['best_score']:.4f}")
                col2.metric("CV Folds", run.get("cv_folds", "N/A"))
                col3.metric("Total Fits", run.get("total_fits", "N/A"))
                col4.metric("Search Time", f"{run.get('search_time', 0):.2f}s")

                # Best params
                st.markdown("**Best Parameters:**")
                try:
                    best_p = json.loads(run["best_params"]) if isinstance(run["best_params"], str) else run["best_params"]
                    st.json(best_p)
                except Exception:
                    st.code(str(run["best_params"]))

                # Parameter grid used
                st.markdown("**📋 Parameter Grid Used:**")
                try:
                    pg = json.loads(run["param_grid"]) if isinstance(run["param_grid"], str) else run["param_grid"]
                    st.json(pg)
                except Exception:
                    st.code(str(run["param_grid"]))

        # Summary comparison
        st.markdown("#### 🏆 Best Grid Search Score by Algorithm")
        gs_df = pd.DataFrame(gs_runs)
        best_gs = gs_df.loc[gs_df.groupby("algorithm")["best_score"].idxmax()]

        fig_gs = px.bar(
            best_gs, x="algorithm", y="best_score",
            title="Best Grid Search Score per Algorithm",
            color="algorithm",
            color_discrete_sequence=COLORS,
            text="best_score",
        )
        fig_gs.update_traces(texttemplate="%{text:.4f}", textposition="outside",
                             marker_line_width=0, opacity=0.9)
        fig_gs.update_layout(showlegend=False, xaxis_title="Algorithm", yaxis_title="Best CV Score")
        st.plotly_chart(style_plotly_fig(fig_gs), use_container_width=True)

    else:
        st.markdown("""
        <div class="glass-card" style="text-align:center; padding:3rem;">
            <span style="font-size:3rem;">🔧</span>
            <h3 style="color:#94a3b8; margin-top:1rem;">No Grid Search Runs Yet</h3>
            <p style="color:#64748b;">Run a grid search on the <strong>Grid Search</strong> page to see results here.</p>
        </div>
        """, unsafe_allow_html=True)

# ─── Timeline ─────────────────────────────────────────────────────

with tab_timeline:
    events = []
    for r in training_runs:
        events.append({
            "Type": "Training",
            "Algorithm": r["algorithm"],
            "Score": r.get("accuracy", 0),
            "Timestamp": r["created_at"],
        })
    for r in gs_runs:
        events.append({
            "Type": "Grid Search",
            "Algorithm": r["algorithm"],
            "Score": r.get("best_score", 0),
            "Timestamp": r["created_at"],
        })

    if events:
        events_df = pd.DataFrame(events)
        events_df["Timestamp"] = pd.to_datetime(events_df["Timestamp"])
        events_df = events_df.sort_values("Timestamp", ascending=False)

        fig_timeline = px.scatter(
            events_df, x="Timestamp", y="Score",
            color="Algorithm", symbol="Type",
            size=[12] * len(events_df),
            title="Experiment Timeline",
            color_discrete_sequence=COLORS,
            hover_data=["Type", "Algorithm", "Score"],
        )
        fig_timeline.update_traces(marker=dict(line=dict(width=1, color="#0a0e17")))
        st.plotly_chart(style_plotly_fig(fig_timeline, 450), use_container_width=True)

        st.dataframe(events_df, use_container_width=True, hide_index=True)
    else:
        st.info("No experiments recorded yet. Train models or run grid searches to populate the timeline.")

# ─── Clear History ────────────────────────────────────────────────

st.markdown("---")
with st.expander("⚠️ Danger Zone"):
    st.warning("This will permanently delete all training and grid search history from the database.")
    if st.button("🗑️ Clear All History", type="secondary"):
        clear_all_runs()
        st.success("History cleared. Refresh the page to see changes.")
        st.rerun()
