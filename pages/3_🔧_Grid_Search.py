"""
Page 3 — Grid Search Optimization
Run GridSearchCV to find optimal hyperparameters for each classifier.
"""

import streamlit as st
import pandas as pd
import numpy as np
import os, sys, json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils import (inject_custom_css, page_header, display_metrics_row,
                   style_plotly_fig, COLORS, plot_cv_results_heatmap,
                   plot_confusion_matrix, plot_multiclass_roc_curve,
                   plot_feature_importance)
from database import init_db, save_grid_search_run
from models import (CLASSIFIERS, PARAM_GRIDS, SCORING_OPTIONS,
                    prepare_data, run_grid_search, get_param_grid_options,
                    compute_gmean, compute_roc_multiclass)
from seed_data import OUTPUT_FILE, generate_dataset, get_cached_dataset
from auth import check_admin, show_sidebar_user_info
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Grid Search — HemoClassifier", page_icon="🔧", layout="wide")
init_db()
inject_custom_css()

# ─── Auth Gate (Admin Only) ───────────────────────────────────────
check_admin()
show_sidebar_user_info()

page_header("🔧 Grid Search Optimization", "Find optimal hyperparameters with exhaustive cross-validated search")

# ─── Load Data ────────────────────────────────────────────────────

def load_data():
    if "dataset" in st.session_state:
        return st.session_state["dataset"]
    return get_cached_dataset()

df = load_data()
target_col = st.session_state.get("target_col", "classification")
if target_col not in df.columns:
    target_col = df.columns[-1]

# ─── Sidebar: Algorithm Selection ─────────────────────────────────

st.sidebar.markdown("### 🔧 Grid Search Configuration")

algorithm = st.sidebar.selectbox(
    "Select Algorithm",
    list(CLASSIFIERS.keys()),
    help="Choose which classifier to optimize."
)

cv_folds = st.sidebar.slider("CV Folds", 2, 10, 5, help="Number of cross-validation folds.")
scoring = st.sidebar.selectbox("Scoring Metric", SCORING_OPTIONS, help="Metric to optimize.")
test_size = st.sidebar.slider("Test Set Size", 0.1, 0.5, 0.2, 0.05)

# ─── Parameter Grid Editor ────────────────────────────────────────

st.markdown("### ⚙️ Hyperparameter Grid")
st.markdown(f"Configure the search space for **{algorithm}**:")

default_grid = get_param_grid_options(algorithm)

# Build editable grid
param_grid = {}
grid_cols = st.columns(2)

for i, (param_name, param_values) in enumerate(default_grid.items()):
    clean_name = param_name.replace("classifier__", "")
    with grid_cols[i % 2]:
        with st.expander(f"📌 {clean_name}", expanded=True):
            # Display and allow editing of values
            if all(isinstance(v, (int, float)) for v in param_values if v is not None):
                # Numeric params
                none_included = None in param_values
                numeric_vals = [v for v in param_values if v is not None]

                st.markdown(f"**Default**: `{param_values}`")
                selected = st.multiselect(
                    f"Values for {clean_name}",
                    options=param_values,
                    default=param_values,
                    key=f"grid_{param_name}",
                )
                param_grid[param_name] = selected
            else:
                # Categorical params
                st.markdown(f"**Default**: `{param_values}`")
                selected = st.multiselect(
                    f"Values for {clean_name}",
                    options=param_values,
                    default=param_values,
                    key=f"grid_{param_name}",
                )
                param_grid[param_name] = selected

# Calculate total combinations
total_combos = 1
for vals in param_grid.values():
    total_combos *= max(len(vals), 1)
total_fits = total_combos * cv_folds

st.markdown(f"""
<div class="glass-card" style="text-align:center;">
    <span style="font-size:1.3rem; color:#00B4D8; font-weight:700;">{total_combos}</span>
    <span style="color:#94a3b8;"> parameter combinations × </span>
    <span style="font-size:1.3rem; color:#00B4D8; font-weight:700;">{cv_folds}</span>
    <span style="color:#94a3b8;"> folds = </span>
    <span style="font-size:1.5rem; color:#48CAE4; font-weight:800;">{total_fits}</span>
    <span style="color:#94a3b8;"> total fits</span>
</div>
""", unsafe_allow_html=True)

st.markdown("")

# ─── Run Grid Search ──────────────────────────────────────────────

run_button = st.button("🔍 Run Grid Search", use_container_width=True, type="primary")

if run_button:
    # Validate grid
    valid = all(len(v) > 0 for v in param_grid.values())
    if not valid:
        st.error("All parameter fields must have at least one value selected.")
    else:
        (X_train, X_test,
         y_train, y_test,
         gender_train, gender_test,
         le, feature_names) = prepare_data(
            df, target_col, test_size=test_size, random_state=42
        )

        with st.spinner(f"🔧 Running Grid Search for {algorithm}... ({total_fits} fits)"):
            gs_results = run_grid_search(
                algorithm, X_train, y_train,
                X_test=X_test, y_test=y_test,
                param_grid=param_grid,
                cv_folds=cv_folds,
                scoring=scoring,
            )

        # Save to database
        cv_results_serializable = gs_results["cv_results_df"].to_dict(orient="records")
        # Convert numpy types for JSON serialization
        for record in cv_results_serializable:
            for k, v in record.items():
                if isinstance(v, (np.integer,)):
                    record[k] = int(v)
                elif isinstance(v, (np.floating,)):
                    record[k] = float(v)
                elif isinstance(v, np.ndarray):
                    record[k] = v.tolist()
                elif isinstance(v, np.bool_):
                    record[k] = bool(v)

        save_grid_search_run(
            algorithm=algorithm,
            param_grid={k.replace("classifier__", ""): v for k, v in param_grid.items()},
            best_params=gs_results["best_params"],
            best_score=float(gs_results["best_score"]),
            cv_results=cv_results_serializable,
            scoring_metric=scoring,
            cv_folds=cv_folds,
            total_fits=gs_results["total_fits"],
            search_time=gs_results["search_time"],
        )

        st.session_state["gs_results"] = gs_results
        st.session_state["gs_algorithm"] = algorithm
        st.session_state["gs_le"] = le
        st.session_state["gs_X_test"] = X_test
        st.session_state["gs_y_test"] = y_test
        st.session_state["gs_feature_names"] = feature_names


# ─── Display Results ──────────────────────────────────────────────

if "gs_results" in st.session_state:
    gs = st.session_state["gs_results"]
    algo = st.session_state["gs_algorithm"]

    st.markdown("---")
    st.markdown("### 🏆 Grid Search Results")

    # Best params & score
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Best Score", f"{gs['best_score']:.4f}")
    with col2:
        st.metric("Total Fits", gs["total_fits"])
    with col3:
        st.metric("Search Time", f"{gs['search_time']:.2f}s")

    # Best parameters card
    st.markdown("""
    <div class="glass-card">
        <h4 style="color:#00B4D8; margin-bottom:0.5rem;">🎯 Best Parameters</h4>
    </div>
    """, unsafe_allow_html=True)
    st.json(gs["best_params"])

    # ─── CV Results Visualization ─────────────────────────────────
    st.markdown("### 📊 Cross-Validation Results")

    cv_df = gs["cv_results_df"]

    tab_heatmap, tab_table, tab_chart = st.tabs(["🗺️ Heatmap", "📋 Results Table", "📈 Score Distribution"])

    with tab_heatmap:
        # Find parameter columns for the heatmap
        param_cols = [c for c in cv_df.columns
                      if not c.startswith("mean_") and not c.startswith("std_")
                      and not c.startswith("rank_") and not c.startswith("split")
                      and not c.startswith("param") and c not in ["params"]
                      and c in [p.replace("classifier__", "") for p in param_grid.keys()]]

        if len(param_cols) >= 2:
            p_x = st.selectbox("X-axis parameter", param_cols, index=0)
            p_y = st.selectbox("Y-axis parameter", [p for p in param_cols if p != p_x], index=0)
            fig_hm = plot_cv_results_heatmap(cv_df, p_x, p_y)
            st.plotly_chart(fig_hm, use_container_width=True)
        elif len(param_cols) == 1:
            fig_hm = plot_cv_results_heatmap(cv_df, param_cols[0], None)
            st.plotly_chart(fig_hm, use_container_width=True)
        else:
            st.info("Not enough parameter dimensions for a heatmap.")

    with tab_table:
        display_cols = ["rank_test_score", "mean_test_score", "std_test_score",
                        "mean_train_score", "std_train_score"] + param_cols
        available_cols = [c for c in display_cols if c in cv_df.columns]

        st.dataframe(
            cv_df[available_cols].sort_values("rank_test_score").style.format({
                "mean_test_score": "{:.4f}", "std_test_score": "{:.4f}",
                "mean_train_score": "{:.4f}", "std_train_score": "{:.4f}",
            }).background_gradient(
                subset=["mean_test_score"], cmap="YlGnBu"
            ),
            use_container_width=True,
            height=400,
        )

    with tab_chart:
        # Top N configurations
        top_n = st.slider("Show top N", 5, min(30, len(cv_df)), min(15, len(cv_df)))
        top_df = cv_df.nsmallest(top_n, "rank_test_score")

        fig_bar = px.bar(
            top_df.reset_index(drop=True),
            x=top_df.index, y="mean_test_score",
            error_y="std_test_score",
            title=f"Top {top_n} Configurations",
            labels={"x": "Configuration Rank", "mean_test_score": "Mean Test Score"},
            color="mean_test_score",
            color_continuous_scale=["#023E8A", "#0077B6", "#00B4D8", "#48CAE4"],
        )
        fig_bar.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_plotly_fig(fig_bar), use_container_width=True)

    # ─── Evaluate Best Model on Test Set ──────────────────────────
    st.markdown("---")
    st.markdown("### 🧪 Best Model — Test Set Evaluation")

    if "gs_X_test" in st.session_state:
        best_estimator = gs["best_estimator"]
        X_test = st.session_state["gs_X_test"]
        y_test = st.session_state["gs_y_test"]
        le = st.session_state["gs_le"]

        y_pred = best_estimator.predict(X_test)
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        gmean = compute_gmean(y_test, y_pred)

        # Overfitting Gap Analysis
        if "gap_analysis" in gs:
            gap_info = gs["gap_analysis"]
            gap_val = gap_info.get("gap", 0)
            if gap_val <= 0.05:
                st.success(f"🟢 **Analisis Overfitting**: Gap Train-CV sangat rendah (**{gap_val:.4f}**). Model memiliki generalisasi optimal.")
            elif gap_val <= 0.10:
                st.warning(f"🟡 **Analisis Overfitting**: Gap Train-CV sedang (**{gap_val:.4f}**). Model cukup baik namun perlu dipantau pada validasi eksternal.")
            else:
                st.error(f"🔴 **Analisis Overfitting**: Gap Train-CV tinggi (**{gap_val:.4f}**). Model berpotensi overfit pada data latih.")

        display_metrics_row({
            "Accuracy": acc, "Precision": prec,
            "Recall": rec, "F1 Score": f1,
            "G-Mean": gmean,
        })

        eval_col1, eval_col2 = st.columns(2)
        with eval_col1:
            cm = confusion_matrix(y_test, y_pred)
            fig_cm = plot_confusion_matrix(cm, [str(c) for c in le.classes_])
            st.plotly_chart(fig_cm, use_container_width=True)

        with eval_col2:
            roc_data, macro_auc = compute_roc_multiclass(best_estimator, X_test, y_test, [str(c) for c in le.classes_])
            if roc_data:
                fig_roc = plot_multiclass_roc_curve(roc_data, macro_auc)
                st.plotly_chart(fig_roc, use_container_width=True)

        # Feature Importance with percentages if supported
        classifier_step = best_estimator.named_steps.get("classifier", best_estimator)
        if hasattr(classifier_step, "feature_importances_"):
            st.markdown("#### 🔍 Kontribusi Fitur Model Hasil Optimasi")
            feat_names = st.session_state.get("gs_feature_names", [f"Feature {i}" for i in range(X_test.shape[1])])
            fig_imp = plot_feature_importance(classifier_step.feature_importances_, feat_names)
            st.plotly_chart(fig_imp, use_container_width=True)

        # Save best model in session
        st.session_state["best_model"] = best_estimator
        st.session_state["best_model_name"] = f"{algo} (Grid Search)"
        st.session_state["label_encoder"] = le
        st.session_state["feature_names"] = st.session_state.get("gs_feature_names", [])

        st.success(f"✅ Best model saved: **{algo}** — Test F1-Macro: **{f1:.4f}** (Accuracy: **{acc:.4f}**, G-Mean: **{gmean:.4f}**)")

else:
    st.markdown("""
    <div class="glass-card" style="text-align:center; padding:3rem;">
        <span style="font-size:4rem;">🔧</span>
        <h3 style="color:#94a3b8; margin-top:1rem;">Ready to Optimize</h3>
        <p style="color:#64748b;">Configure your parameter grid above and click <strong>Run Grid Search</strong></p>
    </div>
    """, unsafe_allow_html=True)
