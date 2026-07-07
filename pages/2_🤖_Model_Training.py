"""
Page 2 — Model Training
Train classification models with default parameters and evaluate performance.
"""

import streamlit as st
import pandas as pd
import numpy as np
import os, sys, json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils import (inject_custom_css, page_header, display_metrics_row,
                   plot_confusion_matrix, plot_feature_importance, style_plotly_fig, COLORS)
from database import init_db, save_training_run
from models import CLASSIFIERS, DEFAULT_PARAMS, prepare_data, train_and_evaluate
from seed_data import OUTPUT_FILE, generate_dataset, get_cached_dataset
from auth import check_admin, show_sidebar_user_info

st.set_page_config(page_title="Model Training — HemoClassifier", page_icon="🤖", layout="wide")
init_db()
inject_custom_css()

# ─── Auth Gate (Admin Only) ───────────────────────────────────────
check_admin()
show_sidebar_user_info()

page_header("🤖 Model Training", "Train classifiers and evaluate performance metrics")

# ─── Load Data ────────────────────────────────────────────────────

def load_data():
    if "dataset" in st.session_state:
        return st.session_state["dataset"]
    return get_cached_dataset()

df = load_data()
target_col = st.session_state.get("target_col", "classification")

if target_col not in df.columns:
    target_col = df.columns[-1]

# ─── Sidebar Configuration ───────────────────────────────────────

st.sidebar.markdown("### ⚙️ Training Configuration")

selected_models = st.sidebar.multiselect(
    "Select Models",
    list(CLASSIFIERS.keys()),
    default=["Random Forest"],
    help="Choose one or more classifiers to train."
)

test_size = st.sidebar.slider("Test Set Size", 0.1, 0.5, 0.2, 0.05)
random_state = st.sidebar.number_input("Random Seed", 0, 999, 42)

# Show default params
with st.sidebar.expander("📋 Default Parameters"):
    for model in selected_models:
        st.markdown(f"**{model}**")
        st.json(DEFAULT_PARAMS.get(model, {}))

# ─── Training ────────────────────────────────────────────────────

if selected_models:
    train_button = st.button("🚀 Train Selected Models", use_container_width=True, type="primary")

    if train_button:
        # Prepare data
        X_train, X_test, y_train, y_test, le, feature_names = prepare_data(
            df, target_col, test_size=test_size, random_state=random_state
        )

        results = {}
        progress_bar = st.progress(0, text="Preparing...")

        for i, model_name in enumerate(selected_models):
            progress_bar.progress(
                (i) / len(selected_models),
                text=f"Training {model_name}..."
            )

            metrics, pipeline = train_and_evaluate(
                model_name, X_train, X_test, y_train, y_test, le
            )
            results[model_name] = {"metrics": metrics, "pipeline": pipeline}

            # Save to database
            save_training_run(
                algorithm=model_name,
                params=DEFAULT_PARAMS.get(model_name, {}),
                metrics=metrics,
                test_size=test_size,
                random_state=random_state,
            )

        progress_bar.progress(1.0, text="✅ All models trained!")

        # Store results in session state
        st.session_state["training_results"] = results
        st.session_state["feature_names"] = feature_names
        st.session_state["label_encoder"] = le

    # Display results
    if "training_results" in st.session_state:
        results = st.session_state["training_results"]

        # ─── Summary Comparison ──────────────────────────────────
        st.markdown("### 📊 Model Comparison")
        summary_data = []
        for name, res in results.items():
            m = res["metrics"]
            summary_data.append({
                "Model": name,
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1 Score": m["f1"],
                "ROC-AUC": m.get("roc_auc", "N/A"),
                "Train Time (s)": round(m["train_time"], 3),
            })
        summary_df = pd.DataFrame(summary_data)

        # Highlight best
        st.dataframe(
            summary_df.style.highlight_max(
                subset=["Accuracy", "Precision", "Recall", "F1 Score"],
                color="rgba(0,180,216,0.2)",
            ).format({
                "Accuracy": "{:.4f}", "Precision": "{:.4f}",
                "Recall": "{:.4f}", "F1 Score": "{:.4f}",
                "Train Time (s)": "{:.3f}",
            }),
            use_container_width=True,
            hide_index=True,
        )

        # ─── Detailed Results Per Model ──────────────────────────
        st.markdown("---")
        st.markdown("### 🔍 Detailed Results")

        tabs = st.tabs([f"{'🏆 ' if i == 0 else ''}{name}" for i, name in enumerate(
            sorted(results.keys(), key=lambda x: results[x]["metrics"]["f1"], reverse=True)
        )])

        sorted_models = sorted(results.keys(), key=lambda x: results[x]["metrics"]["f1"], reverse=True)

        for tab, model_name in zip(tabs, sorted_models):
            with tab:
                m = results[model_name]["metrics"]

                # Metric cards
                display_metrics_row({
                    "Accuracy": m["accuracy"],
                    "Precision": m["precision"],
                    "Recall": m["recall"],
                    "F1 Score": m["f1"],
                    "ROC-AUC": m.get("roc_auc") or "N/A",
                })

                col1, col2 = st.columns(2)

                with col1:
                    # Confusion Matrix
                    cm = np.array(m["confusion_matrix"])
                    fig_cm = plot_confusion_matrix(cm, m["class_names"])
                    st.plotly_chart(fig_cm, use_container_width=True)

                with col2:
                    # Feature importance (if available)
                    if m.get("feature_importance"):
                        fig_fi = plot_feature_importance(
                            m["feature_importance"],
                            st.session_state.get("feature_names", [f"F{i}" for i in range(len(m["feature_importance"]))]),
                            f"{model_name} — Feature Importance",
                        )
                        st.plotly_chart(fig_fi, use_container_width=True)
                    else:
                        st.info(f"{model_name} does not provide feature importances.")

                # Classification Report
                with st.expander("📝 Classification Report"):
                    st.code(m["classification_report"])

        # Store best model
        best_name = sorted_models[0]
        st.session_state["best_model"] = results[best_name]["pipeline"]
        st.session_state["best_model_name"] = best_name

        st.success(f"🏆 Best model: **{best_name}** with F1-Macro **{results[best_name]['metrics']['f1']:.4f}** (Accuracy: **{results[best_name]['metrics']['accuracy']:.4f}**)")

else:
    st.info("👈 Select one or more models from the sidebar to begin training.")
