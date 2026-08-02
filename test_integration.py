"""
Integration and End-to-End verification script for HemoClassifier.
Tests data preprocessing, model training, grid search, visualizations, DB, and auth.
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
from seed_data import generate_dataset, get_cached_dataset
from models import (prepare_data, train_and_evaluate, compute_learning_curve_data,
                    run_grid_search, CLASSIFIERS, compute_subgroup_metrics)
from utils import (plot_multiclass_roc_curve, plot_learning_curve,
                   plot_feature_importance, plot_subgroup_comparison,
                   plot_confusion_matrix, plot_probability_distribution,
                   plot_radar_erythrocyte)
from database import (init_db, save_training_run, get_all_training_runs,
                      save_grid_search_run, get_all_grid_search_runs,
                      save_clinical_prediction, get_recent_clinical_predictions)
from auth import init_auth_db, authenticate_user

def run_tests():
    print("=" * 60)
    print("[*] Starting HemoClassifier Integration Tests...")
    print("=" * 60)

    # 1. Test Seed Data / Dataset
    print("\n[1/5] Testing Data Preprocessing Pipeline (seed_data.py)...")
    df = generate_dataset(force_regenerate=True)
    assert df is not None and not df.empty, "Dataset generation failed!"
    assert "classification" in df.columns, "Target column 'classification' missing!"
    assert set(df["classification"].unique()) == {"Normal", "Anemia", "Polisitemia"}, f"Unexpected classes: {df['classification'].unique()}"
    print(f"  [OK] Processed dataset shape: {df.shape}")
    print(f"  [OK] Class distribution:\n{df['classification'].value_counts().to_dict()}")

    # 2. Test Model Pipeline and Evaluation
    print("\n[2/5] Testing ML Training & Evaluation (models.py)...")
    (X_train, X_test, y_train, y_test,
     gender_train, gender_test, le, feature_names) = prepare_data(
        df, target_col="classification", test_size=0.2, random_state=42
    )
    assert len(X_train) > 0 and len(X_test) > 0, "Train-test split failed!"
    print(f"  [OK] Features: {feature_names}")
    print(f"  [OK] Train size: {len(X_train)}, Test size: {len(X_test)}")

    metrics, pipeline = train_and_evaluate(
        "Random Forest", X_train, X_test, y_train, y_test, le,
        gender_test=gender_test, feature_names=feature_names
    )
    assert "accuracy" in metrics, "Accuracy missing!"
    assert "gmean" in metrics, "G-Mean missing!"
    assert "roc_auc" in metrics, "ROC-AUC missing!"
    assert "subgroup_metrics" in metrics, "Subgroup metrics missing!"
    print(f"  [OK] Training completed successfully:")
    print(f"    - Accuracy:  {metrics['accuracy']:.4f}")
    print(f"    - F1-Macro:  {metrics['f1']:.4f}")
    print(f"    - G-Mean:    {metrics['gmean']:.4f}")
    print(f"    - Macro-AUC: {metrics['roc_auc']:.4f}")

    # 3. Test Visualizations
    print("\n[3/5] Testing Visualizations (utils.py)...")
    fig_roc = plot_multiclass_roc_curve(metrics.get("roc_curves", {}), metrics.get("roc_auc"))
    assert fig_roc is not None, "ROC curve plot generation failed!"
    print("  [OK] Multi-class ROC Curve generated.")

    fig_imp = plot_feature_importance(metrics.get("feature_importance_df"))
    assert fig_imp is not None, "Feature importance plot generation failed!"
    print("  [OK] Feature Importance with annotations generated.")

    if metrics.get("subgroup_df") is not None:
        fig_sg = plot_subgroup_comparison(metrics["subgroup_df"])
        assert fig_sg is not None, "Subgroup comparison plot generation failed!"
        print("  [OK] Fairness Subgroup chart generated.")

    fig_cm = plot_confusion_matrix(metrics["confusion_matrix"], le.classes_)
    assert fig_cm is not None, "Confusion matrix plot generation failed!"
    print("  [OK] Confusion Matrix generated.")

    fig_prob = plot_probability_distribution([0.15, 0.80, 0.05], le.classes_)
    assert fig_prob is not None, "Probability distribution plot generation failed!"
    print("  [OK] Probability Distribution generated.")

    fig_radar = plot_radar_erythrocyte({"MCH": 30.0, "MCHC": 34.0, "MCV": 88.0})
    assert fig_radar is not None, "Erythrocyte radar chart generation failed!"
    print("  [OK] Erythrocyte Radar chart generated.")

    # 4. Test Learning Curve & Quick Grid Search
    print("\n[4/5] Testing Learning Curve & Grid Search...")
    lc_data = compute_learning_curve_data(pipeline, X_train, y_train, cv_folds=3, scoring="f1_macro")
    fig_lc = plot_learning_curve(lc_data)
    assert fig_lc is not None, "Learning curve plot generation failed!"
    print(f"  [OK] Learning curve generated.")

    small_grid = {
        "classifier__n_estimators": [50, 100],
        "classifier__max_depth": [5, 10],
    }
    gs_res = run_grid_search("Random Forest", X_train, y_train, param_grid=small_grid, cv_folds=2, scoring="f1_macro")
    assert "best_params" in gs_res, "Grid search failed!"
    print(f"  [OK] Grid search completed. Best Score: {gs_res['best_score']:.4f}, Best Params: {gs_res['best_params']}")
    print(f"  [OK] Overfitting Gap: {gs_res['gap_analysis']['gap']:.4f} ({gs_res['gap_analysis']['gap_verdict']})")

    # 5. Test Database & Auth
    print("\n[5/5] Testing SQLite Database & Authentication...")
    init_db()
    init_auth_db()

    # Save training run
    save_training_run("Random Forest", {"n_estimators": 100}, metrics, test_size=0.2, random_state=42)
    saved_runs = get_all_training_runs()
    assert len(saved_runs) > 0, "No training runs found in DB!"
    print(f"  [OK] Training run saved & retrieved (Total runs: {len(saved_runs)}).")

    # Save clinical prediction
    save_clinical_prediction(
        no_rm="RM-TEST-001",
        patient_name="Budi Test",
        patient_age=40,
        patient_gender="Laki-laki",
        examiner_role="Tenaga Medis",
        examiner_name="Siti Rahma, S.Tr.Kes",
        input_values={"Gender": 0, "Hemoglobin": 14.5, "MCH": 29.0, "MCHC": 33.0, "MCV": 88.0},
        predicted_class="Normal",
        confidence_score=0.95,
        is_verified=1
    )
    recent_preds = get_recent_clinical_predictions(limit=1)
    assert len(recent_preds) > 0 and recent_preds[0]["no_rm"] == "RM-TEST-001", "Prediction save/retrieve failed!"
    print("  [OK] Clinical prediction saved & retrieved.")

    # Auth test for Admin & Tenaga Medis
    admin_user = authenticate_user("admin", "admin123")
    assert admin_user is not None and admin_user["role"] == "Admin Sistem", "Admin authentication failed!"
    print(f"  [OK] Auth Admin successful: {admin_user['full_name']} ({admin_user['role']}).")

    medis_user = authenticate_user("medis", "medis123")
    assert medis_user is not None and medis_user["role"] == "Tenaga Medis", "Medis authentication failed!"
    print(f"  [OK] Auth Tenaga Medis successful: {medis_user['full_name']} ({medis_user['role']}).")

    print("\n" + "=" * 60)
    print("[SUCCESS] ALL TESTS PASSED SUCCESSFULLY! The application is rock solid.")
    print("=" * 60)

if __name__ == "__main__":
    run_tests()
