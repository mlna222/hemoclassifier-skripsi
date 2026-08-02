"""
Machine Learning engine for hemoglobin classification.
Implements the exact model architecture, training, evaluation, and grid search
optimization from Klasifikasi_RF_Final_Merged (1).ipynb.
"""

import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, learning_curve
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc, roc_auc_score
)
from sklearn.ensemble import RandomForestClassifier

RANDOM_STATE = 42
DEFAULT_FEATURE_COLS = ["Hemoglobin", "MCH", "MCHC", "MCV"]

# ─── Available Classifiers ────────────────────────────────────────

CLASSIFIERS = {
    "Random Forest": RandomForestClassifier,
}

DEFAULT_PARAMS = {
    "Random Forest": {
        "n_estimators": 100,
        "class_weight": "balanced",
        "random_state": RANDOM_STATE,
    },
}

# ─── Grid Search Parameter Grids (from Reference Notebook) ────────

PARAM_GRIDS = {
    "Random Forest": {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [4, 6, 8, 10],
        "classifier__min_samples_split": [10, 20],
        "classifier__min_samples_leaf": [5, 10, 15],
        "classifier__max_features": ["sqrt"],
        "classifier__class_weight": ["balanced"],
    },
}

SCORING_OPTIONS = ["f1_macro", "accuracy", "f1_weighted", "precision_macro", "recall_macro"]


# ─── Automatic Erythrocyte Index Imputation ───────────────────────

def auto_impute_erythrocyte_indices(df):
    """
    Automatically detect and calculate missing erythrocyte index columns (MCH, MCHC, MCV)
    using exact clinical hematology formulas when possible:
    - MCH = (MCHC * MCV) / 100  or  (Hemoglobin / RBC_count) * 10
    - MCHC = (MCH / MCV) * 100  or  (Hemoglobin / Hematocrit) * 100
    - MCV = (MCH / MCHC) * 100  or  (Hematocrit / RBC_count) * 10
    """
    df = df.copy()
    col_map = {c.upper(): c for c in df.columns}

    hb_col = col_map.get("HEMOGLOBIN", col_map.get("HB"))
    rbc_col = col_map.get("RBC_COUNT", col_map.get("RBC"))
    hct_col = col_map.get("HEMATOCRIT", col_map.get("HCT"))

    mch_col = col_map.get("MCH")
    mchc_col = col_map.get("MCHC")
    mcv_col = col_map.get("MCV")

    # 1. Calculate missing MCH
    if not mch_col:
        if mchc_col and mcv_col:
            df["MCH"] = np.round((df[mchc_col] * df[mcv_col]) / 100.0, 1)
        elif hb_col and rbc_col:
            df["MCH"] = np.round((df[hb_col] / df[rbc_col]) * 10.0, 1)

    col_map = {c.upper(): c for c in df.columns}
    mch_col = col_map.get("MCH")
    mchc_col = col_map.get("MCHC")
    mcv_col = col_map.get("MCV")

    # 2. Calculate missing MCHC
    if not mchc_col:
        if mch_col and mcv_col:
            df["MCHC"] = np.round((df[mch_col] / df[mcv_col]) * 100.0, 1)
        elif hb_col and hct_col:
            df["MCHC"] = np.round((df[hb_col] / df[hct_col]) * 100.0, 1)

    col_map = {c.upper(): c for c in df.columns}
    mch_col = col_map.get("MCH")
    mchc_col = col_map.get("MCHC")
    mcv_col = col_map.get("MCV")

    # 3. Calculate missing MCV
    if not mcv_col:
        if mch_col and mchc_col:
            df["MCV"] = np.round((df[mch_col] / df[mchc_col]) * 100.0, 1)
        elif hct_col and rbc_col:
            df["MCV"] = np.round((df[hct_col] / df[rbc_col]) * 10.0, 1)

    return df


# ─── Specialized Evaluation Metrics ──────────────────────────────

def compute_gmean(y_true, y_pred):
    """
    Compute Geometric Mean (G-Mean) score across classes.
    Particularly useful for imbalanced medical multi-class datasets.
    G-Mean = (Recall_1 * Recall_2 * ... * Recall_K) ^ (1/K)
    """
    recalls = recall_score(y_true, y_pred, average=None, zero_division=0)
    if len(recalls) == 0 or np.any(recalls == 0):
        # Handle zero recall softly
        return float(np.prod(np.maximum(recalls, 1e-6)) ** (1.0 / len(recalls)))
    return float(np.prod(recalls) ** (1.0 / len(recalls)))


def compute_roc_multiclass(pipeline, X_test, y_test, class_names):
    """
    Compute One-vs-Rest ROC curve and AUC for each class.
    Returns: dict of {class_name: {'fpr': list, 'tpr': list, 'auc': float}}, macro_auc
    """
    roc_data = {}
    if not hasattr(pipeline, "predict_proba"):
        return roc_data, None

    try:
        y_prob = pipeline.predict_proba(X_test)
        n_classes = len(class_names)
        y_test_bin = label_binarize(y_test, classes=list(range(n_classes)))

        auc_list = []
        for i, c_name in enumerate(class_names):
            if y_test_bin.shape[1] > 1:
                y_true_cls = y_test_bin[:, i]
            else:
                y_true_cls = (y_test == i).astype(int)

            fpr, tpr, _ = roc_curve(y_true_cls, y_prob[:, i])
            class_auc = float(auc(fpr, tpr))
            auc_list.append(class_auc)

            roc_data[c_name] = {
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist(),
                "auc": class_auc,
            }

        macro_auc = float(np.mean(auc_list)) if auc_list else None
        return roc_data, macro_auc
    except Exception as e:
        print(f"[WARN] Error calculating ROC multi-class: {e}")
        return {}, None


def compute_subgroup_metrics(pipeline, X_test, y_test, gender_test, class_names):
    """
    Evaluate model accuracy and F1-macro separately on Pria (0) and Wanita (1) subgroups.
    """
    if gender_test is None or len(gender_test) != len(y_test):
        return None

    y_pred = pipeline.predict(X_test)
    eval_df = pd.DataFrame({
        "Gender": np.array(gender_test),
        "Actual": np.array(y_test),
        "Predicted": np.array(y_pred),
    })

    rows = []
    subgroup_map = {0: "Pria (Laki-laki)", 1: "Wanita (Perempuan)"}
    for g_val, g_name in subgroup_map.items():
        subset = eval_df[eval_df["Gender"] == g_val]
        if len(subset) == 0:
            continue
        acc = float(accuracy_score(subset["Actual"], subset["Predicted"]))
        f1 = float(f1_score(subset["Actual"], subset["Predicted"], average="macro", zero_division=0))
        gmean = compute_gmean(subset["Actual"], subset["Predicted"])
        rows.append({
            "Subkelompok": g_name,
            "Gender_Code": g_val,
            "Jumlah_Sampel": len(subset),
            "Persentase_Sampel": round(len(subset) / len(eval_df) * 100, 1),
            "Akurasi": acc,
            "F1_Macro": f1,
            "G_Mean": gmean,
        })

    return pd.DataFrame(rows)


def compute_learning_curve_data(pipeline, X_train, y_train, cv_folds=5, scoring="f1_macro"):
    """
    Compute cross-validated learning curve points for model stability diagnostics.
    """
    try:
        cv_stratified = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
        train_sizes, train_scores, test_scores = learning_curve(
            pipeline, X_train, y_train, cv=cv_stratified, n_jobs=-1,
            train_sizes=np.linspace(0.1, 1.0, 5), scoring=scoring
        )
        return {
            "train_sizes": train_sizes.tolist(),
            "train_mean": np.mean(train_scores, axis=1).tolist(),
            "train_std": np.std(train_scores, axis=1).tolist(),
            "test_mean": np.mean(test_scores, axis=1).tolist(),
            "test_std": np.std(test_scores, axis=1).tolist(),
        }
    except Exception as e:
        print(f"[WARN] Error computing learning curve: {e}")
        return None


# ─── Data Preparation ────────────────────────────────────────────

def prepare_data(df, target_col="classification", test_size=0.20, random_state=42, feature_cols=None):
    """
    Prepare dataset matching Cell 15 of reference notebook:
    - X features: ['Hemoglobin', 'MCH', 'MCHC', 'MCV']
    - y target: 'classification' (Anemia, Normal, Polisitemia)
    - Gender series extracted for subgroup clinical analysis
    Returns X_train, X_test, y_train, y_test, gender_train, gender_test, le, feature_names.
    """
    df = df.copy()

    if feature_cols is None:
        # Check available features from default list
        feature_cols = [c for c in DEFAULT_FEATURE_COLS if c in df.columns]
        if not feature_cols:
            # Fallback to all numeric non-target, non-gender columns
            feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in [target_col, "Gender", "gender"]]

    # Encode target variable
    le = LabelEncoder()
    y = le.fit_transform(df[target_col].astype(str))

    X = df[feature_cols].copy()

    # Extract gender if available for clinical subgroup evaluation
    gender_col = "Gender" if "Gender" in df.columns else ("gender" if "gender" in df.columns else None)
    if gender_col:
        gender_series = df[gender_col].values
    else:
        gender_series = np.zeros(len(df), dtype=int)

    (X_train, X_test,
     y_train, y_test,
     gender_train, gender_test) = train_test_split(
        X.values, y, gender_series,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    return X_train, X_test, y_train, y_test, gender_train, gender_test, le, feature_cols


def build_pipeline(algorithm="Random Forest", params=None):
    """Build a sklearn Pipeline with StandardScaler + Classifier."""
    clf_class = CLASSIFIERS.get(algorithm, RandomForestClassifier)
    clf_params = params or DEFAULT_PARAMS.get(algorithm, {})

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", clf_class(**clf_params)),
    ])
    return pipeline


# ─── Training & Evaluation ───────────────────────────────────────

def train_and_evaluate(algorithm, X_train, X_test, y_train, y_test, label_encoder,
                       gender_test=None, feature_names=None, params=None):
    """
    Train a model and return comprehensive metrics matching reference notebook:
    - Accuracy, Precision (Macro), Recall (Macro), F1 (Macro), G-Mean, ROC-AUC Multi-Class
    - Confusion Matrix, Classification Report
    - Feature Importance (% Contribution)
    - Subgroup Performance (Pria vs Wanita)
    """
    pipeline = build_pipeline(algorithm, params)

    start = time.time()
    pipeline.fit(X_train, y_train)
    train_time = time.time() - start

    y_pred = pipeline.predict(X_test)
    class_names = [str(c) for c in label_encoder.classes_]

    # Core metrics
    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    gmean = compute_gmean(y_test, y_pred)

    # ROC Multi-class
    roc_curves, macro_roc_auc = compute_roc_multiclass(pipeline, X_test, y_test, class_names)

    cm = confusion_matrix(y_test, y_pred).tolist()
    report_dict = classification_report(y_test, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    report_text = classification_report(y_test, y_pred, target_names=class_names, zero_division=0)

    # Feature Importance with % Contribution
    feature_importance = None
    feature_importance_df = None
    clf = pipeline.named_steps["classifier"]
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
        feature_names_list = feature_names or DEFAULT_FEATURE_COLS
        fi_df = pd.DataFrame({
            "Fitur": feature_names_list[:len(importances)],
            "Importance": importances,
            "Kontribusi_Pct": (importances * 100).round(2),
        }).sort_values("Importance", ascending=False).reset_index(drop=True)
        feature_importance = fi_df.to_dict(orient="records")
        feature_importance_df = fi_df

    # Subgroup Evaluation (Pria vs Wanita)
    subgroup_df = None
    if gender_test is not None:
        subgroup_df = compute_subgroup_metrics(pipeline, X_test, y_test, gender_test, class_names)

    metrics = {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "gmean": gmean,
        "roc_auc": macro_roc_auc,
        "roc_curves": roc_curves,
        "confusion_matrix": cm,
        "classification_report": report_text,
        "classification_report_dict": report_dict,
        "feature_importance": feature_importance,
        "feature_importance_df": feature_importance_df,
        "subgroup_metrics": subgroup_df.to_dict(orient="records") if subgroup_df is not None else None,
        "train_time": train_time,
        "class_names": class_names,
    }

    return metrics, pipeline


# ─── Grid Search Optimization ────────────────────────────────────

def run_grid_search(algorithm, X_train, y_train, param_grid=None,
                    cv_folds=5, scoring="f1_macro", random_state=42,
                    X_test=None, y_test=None, **kwargs):
    """
    Run GridSearchCV matching Cell 19 & Cell 21 of reference notebook:
    - StratifiedKFold cross-validation
    - Pipeline with StandardScaler + RandomForestClassifier (bootstrap=True, oob_score=True)
    - Computes Train vs Validation Score Gap (Overfitting Diagnosis)
    - Returns best_params, best_score, cv_results_df, total_fits, search_time, best_estimator, gap_analysis.
    """
    base_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(random_state=random_state, bootstrap=True, oob_score=True)),
    ])

    if param_grid is None:
        param_grid = PARAM_GRIDS.get(algorithm, {})

    cv_stratified = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    grid = GridSearchCV(
        estimator=base_pipeline,
        param_grid=param_grid,
        scoring=scoring,
        cv=cv_stratified,
        n_jobs=-1,
        return_train_score=True,
        verbose=0,
    )

    start = time.time()
    grid.fit(X_train, y_train)
    search_time = time.time() - start

    cv_results_df = pd.DataFrame(grid.cv_results_)

    # Clean up param column names for display
    param_cols = [c for c in cv_results_df.columns if c.startswith("param_")]
    for col in param_cols:
        clean_name = col.replace("param_classifier__", "")
        cv_results_df.rename(columns={col: clean_name}, inplace=True)

    best_params = {k.replace("classifier__", ""): v for k, v in grid.best_params_.items()}
    total_fits = grid.n_splits_ * len(grid.cv_results_["mean_test_score"])

    # Overfitting Gap Analysis (Cell 21 of notebook)
    best_idx = grid.best_index_
    mean_train = float(cv_results_df.loc[best_idx, "mean_train_score"])
    mean_test = float(cv_results_df.loc[best_idx, "mean_test_score"])
    gap = mean_train - mean_test

    if gap > 0.10:
        gap_status = "danger"
        gap_verdict = "❌ Gap > 0.10: Indikasi overfitting signifikan. Pertimbangkan parameter lebih konservatif."
    elif gap > 0.05:
        gap_status = "warning"
        gap_verdict = "⚠️ Gap sedang (0.05 - 0.10): Model cukup baik namun perlu dipantau pada validasi eksternal."
    else:
        gap_status = "success"
        gap_verdict = "✅ Gap kecil (≤ 0.05): Model optimal, bebas dari indikasi overfitting berat pada tahap CV."

    gap_analysis = {
        "mean_train_score": mean_train,
        "mean_test_score": mean_test,
        "gap": gap,
        "gap_status": gap_status,
        "gap_verdict": gap_verdict,
    }

    # Summary table for top ranking combinations
    summary_cols = [
        c for c in ["n_estimators", "max_depth", "min_samples_split", "min_samples_leaf", "max_features",
                    "mean_train_score", "mean_test_score", "std_test_score", "rank_test_score"]
        if c in cv_results_df.columns
    ]
    top_10_df = cv_results_df[summary_cols].sort_values("rank_test_score").head(10).reset_index(drop=True)

    return {
        "best_params": best_params,
        "best_score": float(grid.best_score_),
        "cv_results_df": cv_results_df,
        "total_fits": total_fits,
        "search_time": search_time,
        "best_estimator": grid.best_estimator_,
        "gap_analysis": gap_analysis,
        "top_10_df": top_10_df,
    }


def get_param_grid_options(algorithm="Random Forest"):
    """Return default parameter grid for UI display."""
    return PARAM_GRIDS.get(algorithm, {})
