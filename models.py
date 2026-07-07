"""
Machine Learning engine for hemoglobin classification.
Handles model training, evaluation, and grid search optimization.
"""

import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
)
from sklearn.ensemble import RandomForestClassifier


# ─── Available Classifiers ────────────────────────────────────────

CLASSIFIERS = {
    "Random Forest": RandomForestClassifier,
}

DEFAULT_PARAMS = {
    "Random Forest": {"n_estimators": 100, "max_depth": None, "class_weight": "balanced", "random_state": 42},
}

# ─── Grid Search Parameter Grids ──────────────────────────────────

PARAM_GRIDS = {
    "Random Forest": {
        "classifier__n_estimators": [50, 100],
        "classifier__max_depth": [3, 5, 8],
        "classifier__min_samples_leaf": [3, 5],
        "classifier__class_weight": ["balanced"],
    },
}

SCORING_OPTIONS = ["f1_macro", "accuracy", "f1_weighted", "precision_macro", "recall_macro"]


# ─── Automatic Erythrocyte Index Imputation ───────────────────────

def auto_impute_erythrocyte_indices(df):
    """
    Automatically detect and calculate missing erythrocyte index columns (MCH, MCHC, MCV)
    using exact clinical hematology formulas when possible.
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


# ─── Data Preparation ────────────────────────────────────────────

def prepare_data(df, target_col, test_size=0.2, random_state=42):
    """
    Prepare the dataset for training.
    Encodes categorical features, splits into train/test.
    Returns X_train, X_test, y_train, y_test, label_encoder, feature_names.
    """
    df = auto_impute_erythrocyte_indices(df)

    # Encode the target variable
    le = LabelEncoder()
    y = le.fit_transform(df[target_col].astype(str))
    X = df.drop(columns=[target_col])

    # Encode any remaining categorical columns
    for col in X.select_dtypes(include=["object", "category"]).columns:
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))

    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X.values, y, test_size=test_size, random_state=random_state, stratify=y
    )

    return X_train, X_test, y_train, y_test, le, feature_names


def build_pipeline(algorithm, params=None):
    """Build a sklearn Pipeline with StandardScaler + Classifier."""
    clf_class = CLASSIFIERS[algorithm]
    clf_params = params or DEFAULT_PARAMS.get(algorithm, {})

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", clf_class(**clf_params)),
    ])
    return pipeline


# ─── Training ────────────────────────────────────────────────────

def train_and_evaluate(algorithm, X_train, X_test, y_train, y_test, label_encoder, params=None):
    """
    Train a model and return metrics.
    Returns: dict with metrics, trained pipeline, and timing.
    """
    pipeline = build_pipeline(algorithm, params)

    start = time.time()
    pipeline.fit(X_train, y_train)
    train_time = time.time() - start

    y_pred = pipeline.predict(X_test)
    class_names = [str(c) for c in label_encoder.classes_]
    n_classes = len(class_names)

    # Calculate metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

    # ROC-AUC (handle multi-class)
    roc = None
    if hasattr(pipeline, "predict_proba"):
        try:
            y_proba = pipeline.predict_proba(X_test)
            if n_classes == 2:
                roc = roc_auc_score(y_test, y_proba[:, 1])
            else:
                roc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro")
        except Exception:
            roc = None

    cm = confusion_matrix(y_test, y_pred).tolist()
    report = classification_report(y_test, y_pred, target_names=class_names, zero_division=0)

    # Feature importance (if available)
    feature_importance = None
    clf = pipeline.named_steps["classifier"]
    if hasattr(clf, "feature_importances_"):
        feature_importance = clf.feature_importances_.tolist()
    elif hasattr(clf, "coef_"):
        feature_importance = np.abs(clf.coef_).mean(axis=0).tolist() if clf.coef_.ndim > 1 else np.abs(clf.coef_[0]).tolist()

    metrics = {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": roc,
        "confusion_matrix": cm,
        "classification_report": report,
        "feature_importance": feature_importance,
        "train_time": train_time,
        "class_names": class_names,
    }

    return metrics, pipeline


# ─── Grid Search ─────────────────────────────────────────────────

def run_grid_search(algorithm, X_train, y_train, param_grid=None,
                    cv_folds=5, scoring="f1_macro"):
    """
    Run GridSearchCV for a given algorithm.
    Returns: best_params, best_score, cv_results_df, total_fits, search_time, best_estimator.
    """
    base_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", CLASSIFIERS[algorithm](**_safe_defaults(algorithm))),
    ])

    if param_grid is None:
        param_grid = PARAM_GRIDS.get(algorithm, {})

    grid = GridSearchCV(
        estimator=base_pipeline,
        param_grid=param_grid,
        cv=cv_folds,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=True,
        verbose=0,
    )

    start = time.time()
    grid.fit(X_train, y_train)
    search_time = time.time() - start

    cv_results_df = pd.DataFrame(grid.cv_results_)

    # Clean up param column names (remove 'classifier__' prefix for display)
    param_cols = [c for c in cv_results_df.columns if c.startswith("param_")]
    for col in param_cols:
        clean_name = col.replace("param_classifier__", "")
        cv_results_df.rename(columns={col: clean_name}, inplace=True)

    best_params = {k.replace("classifier__", ""): v for k, v in grid.best_params_.items()}
    total_fits = grid.n_splits_ * len(grid.cv_results_["mean_test_score"])

    return {
        "best_params": best_params,
        "best_score": grid.best_score_,
        "cv_results_df": cv_results_df,
        "total_fits": total_fits,
        "search_time": search_time,
        "best_estimator": grid.best_estimator_,
    }


def _safe_defaults(algorithm):
    """Return minimal defaults for pipeline initialization (before grid search replaces them)."""
    defaults = {
        "Random Forest": {"random_state": 42},
    }
    return defaults.get(algorithm, {})


def get_param_grid_options(algorithm):
    """Return the default parameter grid for a given algorithm (for UI display)."""
    return PARAM_GRIDS.get(algorithm, {})
