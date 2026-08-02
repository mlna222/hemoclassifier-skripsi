"""
SQLite database helper for the Hemoglobin Classification app.
Manages datasets metadata, training runs, grid search results, and clinical predictions.
"""

import sqlite3
import json
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "hemoglobin_classifier.db")


def get_connection():
    """Get a connection to the SQLite database."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


_DB_INITIALIZED = False

def init_db():
    """Create all tables if they don't exist and migrate columns."""
    global _DB_INITIALIZED
    if _DB_INITIALIZED:
        return
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS datasets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            num_rows INTEGER,
            num_cols INTEGER,
            feature_names TEXT,
            target_name TEXT,
            class_distribution TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS training_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            algorithm TEXT NOT NULL,
            params TEXT,
            accuracy REAL,
            precision_score REAL,
            recall REAL,
            f1 REAL,
            gmean REAL,
            roc_auc REAL,
            confusion_matrix TEXT,
            classification_report TEXT,
            subgroup_metrics TEXT,
            test_size REAL,
            random_state INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Attempt migration if columns missing in existing table
    try:
        cursor.execute("ALTER TABLE training_runs ADD COLUMN gmean REAL")
    except Exception:
        pass
    try:
        cursor.execute("ALTER TABLE training_runs ADD COLUMN subgroup_metrics TEXT")
    except Exception:
        pass

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS grid_search_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            algorithm TEXT NOT NULL,
            param_grid TEXT,
            best_params TEXT,
            best_score REAL,
            cv_results TEXT,
            scoring_metric TEXT,
            cv_folds INTEGER,
            total_fits INTEGER,
            search_time REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS clinical_predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            no_rm TEXT NOT NULL,
            patient_name TEXT,
            patient_age INTEGER,
            patient_gender TEXT,
            examiner_role TEXT,
            examiner_name TEXT,
            input_values TEXT,
            predicted_class TEXT,
            confidence_score REAL,
            is_verified INTEGER DEFAULT 1,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            role TEXT NOT NULL,
            full_name TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()
    _DB_INITIALIZED = True


# ─── Dataset Operations ───────────────────────────────────────────

def save_dataset_info(name, num_rows, num_cols, feature_names, target_name, class_dist):
    """Save dataset metadata."""
    conn = get_connection()
    conn.execute(
        """INSERT INTO datasets (name, num_rows, num_cols, feature_names, target_name, class_distribution)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (name, num_rows, num_cols, json.dumps(feature_names), target_name, json.dumps(class_dist))
    )
    conn.commit()
    conn.close()


def get_all_datasets():
    """Retrieve all dataset records."""
    conn = get_connection()
    rows = conn.execute("SELECT * FROM datasets ORDER BY created_at DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ─── Training Run Operations ──────────────────────────────────────

def save_training_run(algorithm, params, metrics, test_size, random_state):
    """Save a training run with its metrics."""
    conn = get_connection()
    conn.execute(
        """INSERT INTO training_runs 
           (algorithm, params, accuracy, precision_score, recall, f1, gmean, roc_auc,
            confusion_matrix, classification_report, subgroup_metrics, test_size, random_state)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            algorithm,
            json.dumps(params),
            metrics.get("accuracy"),
            metrics.get("precision"),
            metrics.get("recall"),
            metrics.get("f1"),
            metrics.get("gmean"),
            metrics.get("roc_auc"),
            json.dumps(metrics.get("confusion_matrix", [])),
            metrics.get("classification_report", ""),
            json.dumps(metrics.get("subgroup_metrics", [])),
            test_size,
            random_state,
        )
    )
    conn.commit()
    conn.close()


def get_all_training_runs():
    """Retrieve all training run records."""
    conn = get_connection()
    rows = conn.execute("SELECT * FROM training_runs ORDER BY created_at DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_best_training_run():
    """Get the training run with the highest accuracy."""
    conn = get_connection()
    row = conn.execute(
        "SELECT * FROM training_runs ORDER BY f1 DESC LIMIT 1"
    ).fetchone()
    conn.close()
    return dict(row) if row else None


# ─── Grid Search Operations ───────────────────────────────────────

def save_grid_search_run(algorithm, param_grid, best_params, best_score,
                         cv_results, scoring_metric, cv_folds, total_fits, search_time):
    """Save a grid search run."""
    conn = get_connection()
    conn.execute(
        """INSERT INTO grid_search_runs 
           (algorithm, param_grid, best_params, best_score, cv_results,
            scoring_metric, cv_folds, total_fits, search_time)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            algorithm,
            json.dumps(param_grid),
            json.dumps(best_params),
            best_score,
            json.dumps(cv_results),
            scoring_metric,
            cv_folds,
            total_fits,
            search_time,
        )
    )
    conn.commit()
    conn.close()


def get_all_grid_search_runs():
    """Retrieve all grid search run records."""
    conn = get_connection()
    rows = conn.execute("SELECT * FROM grid_search_runs ORDER BY created_at DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_best_grid_search_run():
    """Get the grid search run with the highest best_score."""
    conn = get_connection()
    row = conn.execute(
        "SELECT * FROM grid_search_runs ORDER BY best_score DESC LIMIT 1"
    ).fetchone()
    conn.close()
    return dict(row) if row else None


# ─── Utility ──────────────────────────────────────────────────────

def clear_all_runs():
    """Clear all training and grid search history."""
    conn = get_connection()
    conn.execute("DELETE FROM training_runs")
    conn.execute("DELETE FROM grid_search_runs")
    conn.commit()
    conn.close()


def get_run_counts():
    """Get counts of training runs, grid search runs, and clinical predictions."""
    conn = get_connection()
    train_count = conn.execute("SELECT COUNT(*) FROM training_runs").fetchone()[0]
    gs_count = conn.execute("SELECT COUNT(*) FROM grid_search_runs").fetchone()[0]
    pred_count = conn.execute("SELECT COUNT(*) FROM clinical_predictions").fetchone()[0]
    conn.close()
    return {"training_runs": train_count, "grid_search_runs": gs_count, "clinical_predictions": pred_count}


# ─── Clinical Prediction Operations ───────────────────────────────

def save_clinical_prediction(no_rm, patient_name, patient_age, patient_gender, examiner_role, examiner_name, input_values, predicted_class, confidence_score, is_verified=1):
    """Save a verified clinical prediction to the database."""
    conn = get_connection()
    conn.execute(
        """INSERT INTO clinical_predictions 
           (no_rm, patient_name, patient_age, patient_gender, examiner_role, examiner_name, input_values, predicted_class, confidence_score, is_verified) 
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (no_rm, patient_name, patient_age, patient_gender, examiner_role, examiner_name, json.dumps(input_values), predicted_class, float(confidence_score), int(is_verified))
    )
    conn.commit()
    conn.close()


def get_recent_clinical_predictions(limit=10):
    """Get recent clinical predictions."""
    conn = get_connection()
    rows = conn.execute("SELECT * FROM clinical_predictions ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_all_clinical_predictions():
    """Get all clinical predictions for statistical analysis."""
    conn = get_connection()
    rows = conn.execute("SELECT * FROM clinical_predictions ORDER BY id DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]
