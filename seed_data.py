"""
Load, clean, and process the hemoglobin classification dataset based on
Klasifikasi_RF_Final_Merged (1).ipynb and WHO clinical guidelines.
Applies:
1. Duplicate removal
2. Median imputation for numeric columns (Hemoglobin, MCH, MCHC, MCV)
3. Mode imputation & int casting for Gender
4. Removal of original 'Result'/'Original_Result' columns (anti-leakage)
5. 3-class WHO operational classification (Anemia, Normal, Polisitemia)
"""

import os
import pandas as pd
import numpy as np
import streamlit as st

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "data")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "hemoglobin_dataset.csv")
USER_DATASET = os.path.join(OUTPUT_DIR, "user_dataset.csv")

NUMERIC_COLS = ["Hemoglobin", "MCH", "MCHC", "MCV"]
REQUIRED_COLS = ["Gender", "Hemoglobin", "MCH", "MCHC", "MCV"]


def classify_hemoglobin_status(row):
    """
    Classify hemoglobin status based on gender and hemoglobin concentration (WHO standards).
    - Pria (Gender 0): Anemia < 13.0, Normal 13.0 - 16.5, Polisitemia > 16.5
    - Wanita (Gender 1): Anemia < 12.0, Normal 12.0 - 16.0, Polisitemia > 16.0
    """
    hgb = row["Hemoglobin"]
    gender = row["Gender"]

    # 0 = Pria, 1 = Wanita
    if gender == 0 or str(gender).upper() in ["0", "L", "M", "MALE", "PRIA", "LAKI-LAKI"]:
        if hgb < 13.0:
            return "Anemia"
        elif hgb <= 16.5:
            return "Normal"
        else:
            return "Polisitemia"
    else:
        if hgb < 12.0:
            return "Anemia"
        elif hgb <= 16.0:
            return "Normal"
        else:
            return "Polisitemia"


def clean_and_preprocess_dataframe(df_raw):
    """
    Clean raw dataframe matching Cell 9 and Cell 11 of reference notebook.
    Returns cleaned DataFrame with target 'classification'.
    """
    df = df_raw.copy()

    # Match column names case-insensitively
    col_map = {c.strip(): c for c in df.columns}
    rename_dict = {}
    for target in REQUIRED_COLS:
        for c in df.columns:
            if c.strip().lower() == target.lower():
                rename_dict[c] = target
                break
    df.rename(columns=rename_dict, inplace=True)

    # 1. Numeric conversion for CBC parameters
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 2. Remove duplicates
    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    n_dropped = n_before - len(df)
    if n_dropped > 0:
        print(f"[PREPROCESS] Duplikat dihapus: {n_before} -> {len(df)} baris (-{n_dropped})")

    # 3. Median imputation for missing numeric values
    for col in NUMERIC_COLS:
        if col in df.columns:
            n_missing = df[col].isnull().sum()
            if n_missing > 0:
                med_val = df[col].median()
                df[col] = df[col].fillna(med_val)
                print(f"[PREPROCESS] Kolom '{col}': {n_missing} nilai kosong diimputasi dengan median ({med_val:.2f})")

    # 4. Gender cleaning & mode imputation
    if "Gender" in df.columns:
        df["Gender"] = pd.to_numeric(df["Gender"], errors="coerce")
        mode_gender = int(df["Gender"].mode().iloc[0]) if not df["Gender"].mode().empty else 0
        df["Gender"] = df["Gender"].fillna(mode_gender).astype(int)

    # 5. Drop leakage columns
    leakage_cols = [c for c in ["Result", "Original_Result", "result", "LABEL", "target"] if c in df.columns]
    if leakage_cols:
        df.drop(columns=leakage_cols, inplace=True)

    # 6. Apply WHO classification
    df["classification"] = df.apply(classify_hemoglobin_status, axis=1)

    return df


def generate_dataset(force_regenerate=False):
    """
    Load user_dataset.csv if available, clean and classify into 3 classes, and return DataFrame.
    If not found, generates synthetic fallback CBC data following the same distribution.
    """
    if os.path.exists(USER_DATASET):
        print(f"[INFO] Memuat dataset skripsi dari {USER_DATASET}...")
        try:
            df_raw = pd.read_csv(USER_DATASET, delimiter=";")
            if df_raw.shape[1] == 1:
                df_raw = pd.read_csv(USER_DATASET, delimiter=",")
        except Exception:
            df_raw = pd.read_csv(USER_DATASET)

        df = clean_and_preprocess_dataframe(df_raw)
        return df
    else:
        print("[WARNING] user_dataset.csv tidak ditemukan. Membuat dataset sintetis fallback...")
        np.random.seed(42)
        n = 1500
        df_raw = pd.DataFrame({
            "Gender": np.random.choice([0, 1], size=n),
            "Hemoglobin": np.round(np.random.normal(13.5, 2.5, size=n), 1),
            "MCH": np.round(np.random.normal(29.0, 3.0, size=n), 1),
            "MCHC": np.round(np.random.normal(33.0, 1.5, size=n), 1),
            "MCV": np.round(np.random.normal(88.0, 8.0, size=n), 1),
        })
        df = clean_and_preprocess_dataframe(df_raw)
        return df


@st.cache_data
def get_cached_dataset():
    """Load or generate dataset with Streamlit caching for instant response."""
    if os.path.exists(OUTPUT_FILE):
        return pd.read_csv(OUTPUT_FILE)
    df = generate_dataset()
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)
    return df


def main():
    """Generate, process, and save the dataset."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = generate_dataset()
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"[OK] Dataset bersih berhasil disimpan: {OUTPUT_FILE}")
    print(f"     Dimensi : {df.shape[0]} baris x {df.shape[1]} kolom")
    print(f"     Distribusi Target:\n{df['classification'].value_counts().to_string()}")


if __name__ == "__main__":
    main()
