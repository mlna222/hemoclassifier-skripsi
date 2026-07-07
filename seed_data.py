"""
Load and process the hemoglobin classification dataset from the thesis proposal.
Utilizes the real Complete Blood Count (CBC) dataset (8,544 records) and assigns
3 classes (Anemia, Normal, Polisitemia) based on gender-specific WHO reference thresholds.
"""

import os
import pandas as pd
import numpy as np
import streamlit as st

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "data")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "hemoglobin_dataset.csv")
USER_DATASET = os.path.join(OUTPUT_DIR, "user_dataset.csv")


def classify_hemoglobin_status(row):
    """
    Classify hemoglobin status based on gender and hemoglobin concentration.
    Thresholds based on WHO & clinical standards defined in the thesis:
    - Pria (Gender 0): Anemia < 13.0, Normal 13.0 - 16.5, Polisitemia > 16.5
    - Wanita (Gender 1): Anemia < 12.0, Normal 12.0 - 16.0, Polisitemia > 16.0
    """
    gender = row["Gender"]
    hgb = row["Hemoglobin"]

    # Gender: 0 = Laki-laki (Pria), 1 = Perempuan (Wanita)
    if gender == 0 or str(gender).upper() in ["0", "L", "M", "MALE", "LAKI-LAKI"]:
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


def generate_dataset():
    """
    Load user_dataset.csv if available, classify into 3 classes, and return DataFrame.
    If not found, generates fallback synthetic CBC data following the same schema.
    """
    if os.path.exists(USER_DATASET):
        print(f"[INFO] Loading real thesis dataset from {USER_DATASET}...")
        df = pd.read_csv(USER_DATASET)
        
        # Ensure standard column formatting
        required_cols = ["Gender", "Hemoglobin", "MCH", "MCHC", "MCV"]
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"Required column '{col}' not found in user_dataset.csv")
        
        # Keep relevant features and drop original Result if present to prevent data leakage
        df = df[required_cols].copy()
        
        # Generate 3-class target label according to thesis operational definitions
        df["classification"] = df.apply(classify_hemoglobin_status, axis=1)
        
        # Ensure numeric type
        df["Gender"] = df["Gender"].astype(int)
        
        return df
    else:
        print("[WARNING] user_dataset.csv not found. Generating synthetic fallback CBC dataset...")
        np.random.seed(42)
        n = 1500
        genders = np.random.choice([0, 1], size=n)
        hgbs = np.round(np.random.normal(13.5, 2.5, size=n), 1)
        mchs = np.round(np.random.normal(29.0, 3.0, size=n), 1)
        mchcs = np.round(np.random.normal(33.0, 1.5, size=n), 1)
        mcvs = np.round(np.random.normal(88.0, 8.0, size=n), 1)
        
        df = pd.DataFrame({
            "Gender": genders,
            "Hemoglobin": hgbs,
            "MCH": mchs,
            "MCHC": mchcs,
            "MCV": mcvs
        })
        df["classification"] = df.apply(classify_hemoglobin_status, axis=1)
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
    """Generate/process and save the processed dataset."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = generate_dataset()
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"[OK] Dataset generated & saved: {OUTPUT_FILE}")
    print(f"     Shape: {df.shape}")
    print(f"     Class Distribution:\n{df['classification'].value_counts().to_string()}")


if __name__ == "__main__":
    main()
