"""Data acquisition and ingestion module for early disease prediction datasets."""

import os
from pathlib import Path
from typing import Tuple, Optional
import urllib.request
import pandas as pd

from src.config import (
    RAW_DATA_DIR,
    PIMA_DATASET_URL,
    PIMA_COLUMN_NAMES,
)

PIMA_CSV_PATH = RAW_DATA_DIR / "diabetes.csv"

def download_pima_dataset(force: bool = False) -> Path:
    """Download the benchmark PIMA Indians Diabetes dataset from authoritative source.

    The dataset originates from the National Institute of Diabetes and Digestive and
    Kidney Diseases (NIDDK) and is distributed via UCI ML Repository.
    """
    if PIMA_CSV_PATH.exists() and not force:
        print(f"[DataLoader] Using cached dataset at: {PIMA_CSV_PATH}")
        return PIMA_CSV_PATH

    print(f"[DataLoader] Downloading PIMA dataset from: {PIMA_DATASET_URL}")
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    try:
        req = urllib.request.Request(
            PIMA_DATASET_URL,
            headers={"User-Agent": "Mozilla/5.0 (EarlyDiseasePrediction/1.0)"},
        )
        with urllib.request.urlopen(req) as response, open(PIMA_CSV_PATH, "wb") as out_file:
            out_file.write(response.read())
        print(f"[DataLoader] Successfully saved dataset to: {PIMA_CSV_PATH}")
    except Exception as e:
        # Fallback to secondary mirror if github raw has network issue
        alt_url = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
        print(f"[DataLoader] Primary URL failed ({e}), attempting fallback mirror: {alt_url}")
        req = urllib.request.Request(
            alt_url,
            headers={"User-Agent": "Mozilla/5.0 (EarlyDiseasePrediction/1.0)"},
        )
        with urllib.request.urlopen(req) as response, open(PIMA_CSV_PATH, "wb") as out_file:
            out_file.write(response.read())
        print(f"[DataLoader] Downloaded from fallback to: {PIMA_CSV_PATH}")

    # Verify and format headers
    df = pd.read_csv(PIMA_CSV_PATH, header=None if _has_no_header(PIMA_CSV_PATH) else 0)
    if df.shape[1] == 9:
        df.columns = PIMA_COLUMN_NAMES
        df.to_csv(PIMA_CSV_PATH, index=False)
        print(f"[DataLoader] Verified dataset shape: {df.shape[0]} rows, {df.shape[1]} columns.")
    else:
        raise ValueError(f"Unexpected dataset dimensions: {df.shape}")

    return PIMA_CSV_PATH

def _has_no_header(csv_path: Path) -> bool:
    """Check if the first row is numerical data rather than column headers."""
    try:
        first_line = pd.read_csv(csv_path, nrows=1, header=None).iloc[0, 0]
        float(first_line)
        return True
    except (ValueError, TypeError):
        return False

def load_diabetes_data(force_download: bool = False) -> pd.DataFrame:
    """Load the diabetes dataset into a pandas DataFrame, downloading if not present."""
    if not PIMA_CSV_PATH.exists() or force_download:
        download_pima_dataset(force=force_download)

    df = pd.read_csv(PIMA_CSV_PATH)
    # Ensure correct column naming
    if list(df.columns) != PIMA_COLUMN_NAMES and df.shape[1] == 9:
        df.columns = PIMA_COLUMN_NAMES
    return df

if __name__ == "__main__":
    df = load_diabetes_data()
    print("\nDataset Summary:")
    print(df.info())
    print("\nClass distribution (Outcome):")
    print(df["Outcome"].value_counts(normalize=True).rename({0: "Non-Diabetic", 1: "Diabetic"}))
