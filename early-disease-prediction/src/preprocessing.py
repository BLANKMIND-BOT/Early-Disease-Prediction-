"""Preprocessing and clinical feature engineering pipeline for health data."""

from typing import Tuple, List, Optional
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler

from src.config import PIMA_ZERO_IS_MISSING

class ClinicalFeatureEngineer(BaseEstimator, TransformerMixin):
    """Transformer that constructs clinically validated biomarker interaction features

    and replaces physiological zeros with NaNs.
    """

    def __init__(self, zero_as_missing_cols: Optional[List[str]] = None, add_ratios: bool = True):
        self.zero_as_missing_cols = zero_as_missing_cols or PIMA_ZERO_IS_MISSING
        self.add_ratios = add_ratios

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # Step 1: Replace non-physiological zeros with NaN
        for col in self.zero_as_missing_cols:
            if col in df.columns:
                df[col] = df[col].replace(0, np.nan)

        if self.add_ratios:
            # Step 2: Clinical composite features
            # Glucose-to-Insulin proxy for insulin resistance
            if "Glucose" in df.columns and "Insulin" in df.columns:
                df["Glucose_Insulin_Ratio"] = df["Glucose"] / (df["Insulin"] + 1e-5)

            # Cumulative metabolic load: Age * BMI interaction
            if "Age" in df.columns and "BMI" in df.columns:
                df["Metabolic_Load_Index"] = (df["Age"] * df["BMI"]) / 100.0

            # Insulin to BMI ratio (hyperinsulinemia marker)
            if "Insulin" in df.columns and "BMI" in df.columns:
                df["Insulin_BMI_Ratio"] = df["Insulin"] / (df["BMI"] + 1e-5)

            # High Blood Pressure flag indicator
            if "BloodPressure" in df.columns:
                df["Elevated_BP_Flag"] = (df["BloodPressure"] >= 80).astype(float)

        return df

def build_preprocessing_pipeline(
    n_neighbors: int = 5,
    add_ratios: bool = True,
) -> Pipeline:
    """Build a scikit-learn compatible preprocessing pipeline that includes

    clinical transformation, KNN-based biomarker imputation, and standard scaling.
    """
    pipeline = Pipeline(
        steps=[
            ("feature_engineer", ClinicalFeatureEngineer(add_ratios=add_ratios)),
            ("imputer", KNNImputer(n_neighbors=n_neighbors, weights="distance")),
            ("scaler", StandardScaler()),
        ]
    )
    return pipeline

def get_feature_names(
    raw_feature_names: List[str],
    add_ratios: bool = True,
) -> List[str]:
    """Get the names of all transformed features in deterministic order."""
    features = list(raw_feature_names)
    if add_ratios:
        engineered = [
            "Glucose_Insulin_Ratio",
            "Metabolic_Load_Index",
            "Insulin_BMI_Ratio",
            "Elevated_BP_Flag",
        ]
        features.extend(engineered)
    return features
