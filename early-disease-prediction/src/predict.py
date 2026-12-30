"""Command-line inference script for Early Disease Risk Stratification."""

import sys
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

from src.config import SUPPORTED_DISEASES

def run_sample_predictions():
    model_path = SUPPORTED_DISEASES["diabetes_v1"]["model_file"]
    if not model_path.exists():
        print(f"Model file not found at {model_path}. Please run train first.")
        return

    pkg = joblib.load(model_path)
    pipe = pkg["preprocessing_pipeline"]
    model = pkg["calibrated_model"]
    explainer = pkg["explainer"]

    sample_patients = [
        {
            "name": "Patient A (Healthy / Low Risk)",
            "data": {
                "Pregnancies": 1,
                "Glucose": 85,
                "BloodPressure": 68,
                "SkinThickness": 20,
                "Insulin": 60,
                "BMI": 21.8,
                "DiabetesPedigreeFunction": 0.22,
                "Age": 26,
            },
        },
        {
            "name": "Patient B (Metabolic Syndrome / Borderline)",
            "data": {
                "Pregnancies": 3,
                "Glucose": 115,
                "BloodPressure": 82,
                "SkinThickness": 32,
                "Insulin": 135,
                "BMI": 29.5,
                "DiabetesPedigreeFunction": 0.45,
                "Age": 44,
            },
        },
        {
            "name": "Patient C (High Risk / Early Pathology)",
            "data": {
                "Pregnancies": 5,
                "Glucose": 172,
                "BloodPressure": 92,
                "SkinThickness": 38,
                "Insulin": 220,
                "BMI": 36.5,
                "DiabetesPedigreeFunction": 0.88,
                "Age": 54,
            },
        },
    ]

    print("\n" + "=" * 70)
    print("EARLY DISEASE PREDICTION - CLINICAL SAMPLE INFERENCE")
    print("=" * 70)

    for pt in sample_patients:
        df = pd.DataFrame([pt["data"]])
        proc = pipe.transform(df)
        prob = float(model.predict_proba(proc)[0, 1])

        if prob < 0.25:
            badge = "🟢 LOW RISK"
        elif prob < 0.50:
            badge = "🟡 MODERATE RISK"
        else:
            badge = "🔴 HIGH RISK"

        print(f"\nProfile: {pt['name']}")
        print(f"Biomarkers: Glucose={pt['data']['Glucose']} mg/dL | BMI={pt['data']['BMI']} | BP={pt['data']['BloodPressure']} mmHg | Age={pt['data']['Age']}")
        print(f"Calibrated Risk Score: {prob * 100:.1f}%  [{badge}]")

        # Explain top 3 drivers
        exp = explainer.explain_patient(proc[0])
        top_factors = exp["feature_contributions"][:3]
        print("Key Physiological Drivers:")
        for factor in top_factors:
            sign = "+" if factor["shap_impact"] > 0 else "-"
            print(f"   • {factor['feature']} (value: {factor['feature_value']:.2f}): {sign}{abs(factor['shap_impact']):.3f} log-odds impact [{factor['direction']}]")

    print("\n" + "=" * 70)

if __name__ == "__main__":
    run_sample_predictions()
