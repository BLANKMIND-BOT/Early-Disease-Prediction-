"""Configuration parameters, paths, and clinical constants for Early Disease Prediction."""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# PIMA Indians Diabetes Dataset configuration
# Authoritative NIDDK dataset mirrored from UCI Machine Learning Repository
PIMA_DATASET_URL = (
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
)

PIMA_COLUMN_NAMES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome",
]

# Clinical features where a value of 0 is biologically invalid and denotes missing data
PIMA_ZERO_IS_MISSING = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]

# Normal/Reference clinical ranges for explanation & alerting
CLINICAL_REFERENCE_RANGES = {
    "Glucose": {
        "unit": "mg/dL",
        "normal_min": 70,
        "normal_max": 99,
        "prediabetes_max": 125,
        "high_risk": 126,
    },
    "BloodPressure": {
        "unit": "mm Hg (diastolic)",
        "normal_min": 60,
        "normal_max": 80,
        "high_risk": 90,
    },
    "BMI": {
        "unit": "kg/m²",
        "normal_min": 18.5,
        "normal_max": 24.9,
        "overweight_max": 29.9,
        "obese": 30.0,
    },
    "Insulin": {
        "unit": "μU/mL",
        "normal_min": 16,
        "normal_max": 166,
    },
    "SkinThickness": {
        "unit": "mm",
        "normal_min": 10,
        "normal_max": 40,
    },
}

# Supported disease types for multi-disease extensibility
SUPPORTED_DISEASES = {
    "diabetes_v1": {
        "name": "Type 2 Diabetes Mellitus (T2DM)",
        "status": "active",
        "model_file": MODELS_DIR / "diabetes_best_model.joblib",
        "metadata_file": MODELS_DIR / "diabetes_metadata.json",
    },
    "cardiovascular": {
        "name": "Cardiovascular Disease (CVD)",
        "status": "planned",
        "dataset": "UCI Cleveland / Framingham",
    },
    "chronic_kidney": {
        "name": "Chronic Kidney Disease (CKD)",
        "status": "planned",
        "dataset": "UCI CKD",
    },
    "breast_cancer": {
        "name": "Breast Cancer Risk",
        "status": "planned",
        "dataset": "WDBC",
    },
}
