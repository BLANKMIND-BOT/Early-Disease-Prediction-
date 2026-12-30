"""Training, model comparison, probability calibration, and serialization pipeline."""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score

from src.config import (
    MODELS_DIR,
    PIMA_COLUMN_NAMES,
    SUPPORTED_DISEASES,
)
from src.data_loader import load_diabetes_data
from src.preprocessing import build_preprocessing_pipeline, get_feature_names
from src.models.diabetes_model import get_candidate_models, calibrate_model
from src.models.evaluator import evaluate_model_performance, calculate_decision_curve
from src.explainability import ClinicalRiskExplainer

def run_training_pipeline() -> dict:
    print("=" * 60)
    print("EARLY DISEASE PREDICTION - TRAINING & BENCHMARK PIPELINE")
    print("=" * 60)

    # 1. Load Data
    df = load_diabetes_data()
    raw_feature_cols = [c for c in df.columns if c != "Outcome"]
    X = df[raw_feature_cols]
    y = df["Outcome"].values

    print(f"\n[1/6] Dataset Loaded: {X.shape[0]} patients, {X.shape[1]} raw clinical features.")
    print(f"      Diabetic prevalence: {np.mean(y)*100:.1f}%")

    # 2. Leakage-safe Train / Test Split
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print(f"[2/6] Split data: {len(X_train_raw)} train samples, {len(X_test_raw)} held-out test samples.")

    # 3. Fit Preprocessing Pipeline (zero data leakage)
    prep_pipeline = build_preprocessing_pipeline(n_neighbors=5, add_ratios=True)
    prep_pipeline.fit(X_train_raw)

    X_train_proc = prep_pipeline.transform(X_train_raw)
    X_test_proc = prep_pipeline.transform(X_test_raw)

    feature_names = get_feature_names(raw_feature_cols, add_ratios=True)
    print(f"[3/6] Preprocessing fit complete. Total transformed features: {len(feature_names)}")

    # 4. Benchmark Candidate Classifiers
    scale_pos = (len(y_train) - np.sum(y_train)) / np.sum(y_train)
    candidates = get_candidate_models(scale_pos_weight=scale_pos, random_state=42)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    benchmark_results = {}
    fitted_models = {}

    print("\n[4/6] Cross-Validating and Benchmarking Candidates...")
    for name, model in candidates.items():
        # 5-fold CV on ROC-AUC
        cv_scores = cross_val_score(model, X_train_proc, y_train, cv=cv, scoring="roc_auc")
        
        # Fit with 5-fold cross-validation calibration
        calibrated = calibrate_model(model, X_train_proc, y_train, method="sigmoid", cv=5)

        # Evaluate on Held-out Test Set
        y_test_probs = calibrated.predict_proba(X_test_proc)[:, 1]
        metrics = evaluate_model_performance(y_test, y_test_probs, threshold=0.45)

        benchmark_results[name] = {
            "cv_roc_auc_mean": round(float(np.mean(cv_scores)), 4),
            "cv_roc_auc_std": round(float(np.std(cv_scores)), 4),
            "test_roc_auc": round(metrics["roc_auc"], 4),
            "test_pr_auc": round(metrics["pr_auc"], 4),
            "test_brier_score": round(metrics["brier_score"], 4),
            "test_sensitivity": round(metrics["sensitivity_recall"], 4),
            "test_specificity": round(metrics["specificity"], 4),
            "test_f1": round(metrics["f1_score"], 4),
        }
        fitted_models[name] = calibrated

        print(f"  -> {name:18s} | CV ROC-AUC: {np.mean(cv_scores):.3f} (±{np.std(cv_scores):.3f}) | Test ROC-AUC: {metrics['roc_auc']:.3f} | Brier: {metrics['brier_score']:.3f}")

    # 5. Select Champion Model
    best_model_name = max(benchmark_results.keys(), key=lambda k: benchmark_results[k]["test_roc_auc"])
    final_calibrated_champion = fitted_models[best_model_name]
    print(f"\n[5/6] Champion Model Selected: {best_model_name}")

    # Train raw model instance on full train set for SHAP TreeExplainer
    champion_raw = get_candidate_models(scale_pos_weight=scale_pos, random_state=42)[best_model_name]
    champion_raw.fit(X_train_proc, y_train)

    # Final test evaluation & Decision Curve Analysis
    final_test_probs = final_calibrated_champion.predict_proba(X_test_proc)[:, 1]
    final_metrics = evaluate_model_performance(y_test, final_test_probs, threshold=0.45)
    dca_curve = calculate_decision_curve(y_test, final_test_probs)

    # 6. Initialize SHAP Explainer
    print("[6/6] Computing SHAP explainability artifacts...")
    explainer = ClinicalRiskExplainer(
        model=champion_raw,
        feature_names=feature_names,
        background_data=X_train_proc[:100],
    )

    # Serialize artifacts
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    artifact_package = {
        "model_name": best_model_name,
        "calibrated_model": final_calibrated_champion,
        "raw_model": champion_raw,
        "explainer": explainer,
        "preprocessing_pipeline": prep_pipeline,
        "feature_names": feature_names,
        "raw_feature_cols": raw_feature_cols,
    }

    model_save_path = SUPPORTED_DISEASES["diabetes_v1"]["model_file"]
    joblib.dump(artifact_package, model_save_path)
    print(f"      Saved model artifact package to: {model_save_path}")

    metadata = {
        "disease": "Type 2 Diabetes Mellitus",
        "version": "1.0",
        "champion_model": best_model_name,
        "features": feature_names,
        "raw_features": raw_feature_cols,
        "benchmark_summary": benchmark_results,
        "champion_test_metrics": final_metrics,
        "decision_curve_analysis": dca_curve,
    }

    metadata_path = SUPPORTED_DISEASES["diabetes_v1"]["metadata_file"]
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"      Saved clinical metadata & DCA to: {metadata_path}")

    print("\nTraining & evaluation completed successfully!")
    return metadata

if __name__ == "__main__":
    run_training_pipeline()
