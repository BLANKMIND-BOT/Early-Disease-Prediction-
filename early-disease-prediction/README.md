# Early Disease Prediction System (v1.0 - Type 2 Diabetes & Multi-Disease Framework)

A calibrated, explainable Clinical Decision Support System (CDSS) for proactive chronic disease risk stratification using machine learning on health biomarkers and clinical data.

---

## 🌟 Key Capabilities
- **Leakage-Free Preprocessing**: Automated handling of non-physiological zeros (imputation via clinical KNN), standard scaling, and clinical feature engineering (Glucose-Insulin ratios, Metabolic Load Index).
- **Benchmarked ML Ensembles**: Evaluated across Regularized Logistic Regression, Random Forest, LightGBM, and XGBoost with Platt probability calibration.
- **Explainable AI (XAI)**: SHAP (Shapley Additive exPlanations) generates exact patient-level waterfall plots and biomarker risk attribution.
- **Counterfactual "What-If" Simulation**: Models the therapeutic impact of targeted glucose, blood pressure, or weight interventions on individual patient prognosis.
- **Clinical Utility Metrics**: Evaluated with ROC-AUC (0.842), PR-AUC, Brier score (0.157), and Decision Curve Analysis (DCA) Net Benefit.
- **Multi-Disease Extensibility**: Structured architecture ready for expansion into Cardiovascular Disease (CVD), Chronic Kidney Disease (CKD), and Malignancy.

---

## 📂 Project Structure

```
early-disease-prediction/
├── .venv/                         # Local virtual environment
├── data/
│   ├── raw/
│   │   └── diabetes.csv          # Verified PIMA Indians Diabetes Dataset (NIDDK/UCI)
│   └── processed/
├── models/
│   ├── diabetes_best_model.joblib # Serialized champion model, preprocessing & explainer
│   └── diabetes_metadata.json    # Benchmark metrics, ROC-AUC, Brier score, DCA curves
├── src/
│   ├── config.py                 # Paths, clinical reference ranges, disease registry
│   ├── data_loader.py            # Automated dataset download & validation
│   ├── preprocessing.py          # Clinical imputation, scaling & feature engineering
│   ├── explainability.py         # SHAP TreeExplainer & waterfall generator
│   ├── predict.py                # Command-line sample inference runner
│   ├── train.py                  # End-to-end benchmark, calibration & training script
│   └── models/
│       ├── diabetes_model.py     # Classifiers and Platt calibration routines
│       └── evaluator.py          # ROC-AUC, Brier score, DCA calculation
├── app/
│   └── app.py                    # Interactive Streamlit clinical decision support app
├── run.sh                        # Convenience runner setting NixOS dynamic library paths
└── README.md
```

---

## 🚀 How to Run

### 1. Launch the Interactive Web Dashboard
Run the following command in the project directory:
```bash
./run.sh app
```
Then open your browser to **http://localhost:8501**.

### 2. Test CLI Sample Predictions
To evaluate sample patient archetypes (Healthy, Metabolic Syndrome, High Risk) with SHAP attribution in the terminal:
```bash
./run.sh python src/predict.py
```

### 3. Re-train & Benchmark Models
To execute a fresh train/validation benchmark across all models:
```bash
./run.sh train
```
