"""Streamlit Clinical Decision Support System (CDSS) for Early Disease Prediction."""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from src.config import (
    MODELS_DIR,
    CLINICAL_REFERENCE_RANGES,
    SUPPORTED_DISEASES,
)

st.set_page_config(
    page_title="Early Disease Prediction System (CDSS)",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

@st.cache_resource
def load_diabetes_artifacts():
    model_path = SUPPORTED_DISEASES["diabetes_v1"]["model_file"]
    meta_path = SUPPORTED_DISEASES["diabetes_v1"]["metadata_file"]

    if not model_path.exists() or not meta_path.exists():
        return None, None

    model_pkg = joblib.load(model_path)
    with open(meta_path, "r") as f:
        metadata = json.load(f)

    return model_pkg, metadata

def get_risk_badge(prob: float) -> tuple[str, str, str]:
    if prob < 0.25:
        return "LOW RISK", "#2a9d8f", "Routine monitoring and annual preventative screening recommended."
    elif prob < 0.50:
        return "MODERATE / ELEVATED RISK", "#e76f51", "Confirmatory HbA1c / Oral Glucose Tolerance Test (OGTT) and structured lifestyle interventions recommended."
    else:
        return "HIGH RISK", "#d90429", "Immediate clinical evaluation, diagnostic confirmation, and metabolic management required."

def main():
    # Sidebar
    st.sidebar.title("🩺 MediPredict CDSS")
    st.sidebar.caption("Calibrated Early Disease Risk Stratification")

    selected_disease = st.sidebar.selectbox(
        "Disease Screening Module",
        options=list(SUPPORTED_DISEASES.keys()),
        format_func=lambda k: SUPPORTED_DISEASES[k]["name"],
        index=0,
    )

    if selected_disease != "diabetes_v1":
        st.title(f"🩺 {SUPPORTED_DISEASES[selected_disease]['name']}")
        st.info(
            f"ℹ️ **Phase 2 Expansion**: The **{SUPPORTED_DISEASES[selected_disease]['name']}** screening engine is queued for development using {SUPPORTED_DISEASES[selected_disease].get('dataset', 'clinical cohorts')}.\n\n"
            f"Currently active module: **Type 2 Diabetes Mellitus (v1.0)**."
        )
        return

    model_pkg, metadata = load_diabetes_artifacts()
    if model_pkg is None:
        st.error("Model artifacts not found! Please run `./run.sh train` first.")
        return

    st.title("🩺 Early Type 2 Diabetes Prediction & Clinical Explainability")
    st.markdown(
        "A calibrated, explainable clinical decision-support pipeline evaluating chronic disease onset risk "
        "using patient biomarkers and demographic profiles."
    )

    tabs = st.tabs([
        "🔬 Patient Risk Assessment",
        "🔮 Counterfactual 'What-If' Simulation",
        "📊 Model Benchmarks & Decision Curves",
        "🌐 Multi-Disease Roadmap",
    ])

    # Preset archetypes for quick clinician demonstration
    archetypes = {
        "Custom Input": None,
        "Healthy Adult (Low Risk)": {
            "Pregnancies": 1,
            "Glucose": 88,
            "BloodPressure": 68,
            "SkinThickness": 20,
            "Insulin": 65,
            "BMI": 22.4,
            "DiabetesPedigreeFunction": 0.24,
            "Age": 28,
        },
        "Metabolic Syndrome / Pre-diabetic (Moderate Risk)": {
            "Pregnancies": 3,
            "Glucose": 118,
            "BloodPressure": 82,
            "SkinThickness": 32,
            "Insulin": 140,
            "BMI": 29.8,
            "DiabetesPedigreeFunction": 0.48,
            "Age": 45,
        },
        "Undiagnosed High Risk (Early Pathology)": {
            "Pregnancies": 5,
            "Glucose": 168,
            "BloodPressure": 92,
            "SkinThickness": 38,
            "Insulin": 210,
            "BMI": 36.2,
            "DiabetesPedigreeFunction": 0.85,
            "Age": 52,
        },
    }

    # Tab 1: Patient Risk Assessment
    with tabs[0]:
        st.subheader("1. Patient Clinical Profile")

        selected_archetype = st.selectbox("Load Clinical Profile Preset:", options=list(archetypes.keys()))
        preset_vals = archetypes[selected_archetype]

        col1, col2, col3 = st.columns(3)

        with col1:
            glucose = st.number_input(
                "Fasting Plasma Glucose (mg/dL)",
                min_value=40.0,
                max_value=300.0,
                value=float(preset_vals["Glucose"] if preset_vals else 115.0),
                help="Reference: Normal < 100 mg/dL | Impaired (Pre-diabetes): 100-125 | Diabetes: ≥ 126",
            )
            bp = st.number_input(
                "Diastolic Blood Pressure (mm Hg)",
                min_value=40.0,
                max_value=150.0,
                value=float(preset_vals["BloodPressure"] if preset_vals else 76.0),
                help="Reference: Normal < 80 mm Hg | Stage 1 Hypertension: 80-89 | Stage 2: ≥ 90",
            )
            age = st.number_input(
                "Age (years)",
                min_value=18,
                max_value=100,
                value=int(preset_vals["Age"] if preset_vals else 42),
            )

        with col2:
            bmi = st.number_input(
                "Body Mass Index (BMI, kg/m²)",
                min_value=14.0,
                max_value=60.0,
                value=float(preset_vals["BMI"] if preset_vals else 28.5),
                help="Reference: Normal 18.5-24.9 | Overweight 25-29.9 | Obese ≥ 30",
            )
            insulin = st.number_input(
                "2-Hour Serum Insulin (μU/mL)",
                min_value=0.0,
                max_value=850.0,
                value=float(preset_vals["Insulin"] if preset_vals else 110.0),
                help="Reference: 16 - 166 μU/mL (Enter 0 if not measured; will be imputed)",
            )
            dpf = st.number_input(
                "Diabetes Pedigree Function (DPF)",
                min_value=0.05,
                max_value=2.50,
                value=float(preset_vals["DiabetesPedigreeFunction"] if preset_vals else 0.45),
                help="Scores genetic likelihood based on ancestral diabetes history",
            )

        with col3:
            pregnancies = st.number_input(
                "Pregnancies (gravidity)",
                min_value=0,
                max_value=20,
                value=int(preset_vals["Pregnancies"] if preset_vals else 2),
            )
            skin_thickness = st.number_input(
                "Triceps Skinfold Thickness (mm)",
                min_value=0.0,
                max_value=100.0,
                value=float(preset_vals["SkinThickness"] if preset_vals else 28.0),
                help="Enter 0 if unmeasured (will be imputed via clinical KNN)",
            )

        # Assemble input DataFrame
        patient_raw_df = pd.DataFrame([{
            "Pregnancies": pregnancies,
            "Glucose": glucose,
            "BloodPressure": bp,
            "SkinThickness": skin_thickness,
            "Insulin": insulin,
            "BMI": bmi,
            "DiabetesPedigreeFunction": dpf,
            "Age": age,
        }])

        st.markdown("---")

        # Prediction and scoring
        prep_pipe = model_pkg["preprocessing_pipeline"]
        calibrated_model = model_pkg["calibrated_model"]
        explainer = model_pkg["explainer"]

        patient_proc = prep_pipe.transform(patient_raw_df)
        pred_prob = float(calibrated_model.predict_proba(patient_proc)[0, 1])

        badge_label, badge_color, recommendation = get_risk_badge(pred_prob)

        res_col1, res_col2 = st.columns([1, 2])

        with res_col1:
            st.markdown("### Risk Stratification")
            st.markdown(
                f"""
                <div style="background-color: {badge_color}; color: white; padding: 18px; border-radius: 10px; text-align: center;">
                    <h4 style="margin:0;">PREDICTED RISK</h4>
                    <h1 style="margin:5px 0; font-size: 42px;">{pred_prob * 100:.1f}%</h1>
                    <span style="font-weight: bold; font-size: 16px;">{badge_label}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write("")
            st.info(f"**Clinical Next Step:**\n\n{recommendation}")

        with res_col2:
            st.markdown("### Physiological Driver Attribution (SHAP XAI)")
            fig = explainer.generate_patient_waterfall_plot(patient_proc[0])
            st.pyplot(fig)
            plt.close(fig)

        # Detailed biomarker impact table
        st.markdown("#### Clinical Biomarker Impact Details")
        exp_details = explainer.explain_patient(patient_proc[0])
        impact_df = pd.DataFrame(exp_details["feature_contributions"])
        impact_df["shap_impact"] = impact_df["shap_impact"].round(4)
        impact_df["feature_value"] = impact_df["feature_value"].round(2)
        st.dataframe(impact_df, use_container_width=True)

    # Tab 2: Counterfactual What-If Simulation
    with tabs[1]:
        st.subheader("2. Preventative Intervention & Counterfactual Simulator")
        st.markdown(
            "Model the therapeutic impact of targeted lifestyle or pharmacological changes on this patient's risk profile."
        )

        sim_col1, sim_col2 = st.columns(2)

        with sim_col1:
            st.markdown("#### Modify Intervention Targets")
            cf_glucose = st.slider(
                "Target Fasting Glucose (mg/dL)",
                min_value=70.0,
                max_value=200.0,
                value=float(min(glucose, 95.0)),
                step=1.0,
            )
            cf_bmi = st.slider(
                "Target BMI (kg/m²)",
                min_value=18.5,
                max_value=40.0,
                value=float(min(bmi, 24.5)),
                step=0.5,
            )
            cf_bp = st.slider(
                "Target Diastolic BP (mm Hg)",
                min_value=60.0,
                max_value=110.0,
                value=float(min(bp, 75.0)),
                step=1.0,
            )

        with sim_col2:
            st.markdown("#### Projected Risk Comparison")
            cf_raw_df = patient_raw_df.copy()
            cf_raw_df["Glucose"] = cf_glucose
            cf_raw_df["BMI"] = cf_bmi
            cf_raw_df["BloodPressure"] = cf_bp

            cf_proc = prep_pipe.transform(cf_raw_df)
            cf_prob = float(calibrated_model.predict_proba(cf_proc)[0, 1])

            risk_delta = (cf_prob - pred_prob) * 100

            st.metric(
                label="Baseline Predicted Risk",
                value=f"{pred_prob * 100:.1f}%",
            )
            st.metric(
                label="Intervention Post-Risk",
                value=f"{cf_prob * 100:.1f}%",
                delta=f"{risk_delta:.1f}% risk reduction" if risk_delta < 0 else f"+{risk_delta:.1f}% increase",
                delta_color="inverse",
            )

            cf_badge, cf_color, cf_rec = get_risk_badge(cf_prob)
            st.markdown(
                f"<div style='padding: 10px; border-left: 4px solid {cf_color}; background-color: #f8f9fa;'>"
                f"<strong>Projected Category:</strong> {cf_badge}<br>{cf_rec}</div>",
                unsafe_allow_html=True,
            )

    # Tab 3: Model Benchmarks & Decision Curves
    with tabs[2]:
        st.subheader("3. Model Validation, Calibration & Decision Curve Analysis")

        b_col1, b_col2 = st.columns([1, 1])

        with b_col1:
            st.markdown("#### Cross-Validated Algorithm Benchmark")
            bench_df = pd.DataFrame(metadata["benchmark_summary"]).T
            bench_df.index.name = "Classifier"
            st.dataframe(bench_df.style.highlight_max(subset=["test_roc_auc"], color="#c7f9cc"), use_container_width=True)

            st.markdown("#### Champion Model Test Metrics (Held-out Set)")
            champ_metrics = metadata["champion_test_metrics"]
            m_col1, m_col2, m_col3 = st.columns(3)
            m_col1.metric("ROC-AUC", f"{champ_metrics['roc_auc']:.3f}")
            m_col2.metric("PR-AUC", f"{champ_metrics['pr_auc']:.3f}")
            m_col3.metric("Brier Score (Calibration)", f"{champ_metrics['brier_score']:.3f}")

            m_col4, m_col5, m_col6 = st.columns(3)
            m_col4.metric("Sensitivity (Recall)", f"{champ_metrics['sensitivity_recall']*100:.1f}%")
            m_col5.metric("Specificity", f"{champ_metrics['specificity']*100:.1f}%")
            m_col6.metric("F1-Score", f"{champ_metrics['f1_score']:.3f}")

        with b_col2:
            st.markdown("#### Decision Curve Analysis (Clinical Net Benefit)")
            dca = metadata["decision_curve_analysis"]
            dca_df = pd.DataFrame({
                "Threshold Probability": dca["thresholds"],
                "Model Net Benefit": dca["model_net_benefit"],
                "Treat All Policy": dca["treat_all_net_benefit"],
                "Treat None Policy": dca["treat_none_net_benefit"],
            }).set_index("Threshold Probability")

            st.line_chart(dca_df)
            st.caption(
                "Decision Curve Analysis shows that utilizing the calibrated model delivers a superior clinical net benefit "
                "across screening thresholds between 10% and 65% compared to treat-all or treat-none strategies."
            )

    # Tab 4: Multi-Disease Roadmap
    with tabs[3]:
        st.subheader("4. Multi-Disease Expansion Roadmap")
        st.markdown(
            "The architecture is designed with modular pipelines to support comprehensive multi-organ chronic disease prediction."
        )

        roadmap_data = [
            {
                "Disease Target": "Type 2 Diabetes Mellitus (T2DM)",
                "Status": "✅ Completed (v1.0 Active)",
                "Benchmark Dataset": "NIDDK / PIMA Indians (768 cohort)",
                "Key Biomarkers": "Glucose, Insulin, BMI, Blood Pressure, DPF",
            },
            {
                "Disease Target": "Cardiovascular Disease (CVD)",
                "Status": "⏳ Scheduled (Phase 2)",
                "Benchmark Dataset": "UCI Cleveland Heart Disease & Framingham",
                "Key Biomarkers": "Systolic/Diastolic BP, Total/HDL Cholesterol, ECG, Resting HR",
            },
            {
                "Disease Target": "Chronic Kidney Disease (CKD)",
                "Status": "⏳ Scheduled (Phase 2)",
                "Benchmark Dataset": "UCI CKD (400 records, 24 attributes)",
                "Key Biomarkers": "Serum Creatinine, Blood Urea, Albumin, eGFR, Specific Gravity",
            },
            {
                "Disease Target": "Malignancy / Breast Cancer",
                "Status": "⏳ Scheduled (Phase 3)",
                "Benchmark Dataset": "Wisconsin Diagnostic Breast Cancer (WDBC)",
                "Key Biomarkers": "Cellular nucleus radius, concavity, texture parameters",
            },
        ]

        st.table(pd.DataFrame(roadmap_data))

if __name__ == "__main__":
    main()
