"""Explainable AI (XAI) module using SHAP for global and patient-level clinical interpretability."""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

class ClinicalRiskExplainer:
    """Wrapper around SHAP to provide clinical feature attributions for disease prediction."""

    def __init__(self, model: Any, feature_names: List[str], background_data: Optional[np.ndarray] = None):
        self.model = model
        self.feature_names = feature_names
        self.background_data = background_data

        # Determine appropriate explainer based on model type
        base_estimator = getattr(model, "estimator", model)
        try:
            self.explainer = shap.TreeExplainer(base_estimator)
        except Exception:
            # Fallback to Kernel/Exact Explainer if tree explainer does not apply
            if background_data is not None:
                self.explainer = shap.Explainer(base_estimator.predict_proba, background_data)
            else:
                self.explainer = shap.Explainer(base_estimator)

    def explain_patient(self, patient_features: np.ndarray) -> Dict[str, Any]:
        """Generate patient-specific feature attribution breakdown.

        patient_features: 1D array of length N_features or 2D array of shape (1, N_features).
        """
        arr = np.array(patient_features).reshape(1, -1)
        shap_values = self.explainer.shap_values(arr)

        # Handle binary classification output format differences in SHAP
        if isinstance(shap_values, list):
            # Two arrays: class 0 and class 1
            vals = shap_values[1][0]
        elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
            vals = shap_values[0, :, 1]
        elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 2:
            vals = shap_values[0]
        else:
            vals = np.array(shap_values).flatten()

        expected_val = self.explainer.expected_value
        if isinstance(expected_val, (list, np.ndarray)):
            base_risk = float(expected_val[-1])
        else:
            base_risk = float(expected_val)

        contributions = []
        for name, value, shap_val in zip(self.feature_names, arr[0], vals):
            contributions.append({
                "feature": name,
                "feature_value": float(value),
                "shap_impact": float(shap_val),
                "direction": "Risk Escalator" if shap_val > 0 else "Protective Factor",
            })

        # Sort by absolute magnitude of impact
        contributions.sort(key=lambda x: abs(x["shap_impact"]), reverse=True)

        return {
            "base_value": base_risk,
            "feature_contributions": contributions,
        }

    def generate_patient_waterfall_plot(
        self,
        patient_features: np.ndarray,
        output_path: Optional[str] = None,
    ) -> plt.Figure:
        """Create a visual waterfall bar plot showing positive and negative risk contributors."""
        explanation = self.explain_patient(patient_features)
        contribs = explanation["feature_contributions"][:8]  # Top 8 factors

        features = [c["feature"] for c in contribs]
        impacts = [c["shap_impact"] for c in contribs]
        colors = ["#e63946" if imp > 0 else "#2a9d8f" for imp in impacts]

        fig, ax = plt.subplots(figsize=(8, 4.5))
        y_pos = np.arange(len(features))
        ax.barh(y_pos, impacts, color=colors, align="center", alpha=0.85)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(features)
        ax.invert_yaxis()
        ax.axvline(0, color="gray", linestyle="--", linewidth=0.8)
        ax.set_xlabel("SHAP Impact on Disease Log-Odds (Red = Increases Risk, Teal = Decreases Risk)")
        ax.set_title("Patient-Specific Clinical Biomarker Attribution", fontsize=12, fontweight="bold")
        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150)

        return fig
