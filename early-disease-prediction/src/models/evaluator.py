"""Clinical evaluation framework for disease risk prediction models.

Includes discrimination (ROC-AUC, PR-AUC), clinical diagnostic utility
(Sensitivity, Specificity, F1), probabilistic calibration (Brier Score),
and Decision Curve Analysis (DCA) Net Benefit.
"""

from typing import Dict, Any, List
import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
    confusion_matrix,
)

def evaluate_model_performance(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compute comprehensive clinical evaluation metrics."""
    y_pred = (y_pred_proba >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    metrics = {
        "roc_auc": float(roc_auc_score(y_true, y_pred_proba)),
        "pr_auc": float(average_precision_score(y_true, y_pred_proba)),
        "brier_score": float(brier_score_loss(y_true, y_pred_proba)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "sensitivity_recall": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": {
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
        },
    }
    return metrics

def calculate_decision_curve(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    thresholds: np.ndarray = np.linspace(0.05, 0.80, 16),
) -> Dict[str, List[float]]:
    """Compute Decision Curve Analysis (DCA) Net Benefit across clinical risk thresholds.

    Net Benefit = (TP / N) - (FP / N) * [p_t / (1 - p_t)]
    """
    n = len(y_true)
    prevalence = np.mean(y_true)

    model_net_benefit = []
    treat_all_net_benefit = []
    treat_none_net_benefit = []

    for pt in thresholds:
        y_pred = (y_pred_proba >= pt).astype(int)
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))

        # Weight penalty for false positives
        weight = pt / (1.0 - pt)
        nb = (tp / n) - (fp / n) * weight
        model_net_benefit.append(float(nb))

        # Treat all policy: everyone is treated (TP = all positives, FP = all negatives)
        all_tp = np.sum(y_true == 1)
        all_fp = np.sum(y_true == 0)
        treat_all_nb = (all_tp / n) - (all_fp / n) * weight
        treat_all_net_benefit.append(float(treat_all_nb))

        # Treat none policy
        treat_none_net_benefit.append(0.0)

    return {
        "thresholds": [round(float(t), 3) for t in thresholds],
        "model_net_benefit": [round(v, 4) for v in model_net_benefit],
        "treat_all_net_benefit": [round(v, 4) for v in treat_all_net_benefit],
        "treat_none_net_benefit": treat_none_net_benefit,
    }
