"""Model definitions and calibration routines for early diabetes prediction."""

from typing import Dict, Any, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

def get_candidate_models(scale_pos_weight: float = 1.86, random_state: int = 42) -> Dict[str, Any]:
    """Instantiate candidate machine learning classifiers for clinical risk prediction.

    scale_pos_weight default ~ (1 - 0.35) / 0.35 = 1.86 for Pima diabetes prevalence.
    """
    models = {
        "LogisticRegression": LogisticRegression(
            C=0.5,
            class_weight="balanced",
            max_iter=1000,
            random_state=random_state,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=150,
            max_depth=5,
            min_samples_split=6,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=random_state,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=120,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=random_state,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            num_leaves=15,
            class_weight="balanced",
            verbosity=-1,
            random_state=random_state,
        ),
    }
    return models

def calibrate_model(
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    method: str = "sigmoid",
    cv: int = 5,
) -> CalibratedClassifierCV:
    """Apply Platt scaling (sigmoid) or isotonic regression to calibrate predicted probabilities via CV."""
    calibrator = CalibratedClassifierCV(estimator=model, method=method, cv=cv)
    calibrator.fit(X_train, y_train)
    return calibrator
