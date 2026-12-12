
from pathlib import Path

import numpy as np
import pandas as pd
import joblib


MODEL_PATH = Path("models/hillstrom_model_bundle.joblib")


def load_hillstrom_models():
    """Load trained Hillstrom uplift models."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Hillstrom model bundle not found: {MODEL_PATH}"
        )

    bundle = joblib.load(MODEL_PATH)
    print("Hillstrom models loaded successfully!")

    return bundle


def predict_hillstrom_uplift(customer_data, model_name, bundle):
    """
    Calculate predicted treatment effect for Hillstrom customers.
    """

    feature_columns = bundle["feature_columns"]

    # Convert input into a DataFrame
    X = pd.DataFrame(customer_data, columns=feature_columns)

    # Transform customer features
    X_processed = bundle["preprocessor"].transform(X)

    if model_name == "s_learner":

        model = bundle["s_learner"]

        X_treated = np.column_stack(
            [X_processed, np.ones(X_processed.shape[0])]
        )

        X_control = np.column_stack(
            [X_processed, np.zeros(X_processed.shape[0])]
        )

        treated_probability = model.predict_proba(X_treated)[:, 1]
        control_probability = model.predict_proba(X_control)[:, 1]

        uplift = treated_probability - control_probability

    elif model_name == "t_learner":

        treatment_model = bundle["t_learner_treatment"]
        control_model = bundle["t_learner_control"]

        treated_probability = treatment_model.predict_proba(
            X_processed
        )[:, 1]

        control_probability = control_model.predict_proba(
            X_processed
        )[:, 1]

        uplift = treated_probability - control_probability

    elif model_name == "x_learner":

        treated_effect = bundle["x_learner_treated_effect"]
        control_effect = bundle["x_learner_control_effect"]

        tau1 = treated_effect.predict(X_processed)
        tau0 = control_effect.predict(X_processed)

        treatment_weight = bundle["treatment_weight"]

        uplift = (
            treatment_weight * tau0
            + (1 - treatment_weight) * tau1
        )

    else:
        raise ValueError(
            "Invalid model. Choose s_learner, t_learner or x_learner."
        )

    return np.asarray(uplift).tolist()
