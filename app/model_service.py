
from pathlib import Path
import joblib
import numpy as np
import pandas as pd


MODEL_PATH = Path("models/criteo_model_bundle.joblib")


def load_criteo_models():
    """Load the trained Criteo models and preprocessing object."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Criteo model bundle not found: {MODEL_PATH}"
        )

    bundle = joblib.load(MODEL_PATH)
    print("Criteo models loaded successfully!")

    return bundle


def predict_criteo_uplift(customer_data, model_name, bundle):
    """
    Calculate predicted treatment effect for Criteo customers.

    Positive uplift means the model predicts a higher visit
    probability with treatment than without treatment.
    """

    feature_columns = bundle["feature_columns"]

    # Convert customer input into a DataFrame
    X = pd.DataFrame(customer_data, columns=feature_columns)

    # Scale features for S-Learner and T-Learner
    X_scaled = bundle["scaler"].transform(X)

    if model_name == "s_learner":

        model = bundle["s_learner"]

        X_treated = np.column_stack(
            [X_scaled, np.ones(len(X_scaled))]
        )

        X_control = np.column_stack(
            [X_scaled, np.zeros(len(X_scaled))]
        )

        treated_probability = model.predict_proba(X_treated)[:, 1]
        control_probability = model.predict_proba(X_control)[:, 1]

        uplift = treated_probability - control_probability

    elif model_name == "t_learner":

        treatment_model = bundle["t_learner_treatment"]
        control_model = bundle["t_learner_control"]

        treated_probability = treatment_model.predict_proba(X_scaled)[:, 1]
        control_probability = control_model.predict_proba(X_scaled)[:, 1]

        uplift = treated_probability - control_probability

    elif model_name == "x_learner":

        treated_effect = bundle["x_learner_treated_effect"]
        control_effect = bundle["x_learner_control_effect"]

        tau1 = treated_effect.predict(X)
        tau0 = control_effect.predict(X)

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
