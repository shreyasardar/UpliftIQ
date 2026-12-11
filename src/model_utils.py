
from pathlib import Path
import joblib


def save_model(model, filepath):
    """
    Save a trained machine learning model.

    Args:
        model: Trained model object.
        filepath: Location where the model should be saved.
    """
    filepath = Path(filepath)

    # Create the parent directory if it doesn't exist
    filepath.parent.mkdir(parents=True, exist_ok=True)

    # Save the trained model
    joblib.dump(model, filepath)

    print(f"Model saved successfully at: {filepath}")


def load_model(filepath):
    """
    Load a previously saved machine learning model.

    Args:
        filepath: Location of the saved model.

    Returns:
        The loaded model.
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(
            f"No saved model found at: {filepath}"
        )

    model = joblib.load(filepath)

    print(f"Model loaded successfully from: {filepath}")

    return model
