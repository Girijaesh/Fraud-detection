# utils.py — small helper functions used across the project

import os
import joblib

# where trained models get saved
MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')


def save_model(model, filename: str = 'best_model.pkl') -> None:
    """Serialise and save a trained model to the models/ folder."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, filename)
    joblib.dump(model, path)   # pickle-based serialisation via joblib
    print(f"[utils] Model saved → {path}")


def load_model(filename: str = 'best_model.pkl'):
    """Load a previously saved model from disk."""
    path = os.path.join(MODELS_DIR, filename)

    # raise a clear error if there's nothing to load
    if not os.path.exists(path):
        raise FileNotFoundError(f"No saved model found at {path}")

    model = joblib.load(path)
    print(f"[utils] Model loaded ← {path}")
    return model


def print_section(title: str) -> None:
    """Print a simple section header to keep the console output readable."""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}\n")
