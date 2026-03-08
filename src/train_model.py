# train_model.py — defines and trains the three candidate models

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def get_models() -> dict:
    """Return a dict of model name → untrained model instance."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,       # bump up iterations so it actually converges
            random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,    # 100 trees is a solid starting point
            random_state=42
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            eval_metric='logloss',  # suppress the default warning
            random_state=42
        ),
    }


def train_all_models(models: dict, X_train, y_train) -> dict:
    """
    Train every model in the dict on the resampled training data.
    Returns a dict of name → fitted model.
    """
    trained = {}

    for name, model in models.items():
        print(f"[train_model] Training {name}...")
        model.fit(X_train, y_train)   # fit the model
        trained[name] = model
        print(f"[train_model] {name} done.")

    return trained
