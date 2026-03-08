# main.py — entry point that runs the full pipeline end to end

import sys
import os

# make sure src/ is importable regardless of where the script is run from
sys.path.insert(0, os.path.dirname(__file__))

from data_loader   import load_data
from preprocess    import preprocess
from train_model   import get_models, train_all_models
from evaluate_model import evaluate_all
from utils         import save_model, print_section


def main():
    # --- 1. Load the dataset ---
    print_section("Loading Data")
    df = load_data()

    # quick sanity check on the data
    print(f"Shape: {df.shape}")
    print(f"Missing values: {df.isnull().sum().sum()}")
    print(df.head(3))

    # --- 2. Preprocess ---
    print_section("Preprocessing")
    X_train, y_train, X_test, y_test = preprocess(df)

    # --- 3. Train all models ---
    print_section("Training Models")
    models         = get_models()
    trained_models = train_all_models(models, X_train, y_train)

    # --- 4. Evaluate and generate plots ---
    print_section("Evaluating Models")
    all_metrics, best_name = evaluate_all(trained_models, X_test, y_test)

    # --- 5. Save the best model ---
    print_section(f"Saving Best Model: {best_name}")
    best_model = trained_models[best_name]
    save_model(best_model, filename='best_model.pkl')

    # --- Done ---
    print_section("Pipeline Complete")
    print(f"Best model  : {best_name}")
    print(f"PR-AUC      : {all_metrics[best_name]['pr_auc']}")
    print(f"ROC-AUC     : {all_metrics[best_name]['roc_auc']}")
    print(f"Saved model → models/best_model.pkl")
    print(f"Metrics     → reports/metrics.json")
    print(f"Plots       → reports/figures/")


if __name__ == '__main__':
    main()
