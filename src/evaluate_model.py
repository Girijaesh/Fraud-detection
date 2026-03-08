# evaluate_model.py — scores each trained model and generates plots

import os
import json
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    ConfusionMatrixDisplay,
)

# where to save all output plots
FIGURES_DIR = os.path.join(os.path.dirname(__file__), '..', 'reports', 'figures')
METRICS_PATH = os.path.join(os.path.dirname(__file__), '..', 'reports', 'metrics.json')


def evaluate_model(name: str, model, X_test, y_test) -> dict:
    """
    Run predictions and compute all evaluation metrics for one model.
    Returns a dict with precision, recall, f1, roc-auc, and pr-auc.
    """
    y_pred  = model.predict(X_test)                    # hard predictions
    y_proba = model.predict_proba(X_test)[:, 1]        # fraud probability scores

    report  = classification_report(y_test, y_pred, output_dict=True)

    metrics = {
        "precision": round(report['1']['precision'], 4),
        "recall":    round(report['1']['recall'],    4),
        "f1_score":  round(report['1']['f1-score'],  4),
        "roc_auc":   round(roc_auc_score(y_test, y_proba),          4),
        "pr_auc":    round(average_precision_score(y_test, y_proba), 4),
    }

    print(f"\n[evaluate] {name} results:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    return metrics


def plot_confusion_matrix(name: str, model, X_test, y_test) -> None:
    """Plot and save the confusion matrix for a given model."""
    y_pred = model.predict(X_test)
    cm     = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Legit', 'Fraud'])
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(f"Confusion Matrix — {name}")
    plt.tight_layout()

    # save to figures folder
    fname = os.path.join(FIGURES_DIR, f"confusion_matrix_{name.replace(' ', '_')}.png")
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"[evaluate] Saved confusion matrix → {fname}")


def plot_roc_curve(name: str, model, X_test, y_test) -> None:
    """Plot and save the ROC curve."""
    y_proba     = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc_score   = roc_auc_score(y_test, y_proba)

    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label=f"AUC = {auc_score:.4f}", lw=2)
    plt.plot([0, 1], [0, 1], 'k--', lw=1)       # diagonal = random classifier
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve — {name}")
    plt.legend(loc="lower right")
    plt.tight_layout()

    fname = os.path.join(FIGURES_DIR, f"roc_curve_{name.replace(' ', '_')}.png")
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"[evaluate] Saved ROC curve → {fname}")


def plot_pr_curve(name: str, model, X_test, y_test) -> None:
    """Plot and save the Precision-Recall curve."""
    y_proba        = model.predict_proba(X_test)[:, 1]
    prec, rec, _   = precision_recall_curve(y_test, y_proba)
    pr_auc         = average_precision_score(y_test, y_proba)

    plt.figure(figsize=(7, 5))
    plt.plot(rec, prec, label=f"PR-AUC = {pr_auc:.4f}", lw=2)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curve — {name}")
    plt.legend(loc="upper right")
    plt.tight_layout()

    fname = os.path.join(FIGURES_DIR, f"pr_curve_{name.replace(' ', '_')}.png")
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"[evaluate] Saved PR curve → {fname}")


def plot_feature_importance(name: str, model, feature_names) -> None:
    """
    Plot feature importances if the model exposes them (Random Forest, XGBoost).
    Logistic Regression doesn't have .feature_importances_ so we skip it.
    """
    if not hasattr(model, 'feature_importances_'):
        print(f"[evaluate] {name} does not support feature importances — skipping.")
        return

    importances = model.feature_importances_
    indices     = np.argsort(importances)[::-1][:20]   # top 20 features

    plt.figure(figsize=(10, 6))
    plt.bar(range(len(indices)), importances[indices], align='center')
    plt.xticks(range(len(indices)), [feature_names[i] for i in indices], rotation=45, ha='right')
    plt.title(f"Top 20 Feature Importances — {name}")
    plt.tight_layout()

    fname = os.path.join(FIGURES_DIR, f"feature_importance_{name.replace(' ', '_')}.png")
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"[evaluate] Saved feature importance plot → {fname}")


def evaluate_all(trained_models: dict, X_test, y_test) -> tuple:
    """
    Loop through all trained models, compute metrics, generate all plots.
    Returns a dict of all metrics and the name of the best model (by PR-AUC).
    """
    os.makedirs(FIGURES_DIR, exist_ok=True)

    all_metrics  = {}
    feature_names = list(X_test.columns) if hasattr(X_test, 'columns') else [f"f{i}" for i in range(X_test.shape[1])]

    for name, model in trained_models.items():
        metrics = evaluate_model(name, model, X_test, y_test)
        all_metrics[name] = metrics

        # generate all plots for this model
        plot_confusion_matrix(name, model, X_test, y_test)
        plot_roc_curve(name, model, X_test, y_test)
        plot_pr_curve(name, model, X_test, y_test)
        plot_feature_importance(name, model, feature_names)

    # pick the best model by PR-AUC (better than ROC-AUC for imbalanced data)
    best_name = max(all_metrics, key=lambda n: all_metrics[n]['pr_auc'])
    print(f"\n[evaluate] Best model: {best_name} (PR-AUC = {all_metrics[best_name]['pr_auc']})")

    # save all metrics to JSON
    os.makedirs(os.path.dirname(METRICS_PATH), exist_ok=True)
    with open(METRICS_PATH, 'w') as f:
        json.dump(all_metrics, f, indent=4)
    print(f"[evaluate] Metrics saved → {METRICS_PATH}")

    return all_metrics, best_name
