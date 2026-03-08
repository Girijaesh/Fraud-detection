# Credit Card Fraud Detection

A machine learning project that identifies fraudulent credit card transactions using a real-world, heavily imbalanced dataset. Built as a personal side project to explore practical fraud detection techniques — covering data handling, model training, class imbalance strategies, and evaluation.

---

## Why I built this

Credit card fraud is a genuinely hard problem. The tricky part isn't building a model — it's building one that works when 99.8% of your data is *not* fraud. Getting a high accuracy score is easy; getting a model that actually catches fraud without flooding the bank with false alarms is the real challenge.

This project is my attempt to tackle that problem properly — using SMOTE to handle the imbalance, comparing three models, and evaluating them with metrics that actually matter for imbalanced classification (PR-AUC over ROC-AUC as the primary signal).

---

## The Dataset

- **Source**: [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Size**: ~284,000 transactions, 492 of which are fraudulent (~0.17%)
- **Features**: 28 PCA-transformed features (V1–V28), plus `Time`, `Amount`, and `Class`
- The dataset is **not included** in this repo (it's 150 MB). Download it from Kaggle and place it at `data/creditcard.csv`.

---

## Project Structure

```
Fraud-detection/
│
├── data/
│   └── creditcard.csv          # not tracked — download separately
│
├── src/
│   ├── data_loader.py          # loads the CSV with a clear error if missing
│   ├── preprocess.py           # scaling, train/test split, SMOTE
│   ├── train_model.py          # Logistic Regression, Random Forest, XGBoost
│   ├── evaluate_model.py       # metrics + confusion matrix, ROC, PR curve plots
│   ├── utils.py                # save/load model helpers
│   └── main.py                 # runs the full pipeline
│
├── models/
│   └── best_model.pkl          # saved after running main.py
│
├── reports/
│   ├── figures/                # all generated plots
│   └── metrics.json            # all model metrics in one place
│
├── .gitignore
├── requirements.txt
├── README.md
└── LICENSE
```

---

## Getting Started

**1. Clone the repo**
```bash
git clone https://github.com/Girijaesh/Fraud-detection.git
cd Fraud-detection
```

**2. Create and activate a virtual environment**
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Add the dataset**

Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it at:
```
data/creditcard.csv
```

**5. Run the pipeline**
```bash
python src/main.py
```

That's it. The script will train all three models, evaluate them, pick the best one, and save everything.

---

## How it works

| Step | What happens |
|------|-------------|
| Load | Reads `data/creditcard.csv` and checks for the file up front |
| Explore | Prints class distribution and flags the imbalance |
| Split | Stratified 80/20 train/test split (preserves fraud ratio) |
| Scale | Standardises `Amount` and `Time` — fitted on train only |
| SMOTE | Oversamples the minority class in training data only |
| Train | Fits Logistic Regression, Random Forest, and XGBoost |
| Evaluate | Computes precision, recall, F1, ROC-AUC, PR-AUC for each |
| Select | Picks the best model by PR-AUC |
| Save | Best model → `models/best_model.pkl`, metrics → `reports/metrics.json` |

---

## Why PR-AUC over ROC-AUC?

On a dataset this imbalanced, ROC-AUC can be misleadingly high even for a mediocre model. PR-AUC focuses specifically on the fraud class, making it a much more honest signal of how well the model actually catches fraud.

---

## Outputs

After running `main.py`, you'll find:

- **`models/best_model.pkl`** — the best trained model, ready to load with `joblib`
- **`reports/metrics.json`** — precision, recall, F1, ROC-AUC, PR-AUC for all models
- **`reports/figures/`** — confusion matrices, ROC curves, PR curves, and feature importance plots

---

## Evaluation Results

These are the real numbers from training on the full 284,807-transaction dataset. Best model selected by **PR-AUC**, which is a more honest metric than ROC-AUC for heavily imbalanced data.

| Model | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.058 | 0.918 | 0.109 | 0.970 | 0.725 |
| **Random Forest** ✅ | **0.845** | **0.837** | **0.841** | **0.973** | **0.875** |
| XGBoost | 0.729 | 0.878 | 0.796 | 0.979 | 0.872 |

**Winner: Random Forest** — strongest overall balance of precision and recall, with the highest PR-AUC (0.875). Logistic Regression had high recall but very poor precision, meaning it was flagging too many legitimate transactions as fraud.

## Evaluation Metrics Explained

| Metric | Why it matters |
|--------|---------------|
| Precision | What fraction of flagged transactions are actually fraud |
| Recall | What fraction of actual fraud cases did we catch |
| F1-score | Balance between precision and recall |
| ROC-AUC | Overall ranking ability of the classifier |
| **PR-AUC** | **Primary metric** — most informative for imbalanced classes |

---

## Possible next steps

- Tune hyperparameters with `GridSearchCV` or `Optuna`
- Try threshold optimisation to fine-tune precision/recall trade-off
- Experiment with other resampling strategies (ADASYN, undersampling)
- Wrap the best model in a simple REST API with FastAPI
- Add a monitoring component to track score drift over time

---

## License

MIT — see [LICENSE](LICENSE).
