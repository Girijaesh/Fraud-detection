# preprocess.py — cleans data, splits it, scales features, and fixes the class imbalance

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE


def check_class_balance(df: pd.DataFrame, target_col: str = 'Class') -> None:
    """Print how many fraud vs. legitimate transactions exist."""
    counts = df[target_col].value_counts()
    fraud_pct = counts[1] / len(df) * 100
    print(f"[preprocess] Class counts:\n{counts.to_string()}")
    print(f"[preprocess] Fraud makes up {fraud_pct:.4f}% of transactions — heavily imbalanced!")


def split_features_target(df: pd.DataFrame, target_col: str = 'Class'):
    """Separate X (features) from y (label)."""
    X = df.drop(columns=[target_col])  # everything except the label
    y = df[target_col]                  # 0 = legit, 1 = fraud
    return X, y


def scale_amount_time(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """
    Standardise 'Amount' and 'Time' columns — the only two non-PCA features.
    We fit the scaler on training data only to avoid leakage.
    """
    scaler = StandardScaler()
    cols = ['Amount', 'Time']

    X_train = X_train.copy()
    X_test  = X_test.copy()

    X_train[cols] = scaler.fit_transform(X_train[cols])  # fit + transform on train
    X_test[cols]  = scaler.transform(X_test[cols])       # only transform on test

    return X_train, X_test


def apply_smote(X_train: pd.DataFrame, y_train: pd.Series, random_state: int = 42):
    """
    Use SMOTE to synthetically oversample the minority (fraud) class.
    This is only applied to training data — never to test data.
    """
    smote = SMOTE(random_state=random_state)
    X_res, y_res = smote.fit_resample(X_train, y_train)

    # show how balanced the classes are after SMOTE
    counts = dict(zip(*np.unique(y_res, return_counts=True)))
    print(f"[preprocess] After SMOTE: {counts}")

    return X_res, y_res


def preprocess(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """
    Full preprocessing pipeline:
      1. Check class balance
      2. Split into features and label
      3. Stratified train/test split (keeps fraud ratio)
      4. Scale Amount and Time
      5. SMOTE on training data only

    Returns X_train, y_train, X_test, y_test.
    """
    check_class_balance(df)

    X, y = split_features_target(df)

    # stratified split so fraud ratio is preserved in both splits
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"[preprocess] Train: {len(X_train):,} | Test: {len(X_test):,}")

    X_train, X_test = scale_amount_time(X_train, X_test)

    # oversample only the training set
    X_train, y_train = apply_smote(X_train, y_train, random_state=random_state)

    return X_train, y_train, X_test, y_test
