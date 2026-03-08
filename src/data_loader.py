# data_loader.py — handles loading the dataset from disk

import os
import pandas as pd

# default path to dataset relative to this file
DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'creditcard.csv')


def load_data(filepath: str = DATA_PATH) -> pd.DataFrame:
    """Load the credit card transactions CSV into a DataFrame."""

    filepath = os.path.abspath(filepath)

    # stop early if the file doesn't exist
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"\nCould not find the dataset at: {filepath}\n"
            "Please download creditcard.csv from Kaggle and place it inside the data/ folder."
        )

    df = pd.read_csv(filepath)  # read the CSV

    print(f"[data_loader] Loaded {len(df):,} records | {df.shape[1]} columns")

    return df
