import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import MinMaxScaler
from typing import Tuple


def load_csv(path: str) -> pd.DataFrame:
    """Load CSV into pandas DataFrame."""
    df = pd.read_csv(path)
    return df


def preprocess(df: pd.DataFrame, feature_cols, target_col: str):
    """Split into features/target and apply MinMax scaling to features.

    Returns: X, y, scaler
    """
    X = df[feature_cols].copy()
    y = df[target_col].copy()

    scaler = MinMaxScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=feature_cols, index=X.index)
    return X_scaled, y, scaler


def time_series_split(X, y, n_splits=5):
    """Yield train/val/test indices using TimeSeriesSplit.

    We will split sequentially: last split used as test; prior fold as validation in each CV step.
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    splits = []
    for train_index, test_index in tscv.split(X):
        splits.append((train_index, test_index))
    return splits
