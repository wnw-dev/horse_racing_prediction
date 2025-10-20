import os
import sys
import pandas as pd
import numpy as np

# Ensure repo root is on sys.path so tests can import `src` as a package
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.ml.data_utils import preprocess
from src.ml.train import train_model


def make_dummy_df(n=200):
    np.random.seed(0)
    df = pd.DataFrame({
        'feat1': np.random.rand(n),
        'feat2': np.random.rand(n),
        'feat3': np.random.rand(n),
        'top3': np.random.choice([0, 1], size=n, p=[0.8, 0.2])
    })
    return df


def test_train_runs(tmp_path):
    df = make_dummy_df(100)
    feature_cols = ['feat1', 'feat2', 'feat3']
    X, y, scaler = preprocess(df, feature_cols, 'top3')
    # Use a tiny grid for speed in CI (HistGradientBoosting params)
    model, results = train_model(X, y, param_grid={'max_iter': [2], 'max_depth': [1], 'learning_rate': [0.1]}, n_splits=3)
    assert 'best_params' in results
    assert hasattr(model, 'predict')
