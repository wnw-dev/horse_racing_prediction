import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import roc_auc_score, f1_score, make_scorer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from joblib import dump
from typing import Dict, Any


def train_model(X: pd.DataFrame, y: pd.Series, param_grid: Dict[str, Any] = None, n_splits=5, random_state=42):
    if param_grid is None:
        # HistGradientBoosting hyperparameters
        param_grid = {
            'max_iter': [50, 100],
            'max_depth': [3, 6],
            'learning_rate': [0.01, 0.1]
        }

    # Use TimeSeriesSplit for CV
    tscv = TimeSeriesSplit(n_splits=n_splits)

    # HistGradientBoostingClassifier
    model = HistGradientBoostingClassifier(random_state=random_state)

    # scoring: we want to optimize by AUC but also track F1
    scoring = {'auc': 'roc_auc', 'f1': make_scorer(f1_score)}

    grid = GridSearchCV(model, param_grid, scoring=scoring, refit='auc', cv=tscv, return_train_score=True)
    grid.fit(X, y)

    best = grid.best_estimator_

    # Permutation importance on the full training set
    r = permutation_importance(best, X, y, scoring='roc_auc', n_repeats=10, random_state=random_state)
    feature_importances = pd.Series(r.importances_mean, index=X.columns).sort_values(ascending=False)

    # Note: model artifact saving is handled by training CLI which persists a Pipeline

    results = {
        'best_params': grid.best_params_,
        'cv_results': grid.cv_results_,
        'feature_importances': feature_importances,
        'best_score_auc': grid.best_score_
    }
    return best, results
