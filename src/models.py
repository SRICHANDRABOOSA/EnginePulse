"""
Model Training Module

Trains, tunes, saves, and loads RUL prediction models.

What this module does:
- Train baseline models (Linear Regression, Random Forest)
- Train XGBoost with hyperparameter tuning (GridSearchCV)
- Save/load trained models with joblib

Why XGBoost was our final choice:
- Best RMSE: 18.83 (vs RF: 19.07)
- Best generalization: gap of 2.0 (vs RF: 12.6) — much more trustworthy
- GridSearchCV found optimal params: learning_rate=0.01, max_depth=5,
  n_estimators=300, subsample=0.8

Key learning from this project:
- Default XGBoost (RMSE 19.82) was WORSE than RF (19.07)
- Only after tuning did XGBoost shine (18.83)
- Lesson: algorithm choice matters less than proper tuning

Pipeline position:
  data_loader → preprocessing → feature_engineering → [models] → evaluation
"""

import numpy as np
import joblib
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from xgboost import XGBRegressor


def train_baseline(X_train, y_train, model_type='rf'):
    """
    Train a baseline model (no tuning, default parameters).

    Why baselines matter:
    - You need a "scoreboard starting point" to measure improvements against
    - If XGBoost barely beats Linear Regression, your features might be the problem
    - Interview gold: "My LR baseline was 53.5, final XGBoost was 18.8 — 65% improvement"

    Parameters
    ----------
    X_train : pd.DataFrame
        Training features
    y_train : pd.Series
        Training target (RUL)
    model_type : str
        'lr' for Linear Regression, 'rf' for Random Forest

    Returns
    -------
    model : fitted sklearn model
    """
    if model_type == 'lr':
        model = LinearRegression()
    elif model_type == 'rf':
        model = RandomForestRegressor(n_estimators=100, random_state=42)
    else:
        raise ValueError(f"Unknown model_type '{model_type}'. Use 'lr' or 'rf'.")
    model.fit(X_train, y_train)

    return model
    

def train_xgboost_tuned(X_train, y_train, param_grid=None):
    """
    Train XGBoost with GridSearchCV hyperparameter tuning.

    How GridSearchCV works:
    1. You define a grid of parameter combinations to try
    2. For each combo, it trains the model using 3-fold cross-validation
    3. Returns the combo with the best average CV score

    Why cv=3?
    - Splits training data into 3 folds, trains on 2, validates on 1, rotates
    - More reliable than single train/test — every row gets validated once
    - cv=5 is more reliable but 2x slower. cv=3 is a good trade-off.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training features
    y_train : pd.Series
        Training target
    param_grid : dict or None
        Parameter combinations to try. If None, uses proven defaults.

    Returns
    -------
    best_model : XGBRegressor
        Trained model with best parameters
    grid_search : GridSearchCV
        Full search results (access .best_params_, .best_score_, etc.)
    """
    
    if param_grid is None:
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1, 0.2],
            'subsample': [0.8, 1.0],
        }

    grid_search = GridSearchCV(
        estimator=XGBRegressor(random_state=42),
        param_grid=param_grid,
        scoring='neg_mean_squared_error',
        cv=3,
        verbose=1,
    )
    grid_search.fit(X_train, y_train)

    best_params = grid_search.best_params_
    cv_rmse = np.sqrt(-grid_search.best_score_)

    print(f"Best params: {best_params}")
    print(f"Best CV RMSE: {cv_rmse:.2f}")

    with mlflow.start_run(run_name="xgboost_tuned"):
        mlflow.log_params(best_params)
        mlflow.log_metric("cv_rmse", cv_rmse)
        mlflow.sklearn.log_model(grid_search.best_estimator_, artifact_path="model")

    return grid_search.best_estimator_, grid_search
    


def save_model(model, filepath):
    """
    Save a trained model to disk using joblib.

    Why joblib over pickle?
    - Faster for objects with large numpy arrays (which sklearn models have)
    - Standard convention in the sklearn ecosystem

    Parameters
    ----------
    model : trained model
    filepath : str
        Where to save (e.g., '../models/xgboost_rul_predictor.pkl')
    """
    
    return joblib.dump(model, filepath)


def load_model(filepath):
    """
    Load a previously saved model from disk.

    Use case: in production, you train once and save. Then load the model
    every time new engine data arrives, without retraining.

    Parameters
    ----------
    filepath : str
        Path to saved model file

    Returns
    -------
    model : trained model ready for .predict()
    """
    return joblib.load(filepath)
    

if __name__ == "__main__":
    print("Models module loaded successfully!")
    print("Available models: Linear Regression, Random Forest, XGBoost (tuned)")
