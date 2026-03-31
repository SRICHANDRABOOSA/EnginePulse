"""
Model Evaluation Module

Computes metrics, generates diagnostic plots, and explains model decisions.

What this module does:
- Calculate RMSE, MAE, R² (how accurate is the model?)
- Check overfitting gap (train RMSE vs test RMSE)
- Predicted vs Actual scatter plot (where does the model struggle?)
- Feature importance bar chart (what does the model rely on?)
- SHAP analysis (HOW does each feature influence predictions?)

Why three metrics instead of one?
- RMSE: penalizes big errors (critical for safety — predicting 50 cycles
  when actual is 5 is dangerous). Unit = cycles.
- MAE: average error in plain terms (more robust to outliers). Unit = cycles.
- R²: proportion of variance explained. 1.0 = perfect, 0.0 = no better
  than guessing the mean, <0 = worse than guessing.

Key insight from our project:
- RMSE told us the accuracy story (53.5 → 18.8)
- Overfitting gap told us the trust story (RF gap 12.6 vs XGBoost gap 2.0)
- SHAP told us the WHY story (anomaly_score is #1 driver)
All three matter. Metrics alone don't tell the full picture.

Pipeline position:
  data_loader → preprocessing → feature_engineering → models → [evaluation]
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def calculate_metrics(y_true, y_pred):
    """
    Calculate RMSE, MAE, and R² for model predictions.

    Convention: sklearn always takes (y_true, y_pred) — truth first.
    For RMSE and MAE the order doesn't matter mathematically,
    but for R² it DOES. Always follow the convention.

    Parameters
    ----------
    y_true : array-like
        Actual RUL values
    y_pred : array-like
        Model's predicted RUL values

    Returns
    -------
    dict
        {'rmse': float, 'mae': float, 'r2': float}
    """
    # TODO: Implement
    # Hints:
    #   rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    #   mae = mean_absolute_error(y_true, y_pred)
    #   r2 = r2_score(y_true, y_pred)
    #   Return as dict: {'rmse': rmse, 'mae': mae, 'r2': r2}
    pass


def check_overfitting(model, X_train, y_train, X_test, y_test):
    """
    Compare train vs test RMSE to detect overfitting.

    How to interpret the gap:
    - Gap < 5:  good generalization — model performs similarly on unseen data
    - Gap 5-10: moderate overfitting — model memorized some training patterns
    - Gap > 10: severe overfitting — model memorized training data,
                can't generalize to new engines

    Our project results:
    - RF gap: 12.6 (overfit — Train 6.7, Test 19.3)
    - XGBoost tuned gap: 2.0 (excellent — Train 16.8, Test 18.8)

    Parameters
    ----------
    model : trained model with .predict() method
    X_train, y_train, X_test, y_test : arrays

    Returns
    -------
    dict
        {'train_rmse': float, 'test_rmse': float, 'gap': float}
    """
    # TODO: Implement
    # Hints:
    #   train_pred = model.predict(X_train)
    #   test_pred = model.predict(X_test)
    #   train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
    #   test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))
    #   gap = test_rmse - train_rmse
    #   Print all three values
    #   Return as dict
    pass


def plot_predicted_vs_actual(y_true, y_pred, title='Predicted vs Actual RUL'):
    """
    Scatter plot of predicted vs actual RUL values.

    The diagonal red dashed line = "perfect prediction" (predicted == actual).
    - Points ON the line: perfect prediction
    - Points ABOVE: model overpredicts (thinks more life left — dangerous!)
    - Points BELOW: model underpredicts (conservative — safer)

    Parameters
    ----------
    y_true : array-like
    y_pred : array-like
    title : str
    """
    # TODO: Implement
    # Hints:
    #   plt.figure(figsize=(8, 6))
    #   plt.scatter(y_true, y_pred, alpha=0.3, s=10)
    #   max_val = max(y_true.max(), y_pred.max())
    #   plt.plot([0, max_val], [0, max_val], 'r--', label='Perfect prediction')
    #   plt.xlabel('Actual RUL')
    #   plt.ylabel('Predicted RUL')
    #   plt.title(title)
    #   plt.legend()
    #   plt.tight_layout()
    #   plt.show()
    pass


def plot_feature_importance(model, feature_names, top_n=15):
    """
    Horizontal bar chart of feature importance.

    Shows which features the model relies on most.
    Sorted ascending so most important appears at TOP of chart.

    Parameters
    ----------
    model : trained model with .feature_importances_ attribute
    feature_names : list
        Column names matching the model's features
    top_n : int
        Show only the top N features (default: 15)
    """
    # TODO: Implement
    # Hints:
    #   importance = pd.Series(model.feature_importances_, index=feature_names)
    #   importance = importance.sort_values(ascending=True).tail(top_n)
    #   plt.figure(figsize=(10, 8))
    #   importance.plot(kind='barh')
    #   plt.title('Feature Importance')
    #   plt.xlabel('Importance')
    #   plt.tight_layout()
    #   plt.show()
    pass


def plot_shap_summary(model, X_test):
    """
    SHAP summary plot — explains HOW each feature influences predictions.

    What SHAP shows that feature_importances_ cannot:
    - DIRECTION: high sensor_11 → lower RUL (not just "sensor_11 is important")
    - MAGNITUDE: anomaly_score pushes predictions by up to 50 cycles
    - PER-PREDICTION: every dot is one prediction, not an average

    Key findings from our project:
    - anomaly_score: most impactful, asymmetric (strong reaction to danger)
    - Rolling means: top 4 features, raw sensors dropped to near-zero
    - sensor_4 DECREASES with degradation (opposite of sensor_9, sensor_11)

    Parameters
    ----------
    model : trained tree-based model
    X_test : pd.DataFrame
        Test features
    """
    # TODO: Implement
    # Hints:
    #   import shap
    #   explainer = shap.TreeExplainer(model)
    #   shap_values = explainer.shap_values(X_test)
    #   plt.figure()
    #   shap.summary_plot(shap_values, X_test, show=False)
    #   plt.tight_layout()
    #   plt.show()
    pass


if __name__ == "__main__":
    print("Evaluation module loaded successfully!")
    print("Available: calculate_metrics, check_overfitting, plots, SHAP")
