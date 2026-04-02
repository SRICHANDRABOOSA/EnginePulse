"""
Feature Engineering Module

Creates ML-ready features from cleaned sensor data.

What this module does:
- Rolling window features (capture trends: is sensor going up or becoming erratic?)
- Anomaly scoring with Isolation Forest (single score: "how abnormal is this engine?")
- Feature scaling with MinMaxScaler (normalize all features to 0-1 range)
- Prepares final X (features) and y (target) for model training

Why separate from preprocessing.py?
- Preprocessing is about DATA QUALITY (remove junk, fix structure)
- Feature engineering is about SIGNAL CREATION (help the model see patterns)
- You might experiment with different features while keeping the same preprocessing

Key insight from our project:
- SHAP analysis showed that engineered features (rolling means, anomaly score)
  became the top 4 most impactful features for XGBoost, while raw sensors
  dropped to near-zero importance. Feature engineering literally redefined
  what the model pays attention to.

Pipeline position:
  data_loader → preprocessing → [feature_engineering] → models → evaluation
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import IsolationForest


# Top 3 sensors identified from feature importance analysis (notebook 03)
TOP_SENSORS = ['sensor_11', 'sensor_9', 'sensor_4']

# Columns that are identifiers/target, NOT features for the model
DROP_COLS = ['unit_number', 'time_cycle', 'RUL']


def create_rolling_features(df, sensors=TOP_SENSORS, window_size=5):
    """
    Create rolling mean and std features to capture degradation trends.

    Why rolling features?
    Raw sensor values are NOISY — they jump around cycle to cycle.
    Rolling mean SMOOTHS the noise and reveals the underlying trend.
    Rolling std captures VOLATILITY — is the sensor becoming erratic?

    An engine with rising rolling_mean AND rising rolling_std is likely
    degrading AND becoming unstable — a strong failure signal.

    Note: First (window_size - 1) rows per engine will be NaN because
    there aren't enough previous values. These are dropped later.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with sensor columns and 'unit_number'
    sensors : list
        Which sensors to create rolling features for (default: top 3)
    window_size : int
        Number of cycles to look back (default: 5)

    Returns
    -------
    pd.DataFrame
        Dataframe with new rolling columns added:
        e.g., sensor_11_roll_mean, sensor_11_roll_std
    """
    for sensor in sensors:
        df[f'{sensor}_rolling_mean_{window_size}'] = df.groupby('unit_number')[sensor].transform(lambda x: x.rolling(window_size).mean())
        df[f'{sensor}_rolling_std_{window_size}'] = df.groupby('unit_number')[sensor].transform(lambda x: x.rolling(window_size).std())
        print(f"Added {sensor}_rolling_mean_{window_size} and {sensor}_rolling_std{window_size} columns to the dataset")
    df.filter(like = 'rolling').head()

    return df



def create_anomaly_scores(df, sensor_cols, healthy_threshold=100):
    """
    Use Isolation Forest to score how "abnormal" each row is.

    How it works:
    1. Filter rows where RUL > threshold (healthy engines only)
    2. Train Isolation Forest on healthy sensor data — learns "what normal looks like"
    3. Score ALL rows — healthy rows get high scores, degrading rows get low scores

    Why train on healthy only?
    If you train on all data, the model learns that degradation is "normal" too.
    By training only on healthy data, anything different from healthy = anomaly.

    Why decision_function instead of predict?
    - predict() returns +1 (normal) or -1 (anomaly) — binary, loses nuance
    - decision_function() returns a continuous score — gives the model more
      information to work with

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with sensor columns and 'RUL' column
    sensor_cols : list
        Sensor column names to use for anomaly detection
    healthy_threshold : int
        RUL above which an engine is considered "healthy" (default: 100)

    Returns
    -------
    pd.DataFrame
        Dataframe with 'anomaly_score' column added
    IsolationForest
        Trained model (save for use on new data in production)
    """
    
    sensor_cols = [col for col in df.columns if col.startswith('sensor_')]
    df_healthy = df[df['RUL'] > healthy_threshold][sensor_cols]
    iso_forest = IsolationForest(contamination=0.05, random_state=42, n_estimators=100)
    iso_forest.fit(df_healthy)
    df['anomaly_score'] = iso_forest.decision_function(df[sensor_cols])
    return df, iso_forest


def scale_features(df_train, df_test, feature_cols=None):
    """
    Scale features to 0-1 range using MinMaxScaler.

    Critical rules:
    - fit() on TRAIN only — learn min/max from training data
    - transform() both train AND test — apply same scaling
    - NEVER fit on test — that's data leakage

    Why? In production, you won't have test/future data when setting up
    the scaler. You must use only what you've seen (training data).
    Test values CAN go outside 0-1 — that's correct and actually useful
    (tells the model "this is unusual compared to training data").

    Parameters
    ----------
    df_train : pd.DataFrame
        Training data
    df_test : pd.DataFrame
        Test data
    feature_cols : list
        Column names to scale

    Returns
    -------
    df_train : pd.DataFrame
        Training data with scaled features
    df_test : pd.DataFrame
        Test data with scaled features
    scaler : MinMaxScaler
        Fitted scaler (save for production use)
    """

    if feature_cols is None:
        feature_cols = [col for col in df_train.columns if col.startswith('sensor_') or col == 'anomaly_score']

    scaler = MinMaxScaler()
    scaler.fit(df_train[feature_cols])
    df_train[feature_cols] = scaler.transform(df_train[feature_cols])
    df_test[feature_cols] = scaler.transform(df_test[feature_cols])

    return df_train, df_test, scaler
    


def prepare_model_inputs(df_train, df_test, drop_cols=DROP_COLS):
    """
    Create final X (features) and y (target) arrays for model training.

    Separates features from target, drops identifier columns that
    the model shouldn't use (unit_number, time_cycle).

    Parameters
    ----------
    df_train : pd.DataFrame
    df_test : pd.DataFrame
    drop_cols : list
        Columns to exclude from features (default: unit_number, time_cycle, RUL)

    Returns
    -------
    X_train, y_train, X_test, y_test : DataFrames/Series
    """
    
    X_train = df_train.drop(columns=drop_cols)
    y_train = df_train['RUL']
    X_test = df_test.drop(columns=drop_cols)
    y_test = df_test['RUL']
    return X_train, y_train, X_test, y_test
    


if __name__ == "__main__":
    print("Feature engineering module loaded successfully!")
    print(f"Top sensors for rolling features: {TOP_SENSORS}")
    print(f"Columns to drop before modeling: {DROP_COLS}")
