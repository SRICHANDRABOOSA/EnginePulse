"""
Data Preprocessing Module

Cleans raw sensor data and prepares it for feature engineering.

What this module does:
- Removes constant features (identified in notebook 01: data_exploration: EDA)
- Creates the RUL target variable
- Clips RUL at a cap (domain knowledge: healthy cycles above cap are interchangeable)
- Splits data by engine (not random rows — avoids data leakage)
- Drops NaN rows after feature creation

Why separate from feature_engineering.py?
- Preprocessing = DATA CLEANING (same regardless of model choice)
- Feature engineering = SIGNAL CREATION (rolling features, anomaly scores — may change)
- If you swap XGBoost for a neural network, preprocessing stays identical.
  Only feature engineering might change.

Pipeline position:
  data_loader → [preprocessing] → feature_engineering → models → evaluation
"""

import pandas as pd
import numpy as np


# ============================================================
# CONSTANTS - identified from EDA (notebook 01)
# These 7 features have zero or near-zero variance across all engines.
# They add noise without signal, so being dropped from now on.
# ============================================================
CONSTANT_FEATURES = [
    'op_setting_3',
    'sensor_1',
    'sensor_5',
    'sensor_10',
    'sensor_16',
    'sensor_18',
    'sensor_19',
]

# Domain knowledge: engines behave similarly when RUL > 125.
# Clipping focuses the model on the critical 0-125 window.
# This was the single biggest RMSE improvement: 51.33 → 19.31
RUL_CAP = 125


def remove_constant_features(df, features_to_remove=CONSTANT_FEATURES):
    """
    Remove constant features that provide no predictive value.

    Why: Features with zero variance (same value for every row) cannot
    help a model distinguish between healthy and degrading engines.
    Keeping them adds noise and slows training.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe with all 26 columns
    features_to_remove : list
        Column names to drop (default: 7 constant features from EDA)

    Returns
    -------
    pd.DataFrame
        Dataframe with constant features removed (19 columns)
    """

    df = df.drop(columns=CONSTANT_FEATURES)
    print(f"Data Loaded: {df.shape}")
    return df


def create_rul_target(df):
    """
    Create Remaining Useful Life (RUL) target variable.

    Formula per engine: RUL = max(time_cycle) - current_time_cycle
    - At the first cycle: RUL = max (engine has full life ahead)
    - At the last cycle:  RUL = 0 (engine is about to fail)

    Why groupby is critical: each engine has different total cycles.
    Engine 1 might run 192 cycles, engine 2 might run 287.
    Without groupby, you'd calculate RUL across ALL engines = wrong.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with 'unit_number' and 'time_cycle' columns

    Returns
    -------
    pd.DataFrame
        Same dataframe with added 'RUL' column
    """
    df['RUL'] = df.groupby('unit_number')['time_cycle'].transform(lambda x: x.max() - x)
    print((f"Data Loaded: {df.shape}"))
    return df


def clip_rul(df, cap=RUL_CAP):
    """
    Cap RUL at a maximum value.

    Why: An engine at RUL=300 and RUL=150 are both "healthy" — the model
    wastes capacity distinguishing between them. Clipping tells the model:
    "everything above 125 is just healthy, focus on the 0-125 danger zone."

    This was the biggest single improvement in our project:
    RMSE dropped from 51.33 → 19.31 (62% reduction).

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with 'RUL' column
    cap : int
        Maximum RUL value (default: 125)

    Returns
    -------
    pd.DataFrame
        Dataframe with RUL clipped at cap
    """
    df['RUL'] = df['RUL'].clip(upper=cap)
    return df
    


def split_by_engine(df, train_ratio=0.8):
    """
    Split data into train/test sets by ENGINE, not by random rows.

    Why not random split?
    If you randomly split rows, some rows from engine 1 end up in train
    and others in test. The model "sees" engine 1's pattern during training
    and recognizes it during testing = data leakage = inflated accuracy.

    By splitting entire engines, the model must generalize to engines
    it has NEVER seen — which is the real-world scenario.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with 'unit_number' column
    train_ratio : float
        Fraction of engines for training (default: 0.8 = 80 engines)

    Returns
    -------
    df_train : pd.DataFrame
        Training data (all rows from training engines)
    df_test : pd.DataFrame
        Test data (all rows from test engines)
    """

    engines = df['unit_number'].unique()
    split_point = int(len(engines) * train_ratio)
    train_engines = engines[:split_point]
    test_engines = engines[split_point:]
    #   - Filter with .isin() and use .copy() to avoid SettingWithCopyWarning

    df_train = df[df['unit_number'].isin(train_engines)].copy()
    df_test = df[df['unit_number'].isin(test_engines)].copy()
    return df_train, df_test


def drop_nan_rows(df):
    """
    Remove rows containing NaN values and report how many were dropped.

    Why NaN rows exist: Rolling window features produce NaN for the first
    (window_size - 1) rows per engine, because there aren't enough
    previous values to compute the rolling statistic.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        Dataframe with NaN rows removed
    """
    print(f"Before removing the NaN values, the shape of dataset is: {df.shape[0]}")
    print(f"Total NaN vlaues are: {df.isnull().sum()}")
    df = df.dropna()
    print(f"After NaN vlaues are dropped, the shape is: {df.shape[0]}")

    return df


if __name__ == "__main__":
    # Quick test — run: python src/preprocessing.py
    print("Preprocessing module loaded successfully!")
    print(f"Constant features to remove ({len(CONSTANT_FEATURES)}): {CONSTANT_FEATURES}")
    print(f"RUL cap: {RUL_CAP}")

    # Uncomment to test with actual data:
    # from data_loader import load_dataset
    # df = load_dataset('../data/raw/train_FD001.txt')
    # df = remove_constant_features(df)
    # df = create_rul_target(df)
    # df = clip_rul(df)
    # print(df.head())
    # print(f"RUL range: {df['RUL'].min()} to {df['RUL'].max()}")
