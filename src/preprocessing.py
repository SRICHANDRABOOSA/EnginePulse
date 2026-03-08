"""
Data Preprocessing Module

This module contains functions for cleaning and preprocessing turbofan engine data.

Author: Your Name
Date: 2026-02-14
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler


# Constants identified from exploration
CONSTANT_FEATURES = [
    'op_setting_3',
    'sensor_1',
    'sensor_5',
    'sensor_10',
    'sensor_16',
    'sensor_18',
    'sensor_19'
]

SENSOR_COLUMNS = [f'sensor_{i}' for i in range(1, 22)]


def remove_constant_features(df, features_to_remove=CONSTANT_FEATURES):
    """
    Remove constant features that provide no predictive value.

    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    features_to_remove : list
        List of feature names to remove

    Returns:
    --------
    pd.DataFrame
        Dataframe with constant features removed

    Example:
    --------
    >>> df_clean = remove_constant_features(df)
    """
    # TODO: Implement
    pass


def create_rul_target(df):
    """
    Create Remaining Useful Life (RUL) target variable.

    RUL = max(time_cycles) - current_time_cycle for each engine

    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe with 'unit_number' and 'time_cycles'

    Returns:
    --------
    pd.DataFrame
        Dataframe with added 'RUL' column

    Example:
    --------
    >>> df = create_rul_target(df)
    """
    # TODO: Implement
    pass


def normalize_sensors(df, method='minmax'):
    """
    Normalize sensor values to same scale.

    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    method : str
        'minmax' for MinMaxScaler or 'standard' for StandardScaler

    Returns:
    --------
    pd.DataFrame
        Dataframe with normalized sensor values
    scaler : sklearn scaler object
        Fitted scaler (to use on test data)

    Example:
    --------
    >>> df_norm, scaler = normalize_sensors(df, method='minmax')
    """
    # TODO: Implement
    pass


def create_rolling_features(df, sensors, window_size=5):
    """
    Create rolling window features to capture trends.

    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    sensors : list
        List of sensor column names to create rolling features for
    window_size : int
        Window size for rolling calculations

    Returns:
    --------
    pd.DataFrame
        Dataframe with added rolling features

    Example:
    --------
    >>> df = create_rolling_features(df, ['sensor_11', 'sensor_12'], window_size=5)
    """
    # TODO: Implement
    pass


def train_test_split_engines(df, test_size=0.2, random_state=42):
    """
    Split data into train and test sets by engine units.

    Important: Don't split randomly! Each engine should be entirely in
    train or test to avoid data leakage.

    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe with 'unit_number' column
    test_size : float
        Proportion of engines to include in test set
    random_state : int
        Random seed for reproducibility

    Returns:
    --------
    train_df : pd.DataFrame
        Training set
    test_df : pd.DataFrame
        Test set

    Example:
    --------
    >>> train, test = train_test_split_engines(df, test_size=0.2)
    """
    # TODO: Implement
    pass


def preprocess_pipeline(df, fit_scaler=True, scaler=None):
    """
    Complete preprocessing pipeline.

    Steps:
    1. Remove constant features
    2. Create RUL target
    3. Normalize sensors
    4. Create rolling features

    Parameters:
    -----------
    df : pd.DataFrame
        Raw input dataframe
    fit_scaler : bool
        If True, fit a new scaler. If False, use provided scaler
    scaler : sklearn scaler or None
        Pre-fitted scaler (for test data)

    Returns:
    --------
    df_processed : pd.DataFrame
        Fully processed dataframe
    scaler : sklearn scaler
        Fitted scaler (to use on test data)

    Example:
    --------
    >>> # For training data
    >>> train_processed, scaler = preprocess_pipeline(train_df, fit_scaler=True)
    >>>
    >>> # For test data (use same scaler)
    >>> test_processed, _ = preprocess_pipeline(test_df, fit_scaler=False, scaler=scaler)
    """
    # TODO: Implement
    pass


if __name__ == "__main__":
    # Test the functions
    print("Preprocessing module loaded successfully!")
    print(f"Constant features to remove: {CONSTANT_FEATURES}")
