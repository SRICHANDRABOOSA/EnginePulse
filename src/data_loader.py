"""
Data Loading Module

Loads raw NASA CMAPSS turbofan engine data and assigns meaningful column names.

Why a separate module for loading?
- Raw data has NO headers — column names must be assigned manually
- The column naming pattern is reused across all 4 FD00x datasets
- A single function ensures consistency — you never accidentally misspell
  'sensor_11' as 'sensor11' in one notebook but not another

Pipeline position:
  data_loader → preprocessing → feature_engineering → models → evaluation
"""

import pandas as pd


# Column names for NASA CMAPSS dataset
# Same structure across all FD001-FD004 files:
#   2 identifiers + 3 operational settings + 21 sensors = 26 columns
COLUMN_NAMES = (
    ['unit_number', 'time_cycle']
    + [f'op_setting_{i}' for i in range(1, 4)]
    + [f'sensor_{i}' for i in range(1, 22)]
)



def load_dataset(filepath):
    """
    Load a raw CMAPSS dataset file and assign column names.

    The raw .txt files are whitespace-separated with no headers.
    Each row = one sensor reading for one engine at one time cycle.

    Parameters
    ----------
    filepath : str
        Path to the raw data file (e.g., '../data/raw/train_FD001.txt')

    Returns
    -------
    pd.DataFrame
        DataFrame with 26 named columns

    Example
    -------
    >>> df = load_dataset('../data/raw/train_FD001.txt')
    Data loaded: (20631, 26)
    """
    df = pd.read_csv(filepath, sep=r'\s+', engine='python', header=None, names=COLUMN_NAMES)
    print(f"Data loaded: {df.shape}")
    return df


def load_rul_targets(filepath):
    """
    Load the RUL target file for test data evaluation.

    The RUL files contain one value per engine — the actual remaining
    cycles at the last time step in the test file. Used to evaluate
    model predictions against ground truth.

    Parameters
    ----------
    filepath : str
        Path to RUL file (e.g., '../data/raw/RUL_FD001.txt')

    Returns
    -------
    pd.Series
        RUL values indexed from 1 to N (matching unit_number)

    Example
    -------
    >>> rul = load_rul_targets('../data/raw/RUL_FD001.txt')
    """
    rul = pd.read_csv(filepath, header=None, names=['RUL'])
    #Set index starting from 1 (to match unit_number):
    rul.index = rul.index + 1
    rul.index.name = 'unit_number'
    return rul['RUL']
    


if __name__ == "__main__":
    # Quick test — run: python src/data_loader.py
    print("Testing data_loader...")
    print(f"Column names ({len(COLUMN_NAMES)}): {COLUMN_NAMES[:5]}...")

    df = load_dataset('../data/raw/train_FD001.txt')
    print(df.head())
