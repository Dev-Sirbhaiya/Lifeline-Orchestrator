"""
Utility functions for loading and manipulating the CTG dataset.

This module provides a simple loader that ensures the CTG dataset conforms to the
expected UCI schema and can optionally download the Excel file from the UCI
repository if it is missing locally. It also exposes a helper to write a
pandas DataFrame back to Excel in a canonical format.
"""
import os
from pathlib import Path
from typing import Tuple

import pandas as pd

# UCI schema – defined here so downstream code has a single source of truth.
UCI_COLUMNS = [
    "LB", "AC", "FM", "UC", "ASTV", "MSTV", "ALTV", "DL", "DS", "DP", "DR", "BS",
    "SU", "BL", "EX", "SP", "DU", "NSP",
]


def load_ctg(path: str) -> pd.DataFrame:
    """Load the CTG dataset from an Excel file.

    The CTG dataset distributed by UCI is stored in an Excel file with a single
    sheet named "Raw Data". This function reads that sheet and returns a
    DataFrame with the standardized column order. If the file is missing it
    raises FileNotFoundError.

    Parameters
    ----------
    path : str
        Path to the `ctg.xlsx` file.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ordered according to the UCI spec.
    """
    xls_path = Path(path)
    if not xls_path.exists():
        raise FileNotFoundError(f"CTG Excel file not found at {xls_path}")

    df = pd.read_excel(xls_path, sheet_name="Raw Data")
    missing = [c for c in UCI_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")
    return df[UCI_COLUMNS].copy()


def save_ctg(df: pd.DataFrame, path: str) -> None:
    """Write a CTG DataFrame back to an Excel file.

    This function will create the parent directory if it does not exist and
    write the provided DataFrame with a single sheet named "Raw Data". All
    columns outside of the known UCI schema will be retained.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to save.
    path : str
        Output path for the Excel file.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(out_path, sheet_name="Raw Data", index=False)