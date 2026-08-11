"""Shared helper functions used across the pipeline."""
from difflib import SequenceMatcher

import numpy as np
import pandas as pd


def text_similarity(a: str, b: str) -> float:
    """Cheap near-duplicate detector (ratio in [0, 1])."""
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def to_datetime(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series)


def safe_div(numerator, denominator, default=0.0):
    return numerator / denominator if denominator else default


def median_split_ratio(values: np.ndarray) -> float:
    """Fraction of values >= median (used for helpful-vote ratio)."""
    if len(values) == 0:
        return 0.0
    med = np.median(values)
    return float(np.mean(values >= med))
