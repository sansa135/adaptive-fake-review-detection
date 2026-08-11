"""
Assembles the final model-ready feature matrix from a raw review log by
combining behavioral features with a couple of lightweight review-level
signals (rating, verified flag, review length) and one-hot category info.
"""
from __future__ import annotations

import pandas as pd

from .behavioral_features import build_behavioral_features, BEHAVIORAL_FEATURE_COLUMNS

EXTRA_NUMERIC_COLUMNS = ["rating", "review_length", "helpful_votes"]
FLAG_COLUMNS = ["verified_purchase"]

MODEL_FEATURE_COLUMNS = BEHAVIORAL_FEATURE_COLUMNS + EXTRA_NUMERIC_COLUMNS + FLAG_COLUMNS


def build_feature_matrix(raw_df: pd.DataFrame, history_window: int = 20) -> pd.DataFrame:
    """
    Returns a DataFrame with:
      - identifying columns: review_id, reviewer_id, timestamp
      - all MODEL_FEATURE_COLUMNS (numeric, ready for a classifier)
      - label (0 = genuine, 1 = fake), if present in raw_df
    Sorted by timestamp ascending, which is required for the streaming
    (prequential) evaluation used by the adaptive trainer.
    """
    feat_df = build_behavioral_features(raw_df, history_window=history_window)
    feat_df["verified_purchase"] = feat_df["verified_purchase"].astype(int)

    keep_cols = ["review_id", "reviewer_id", "timestamp"] + MODEL_FEATURE_COLUMNS
    if "label" in feat_df.columns:
        keep_cols.append("label")

    out = feat_df[keep_cols].sort_values("timestamp").reset_index(drop=True)
    return out


def row_to_river_dict(row: pd.Series) -> dict:
    """Convert one feature row into the dict format River's online models expect."""
    return {col: float(row[col]) for col in MODEL_FEATURE_COLUMNS}
