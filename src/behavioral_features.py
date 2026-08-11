"""
Behavioral feature computation.

Given a raw review log (see schema in data/generate_synthetic_data.py),
compute per-review behavioral features that describe the *reviewer's*
posting pattern up to and including that review. Features are computed
causally (only using information available up to each review's timestamp)
so they can be reused unmodified in a streaming/online setting.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import text_similarity, median_split_ratio, safe_div


BEHAVIORAL_FEATURE_COLUMNS = [
    "review_count_so_far",
    "reviews_per_day",
    "burstiness_score",
    "avg_rating",
    "rating_std",
    "extreme_rating_ratio",
    "rating_deviation",
    "verified_purchase_ratio",
    "avg_review_length",
    "review_length_std",
    "duplicate_content_ratio",
    "account_age_at_review_days",
    "distinct_categories_per_day",
    "helpful_vote_ratio",
    "time_since_last_review_hrs",
]


def compute_product_avg_ratings(df: pd.DataFrame) -> dict:
    """Global (causal-safe enough for this use case) average rating per product."""
    return df.groupby("product_id")["rating"].mean().to_dict()


def _reviewer_history_features(hist: pd.DataFrame, current_row: pd.Series) -> dict:
    """Compute behavioral features for `current_row` using its reviewer's
    prior review history `hist` (all reviews by the same reviewer up to and
    including the current one, sorted by timestamp)."""

    ratings = hist["rating"].to_numpy()
    lengths = hist["review_length"].to_numpy()
    verified = hist["verified_purchase"].to_numpy()
    helpful = hist["helpful_votes"].to_numpy()
    timestamps = hist["timestamp"]

    n = len(hist)
    account_created = hist["account_created"].iloc[0]
    current_time = current_row["timestamp"]

    account_age_days = max((current_time - account_created).total_seconds() / 86400.0, 0.0)
    span_days = max((timestamps.iloc[-1] - timestamps.iloc[0]).total_seconds() / 86400.0, 1.0 / 24)

    reviews_per_day = safe_div(n, span_days)

    # burstiness: fraction of the reviewer's reviews posted within 24h of
    # another review by the same reviewer
    if n > 1:
        diffs_hrs = timestamps.diff().dt.total_seconds().dropna() / 3600.0
        burst_flags = (diffs_hrs <= 24).sum()
        burstiness_score = safe_div(burst_flags, n - 1)
        time_since_last_hrs = float(diffs_hrs.iloc[-1])
    else:
        burstiness_score = 0.0
        time_since_last_hrs = 9999.0

    avg_rating = float(np.mean(ratings))
    rating_std = float(np.std(ratings)) if n > 1 else 0.0
    extreme_ratio = float(np.mean((ratings == 1) | (ratings == 5)))

    verified_ratio = float(np.mean(verified))
    avg_len = float(np.mean(lengths))
    len_std = float(np.std(lengths)) if n > 1 else 0.0

    # near-duplicate content ratio: compare each review's text against the
    # others written by this reviewer; flag if similarity > 0.75
    texts = hist["review_text"].tolist()
    if n > 1:
        dup_flags = 0
        for i in range(n):
            for j in range(n):
                if i != j and text_similarity(texts[i], texts[j]) > 0.75:
                    dup_flags += 1
                    break
        duplicate_ratio = safe_div(dup_flags, n)
    else:
        duplicate_ratio = 0.0

    distinct_categories = hist["category"].nunique()
    distinct_categories_per_day = safe_div(distinct_categories, span_days)

    helpful_ratio = median_split_ratio(helpful)

    return {
        "review_count_so_far": n,
        "reviews_per_day": reviews_per_day,
        "burstiness_score": burstiness_score,
        "avg_rating": avg_rating,
        "rating_std": rating_std,
        "extreme_rating_ratio": extreme_ratio,
        "verified_purchase_ratio": verified_ratio,
        "avg_review_length": avg_len,
        "review_length_std": len_std,
        "duplicate_content_ratio": duplicate_ratio,
        "account_age_at_review_days": account_age_days,
        "distinct_categories_per_day": distinct_categories_per_day,
        "helpful_vote_ratio": helpful_ratio,
        "time_since_last_review_hrs": time_since_last_hrs,
    }


def build_behavioral_features(df: pd.DataFrame, history_window: int = 20) -> pd.DataFrame:
    """
    Compute behavioral features for every review in `df`.

    Parameters
    ----------
    df : DataFrame with the raw review schema (see generator docstring).
    history_window : max number of prior reviews (by the same reviewer) to
        consider, to keep computation bounded for very active reviewers.

    Returns
    -------
    DataFrame indexed like `df`, with behavioral feature columns plus
    `rating_deviation` (needs global product averages) appended.
    """
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["account_created"] = pd.to_datetime(df["account_created"])
    df = df.sort_values(["reviewer_id", "timestamp"]).reset_index(drop=True)

    product_avg = compute_product_avg_ratings(df)

    feature_rows = []
    for reviewer_id, group in df.groupby("reviewer_id", sort=False):
        group = group.sort_values("timestamp").reset_index(drop=True)
        for idx in range(len(group)):
            lo = max(0, idx - history_window + 1)
            hist = group.iloc[lo: idx + 1]
            current_row = group.iloc[idx]
            feats = _reviewer_history_features(hist, current_row)

            # rating deviation from product average, using history up to now
            devs = [
                abs(r - product_avg.get(p, r))
                for r, p in zip(hist["rating"], hist["product_id"])
            ]
            feats["rating_deviation"] = float(np.mean(devs)) if devs else 0.0

            feats["review_id"] = current_row["review_id"]
            feature_rows.append(feats)

    feat_df = pd.DataFrame(feature_rows)
    out = df.merge(feat_df, on="review_id", how="left")
    return out
