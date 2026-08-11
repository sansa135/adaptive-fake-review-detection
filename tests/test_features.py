"""
Basic unit tests for behavioral feature engineering.
Run with: python -m pytest tests/ -v   (or: python tests/test_features.py)
"""
import os
import sys
import unittest
from datetime import datetime, timedelta

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.behavioral_features import build_behavioral_features
from src.feature_engineering import build_feature_matrix, MODEL_FEATURE_COLUMNS


def _make_raw_df():
    base = datetime(2024, 1, 1)
    rows = []
    genuine_texts = [
        "Pretty good product overall, happy with it.",
        "Took a while to arrive but works as expected.",
        "Not bad for the price, would consider again.",
    ]
    # genuine reviewer: 3 reviews spread over months, distinct text each time
    for i in range(3):
        rows.append({
            "review_id": f"g{i}", "reviewer_id": "U_genuine", "product_id": f"P{i}",
            "category": "electronics", "rating": 4, "review_text": genuine_texts[i],
            "review_length": 4, "timestamp": (base + timedelta(days=30 * i)).isoformat(),
            "account_created": (base - timedelta(days=400)).isoformat(),
            "verified_purchase": True, "helpful_votes": 3, "label": 0,
        })
    # fake reviewer: 5 reviews within 2 hours, near-identical text
    for i in range(5):
        rows.append({
            "review_id": f"f{i}", "reviewer_id": "U_fake", "product_id": f"P{10+i}",
            "category": "toys", "rating": 5, "review_text": "Amazing product!!! Best purchase ever!!!",
            "review_length": 5, "timestamp": (base + timedelta(minutes=20 * i)).isoformat(),
            "account_created": base.isoformat(),
            "verified_purchase": False, "helpful_votes": 0, "label": 1,
        })
    return pd.DataFrame(rows)


class TestBehavioralFeatures(unittest.TestCase):
    def setUp(self):
        self.raw_df = _make_raw_df()

    def test_output_shape(self):
        out = build_behavioral_features(self.raw_df)
        self.assertEqual(len(out), len(self.raw_df))

    def test_fake_reviewer_has_high_burstiness(self):
        out = build_behavioral_features(self.raw_df)
        fake_last = out[out["reviewer_id"] == "U_fake"].iloc[-1]
        genuine_last = out[out["reviewer_id"] == "U_genuine"].iloc[-1]
        self.assertGreater(fake_last["burstiness_score"], genuine_last["burstiness_score"])

    def test_fake_reviewer_has_higher_duplicate_ratio(self):
        out = build_behavioral_features(self.raw_df)
        fake_last = out[out["reviewer_id"] == "U_fake"].iloc[-1]
        genuine_last = out[out["reviewer_id"] == "U_genuine"].iloc[-1]
        self.assertGreater(fake_last["duplicate_content_ratio"], genuine_last["duplicate_content_ratio"])

    def test_fake_reviewer_has_higher_extreme_rating_ratio(self):
        out = build_behavioral_features(self.raw_df)
        fake_last = out[out["reviewer_id"] == "U_fake"].iloc[-1]
        genuine_last = out[out["reviewer_id"] == "U_genuine"].iloc[-1]
        self.assertGreaterEqual(fake_last["extreme_rating_ratio"], genuine_last["extreme_rating_ratio"])

    def test_feature_matrix_columns_present(self):
        feat = build_feature_matrix(self.raw_df)
        for col in MODEL_FEATURE_COLUMNS:
            self.assertIn(col, feat.columns)

    def test_no_nans_in_features(self):
        feat = build_feature_matrix(self.raw_df)
        self.assertFalse(feat[MODEL_FEATURE_COLUMNS].isna().any().any())


if __name__ == "__main__":
    unittest.main()
