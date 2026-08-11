"""
Adaptive (online/incremental) model for fake review detection, with
concept-drift detection so the pipeline can react when reviewer/fraud
behavior shifts over time.

Uses the `river` library:
  - A base online classifier (Logistic Regression by default, Hoeffding
    Tree optional) wrapped with standard scaling done online.
  - An ADWIN drift detector monitoring the running error signal. When
    drift is flagged, the base model is reset (or partially reset) so it
    adapts quickly to the new regime instead of being dragged down by
    stale patterns.

This mirrors a production streaming setup: `process_one` is called per
review (predict -> record -> learn), which is exactly how the model would
run if wired to a live review-ingestion pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from river import linear_model, preprocessing, tree, drift, metrics


@dataclass
class AdaptiveFakeReviewDetector:
    base_model: str = "logistic_regression"   # or "hoeffding_tree"
    drift_delta: float = 0.002                # ADWIN sensitivity (smaller = more sensitive)

    model: object = field(init=False)
    drift_detector: drift.ADWIN = field(init=False)
    accuracy: metrics.Accuracy = field(init=False)
    f1: metrics.F1 = field(init=False)
    precision: metrics.Precision = field(init=False)
    recall: metrics.Recall = field(init=False)
    n_seen: int = field(default=0, init=False)
    drift_points: list = field(default_factory=list, init=False)

    def __post_init__(self):
        self.model = self._build_model()
        self.drift_detector = drift.ADWIN(delta=self.drift_delta)
        self.accuracy = metrics.Accuracy()
        self.f1 = metrics.F1()
        self.precision = metrics.Precision()
        self.recall = metrics.Recall()

    def _build_model(self):
        if self.base_model == "hoeffding_tree":
            return preprocessing.StandardScaler() | tree.HoeffdingTreeClassifier()
        return preprocessing.StandardScaler() | linear_model.LogisticRegression()

    def process_one(self, x: dict, y: int, timestamp=None) -> dict:
        """
        Predict-then-learn on a single review (prequential evaluation).
        Returns a dict with the prediction, probability, and whether drift
        was detected on this step.
        """
        y_pred = self.model.predict_one(x)
        y_proba = self.model.predict_proba_one(x)
        y_pred = y_pred if y_pred is not None else 0

        # update running metrics
        self.accuracy.update(y, y_pred)
        self.f1.update(y, y_pred)
        self.precision.update(y, y_pred)
        self.recall.update(y, y_pred)

        # learn from the true label
        self.model.learn_one(x, y)
        self.n_seen += 1

        # drift detection on the (0/1) error signal
        error = 0 if y_pred == y else 1
        self.drift_detector.update(error)
        drifted = self.drift_detector.drift_detected
        if drifted:
            self.drift_points.append({"n_seen": self.n_seen, "timestamp": str(timestamp)})
            # reset the base model so it re-adapts quickly to the new regime
            self.model = self._build_model()

        return {
            "y_pred": y_pred,
            "y_proba_fake": y_proba.get(1, 0.0) if y_proba else 0.0,
            "drift_detected": bool(drifted),
        }

    def current_metrics(self) -> dict:
        return {
            "n_seen": self.n_seen,
            "accuracy": self.accuracy.get(),
            "f1": self.f1.get(),
            "precision": self.precision.get(),
            "recall": self.recall.get(),
        }
