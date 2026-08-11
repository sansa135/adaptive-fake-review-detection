"""
Prequential (test-then-train) evaluation of the adaptive detector over the
full, time-ordered stream of reviews, plus reporting utilities.
"""
from __future__ import annotations

import json
import os

import pandas as pd
from sklearn.metrics import classification_report

from .adaptive_trainer import AdaptiveFakeReviewDetector
from .feature_engineering import row_to_river_dict


def run_prequential_evaluation(feat_df: pd.DataFrame, batch_size: int = 200,
                                base_model: str = "logistic_regression",
                                drift_delta: float = 0.002) -> dict:
    """
    Streams `feat_df` (already sorted by timestamp) through the adaptive
    detector one review at a time, aggregating metrics every `batch_size`
    reviews so we can see performance evolve over time.

    Returns a dict with:
      - batch_metrics: DataFrame of accuracy/precision/recall/f1 per batch
      - drift_points: list of dicts where drift was detected
      - y_true / y_pred: full prediction history (for a final classification report)
      - detector: the fitted AdaptiveFakeReviewDetector
    """
    detector = AdaptiveFakeReviewDetector(base_model=base_model, drift_delta=drift_delta)

    y_true_all, y_pred_all = [], []
    batch_rows = []
    batch_correct = 0
    batch_tp = batch_fp = batch_fn = 0

    def flush_batch(batch_end_idx):
        nonlocal batch_correct, batch_tp, batch_fp, batch_fn
        n = batch_end_idx - (batch_end_idx // batch_size) * batch_size if False else batch_size
        precision = batch_tp / (batch_tp + batch_fp) if (batch_tp + batch_fp) else 0.0
        recall = batch_tp / (batch_tp + batch_fn) if (batch_tp + batch_fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        batch_rows.append({
            "batch_end_index": batch_end_idx,
            "batch_accuracy": batch_correct / batch_size,
            "batch_precision": precision,
            "batch_recall": recall,
            "batch_f1": f1,
            "cumulative_accuracy": detector.accuracy.get(),
        })
        batch_correct = 0
        batch_tp = batch_fp = batch_fn = 0

    for i, row in feat_df.iterrows():
        x = row_to_river_dict(row)
        y = int(row["label"])
        result = detector.process_one(x, y, timestamp=row["timestamp"])

        y_true_all.append(y)
        y_pred_all.append(result["y_pred"])

        if result["y_pred"] == y:
            batch_correct += 1
        if result["y_pred"] == 1 and y == 1:
            batch_tp += 1
        elif result["y_pred"] == 1 and y == 0:
            batch_fp += 1
        elif result["y_pred"] == 0 and y == 1:
            batch_fn += 1

        if (i + 1) % batch_size == 0:
            flush_batch(i + 1)

    # flush any remaining partial batch
    remaining = len(feat_df) % batch_size
    if remaining:
        batch_rows.append({
            "batch_end_index": len(feat_df),
            "batch_accuracy": batch_correct / remaining,
            "batch_precision": batch_tp / (batch_tp + batch_fp) if (batch_tp + batch_fp) else 0.0,
            "batch_recall": batch_tp / (batch_tp + batch_fn) if (batch_tp + batch_fn) else 0.0,
            "batch_f1": 0.0,
            "cumulative_accuracy": detector.accuracy.get(),
        })

    batch_metrics = pd.DataFrame(batch_rows)
    return {
        "batch_metrics": batch_metrics,
        "drift_points": detector.drift_points,
        "y_true": y_true_all,
        "y_pred": y_pred_all,
        "detector": detector,
        "final_metrics": detector.current_metrics(),
    }


def save_evaluation_artifacts(results: dict, feat_df: pd.DataFrame, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)

    results["batch_metrics"].to_csv(os.path.join(out_dir, "prequential_metrics.csv"), index=False)

    with open(os.path.join(out_dir, "drift_points.json"), "w") as f:
        json.dump(results["drift_points"], f, indent=2)

    report = classification_report(results["y_true"], results["y_pred"],
                                     target_names=["genuine", "fake"], digits=3)
    with open(os.path.join(out_dir, "model_report.txt"), "w") as f:
        f.write("Adaptive Fake Review Detector - Final Report\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Total reviews processed: {len(feat_df)}\n")
        f.write(f"Drift events detected: {len(results['drift_points'])}\n\n")
        f.write(report)

    _plot_performance_over_time(results, out_dir)


def _plot_performance_over_time(results: dict, out_dir: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bm = results["batch_metrics"]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(bm["batch_end_index"], bm["batch_accuracy"], label="Batch accuracy", marker="o", markersize=3)
    ax.plot(bm["batch_end_index"], bm["batch_f1"], label="Batch F1 (fake class)", marker="s", markersize=3)
    ax.plot(bm["batch_end_index"], bm["cumulative_accuracy"], label="Cumulative accuracy", linestyle="--")

    for dp in results["drift_points"]:
        ax.axvline(dp["n_seen"], color="red", alpha=0.4, linestyle=":")

    if results["drift_points"]:
        ax.axvline(results["drift_points"][0]["n_seen"], color="red", alpha=0.4,
                   linestyle=":", label="Drift detected")

    ax.set_xlabel("Reviews processed (time-ordered)")
    ax.set_ylabel("Score")
    ax.set_title("Adaptive Fake Review Detector - Performance Over Time")
    ax.legend(loc="lower right")
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "performance_over_time.png"), dpi=150)
    plt.close(fig)
