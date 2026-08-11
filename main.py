"""
End-to-end pipeline: raw review log -> behavioral features -> adaptive
online training with drift detection -> prequential evaluation & reports.

Usage
-----
python main.py --input outputs/reviews.csv --out_dir outputs
"""
import argparse
import os

import pandas as pd

from src.feature_engineering import build_feature_matrix
from src.evaluate import run_prequential_evaluation, save_evaluation_artifacts


def main():
    parser = argparse.ArgumentParser(description="Adaptive fake review detection pipeline")
    parser.add_argument("--input", type=str, default="outputs/reviews.csv",
                         help="Path to raw review CSV (see data/generate_synthetic_data.py)")
    parser.add_argument("--out_dir", type=str, default="outputs")
    parser.add_argument("--history_window", type=int, default=20,
                         help="Max prior reviews per reviewer considered for behavioral features")
    parser.add_argument("--batch_size", type=int, default=200,
                         help="Batch size for prequential evaluation reporting")
    parser.add_argument("--base_model", type=str, default="logistic_regression",
                         choices=["logistic_regression", "hoeffding_tree"])
    parser.add_argument("--drift_delta", type=float, default=0.002,
                         help="ADWIN sensitivity; smaller = more sensitive to drift")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        raise FileNotFoundError(
            f"'{args.input}' not found. Generate it first with:\n"
            f"  python data/generate_synthetic_data.py --out {args.input}"
        )

    print(f"[1/4] Loading raw reviews from {args.input} ...")
    raw_df = pd.read_csv(args.input)
    print(f"      {len(raw_df)} reviews, {raw_df['reviewer_id'].nunique()} reviewers")

    print("[2/4] Building behavioral feature matrix (this scans per-reviewer history)...")
    feat_df = build_feature_matrix(raw_df, history_window=args.history_window)
    os.makedirs(args.out_dir, exist_ok=True)
    feat_df.to_csv(os.path.join(args.out_dir, "features.csv"), index=False)
    print(f"      Wrote features.csv with {feat_df.shape[1]} columns")

    print(f"[3/4] Running adaptive online training + prequential evaluation "
          f"(base_model={args.base_model}, batch_size={args.batch_size})...")
    results = run_prequential_evaluation(
        feat_df, batch_size=args.batch_size,
        base_model=args.base_model, drift_delta=args.drift_delta,
    )
    fm = results["final_metrics"]
    print(f"      Final cumulative metrics -> "
          f"accuracy={fm['accuracy']:.3f} f1={fm['f1']:.3f} "
          f"precision={fm['precision']:.3f} recall={fm['recall']:.3f}")
    print(f"      Concept drift events detected: {len(results['drift_points'])}")

    print(f"[4/4] Saving reports and plots to {args.out_dir}/ ...")
    save_evaluation_artifacts(results, feat_df, args.out_dir)
    print("Done. See outputs/model_report.txt and outputs/performance_over_time.png")


if __name__ == "__main__":
    main()
