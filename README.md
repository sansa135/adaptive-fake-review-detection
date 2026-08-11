# Adaptive Fake Review Detection based on Reviewer Behavioral Analysis

An end-to-end system that detects fake (spam/deceptive) product reviews by
modeling **reviewer behavior** rather than only review text, and that
**adapts over time** to new fraud patterns using online / incremental
learning with concept-drift detection.

## Why behavioral analysis ?

Fake review text can be paraphrased or AI-generated to evade text
classifiers, but the *behavior* of a fraudulent reviewer is much harder to
disguise: burst posting, rating extremity, low account age at first review,
low verified-purchase ratio, near-duplicate reviews across products, etc.
This project builds a feature set around that behavior and trains a model
that keeps learning as reviewer behavior evolves ("adaptive").

## Key ideas

1. **Behavioral feature engineering** — per-reviewer and per-review features
   computed from raw review logs (no reliance on review text alone).
2. **Adaptive / online learning** — the classifier is trained incrementally,
   one batch (or one review) at a time, using River's online models, so it    
   can be re-deployed as a streaming detector and keeps improving as new
   labeled data arrives.
3. **Concept-drift detection** — an ADWIN drift detector watches the model's
   error rate and flags when reviewer/fraud behavior has shifted, so the
   pipeline can react (e.g. trigger re-training / alerting) instead of
   silently degrading.
4. **Evaluation over time** — instead of a single train/test split, the
   model is scored batch-by-batch (prequential evaluation), which is the
   right way to evaluate a streaming/adaptive system.

## Project structure

```
adaptive-fake-review-detection/
├── README.md
├── requirements.txt
├── main.py                        # orchestrates the full pipeline
├── data/
│   └── generate_synthetic_data.py # synthetic reviewer/review dataset generator
├── src/
│   ├── __init__.py
│   ├── behavioral_features.py     # core behavioral feature computations
│   ├── feature_engineering.py     # builds the final feature matrix
│   ├── adaptive_trainer.py        # online/adaptive model + drift detection
│   ├── evaluate.py                # prequential evaluation + plots
│   └── utils.py                   # shared helpers
├── tests/
│   └── test_features.py           # unit tests for feature engineering
└── outputs/                        # generated data/plots/reports land here
```

## Behavioral features used

| Feature | Description |
|---|---|
| `review_count` | Total reviews written by the reviewer |
| `reviews_per_day` | Posting frequency since account creation |
| `burstiness_score` | Fraction of reviews posted within 24h of another review by the same user |
| `avg_rating` | Reviewer's average star rating |
| `rating_std` | Standard deviation of the reviewer's ratings |
| `extreme_rating_ratio` | Fraction of ratings that are 1★ or 5★ |
| `rating_deviation` | Mean absolute deviation of the reviewer's ratings from each product's average rating |
| `verified_purchase_ratio` | Fraction of reviews marked as verified purchases |
| `avg_review_length` | Average review text length (words) |
| `review_length_std` | Std. dev. of review length |
| `duplicate_content_ratio` | Fraction of the reviewer's reviews that are near-duplicates of their own other reviews |
| `account_age_at_review_days` | Days between account creation and the review |
| `distinct_categories_per_day` | Product-category diversity rate (spam accounts often jump categories fast) |
| `helpful_vote_ratio` | Fraction of reviews with above-median helpful votes |
| `time_since_last_review_hrs` | Hours since the reviewer's previous review |

## Quick start

```bash
pip install -r requirements.txt

# 1) generate a synthetic labeled dataset (reviewers + reviews, with genuine/fake labels)
python data/generate_synthetic_data.py --n_reviewers 4000 --out outputs/reviews.csv

# 2) run the full adaptive pipeline: features -> online training -> drift detection -> evaluation
python main.py --input outputs/reviews.csv --out_dir outputs
```

Outputs land in `outputs/`:
- `reviews.csv` — synthetic raw review log
- `features.csv` — engineered behavioral feature matrix
- `prequential_metrics.csv` — accuracy/F1/precision/recall per evaluation batch
- `drift_points.json` — timestamps where concept drift was detected
- `performance_over_time.png` — plot of adaptive accuracy vs. time, with drift markers
- `model_report.txt` — final classification report

## Notes on "adaptive"

The model in `src/adaptive_trainer.py` uses River's `ADWINClassifier`
wrapper (Adaptive Windowing) around a logistic regression / Hoeffding Tree
base learner. Each new batch of labeled reviews is used to:
1. **Predict first** (as if unlabeled) — this produces the prequential score.
2. **Learn** from the true label (`learn_one` / partial fit).
3. **Check for drift** — if ADWIN signals a change in error rate, the model
   logs a drift event and (optionally) resets its window so it adapts
   faster to the new behavior pattern.

This mirrors how the system would run in production: new reviews stream in,
get scored in real time, and — once moderation confirms fake/genuine labels
— feed back into the model so it keeps adapting.

## Extending this project

- Swap the synthetic data generator for a real dataset (e.g. Yelp/Amazon
  review datasets) by mapping your columns to the schema in
  `data/generate_synthetic_data.py`'s docstring.
- Add graph-based features (reviewer-product bipartite graph, co-review
  collusion detection) in `behavioral_features.py`.
- Add a text-based signal (e.g. embedding similarity) as an additional
  feature alongside the behavioral ones — the pipeline already supports
  arbitrary extra columns.
