"""
Synthetic reviewer/review dataset generator.

Generates a raw review log with the schema below and injects two kinds of
reviewers: genuine and fake, each with distinct behavioral signatures. Fake
reviewer behavior also *drifts* partway through the timeline (simulating
fraudsters changing tactics), which is what makes the "adaptive" part of
the pipeline meaningful to evaluate.

Output CSV schema
------------------
review_id                 : str
reviewer_id                : str
product_id                 : str
category                   : str
rating                      : int (1-5)
review_text                 : str
review_length               : int (word count)
timestamp                   : ISO datetime string
account_created              : ISO datetime string
verified_purchase            : bool
helpful_votes                : int
label                        : 0 = genuine, 1 = fake

Usage
-----
python data/generate_synthetic_data.py --n_reviewers 4000 --out outputs/reviews.csv
"""
import argparse
import random
import string
import uuid
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

try:
    from faker import Faker
    fake = Faker()
except ImportError:
    fake = None

CATEGORIES = [
    "electronics", "home_kitchen", "beauty", "sports", "toys",
    "books", "clothing", "grocery", "automotive", "office",
]

GENUINE_TEMPLATES = [
    "Works well for what I needed, took a few days to arrive but no complaints.",
    "Decent quality, a bit pricier than I expected but does the job.",
    "Not bad, had a minor issue with the packaging but the product itself is fine.",
    "I've used this for a few weeks now and it's holding up well.",
    "Good value overall, would consider buying again.",
    "It's okay, nothing special but does what it says.",
    "Really happy with this purchase, exceeded my expectations.",
    "Disappointed, the material feels cheaper than the photos suggested.",
]

FAKE_TEMPLATES = [
    "Amazing product!!! Best purchase ever!!! 5 stars!!!",
    "Highly recommend this to everyone, changed my life!",
    "Perfect in every way, exactly as described, will buy again!",
    "Excellent quality excellent service excellent everything!",
    "This is the best thing I have ever bought, 10/10!",
]


def _rand_text(templates, min_extra=0, max_extra=15):
    base = random.choice(templates)
    if fake and random.random() < 0.4:
        base += " " + fake.sentence(nb_words=random.randint(3, 10))
    return base


def _word_count(text):
    return len(text.split())


def generate(n_reviewers=4000, fake_ratio=0.22, seed=42, start_date="2024-01-01", days=240):
    random.seed(seed)
    np.random.seed(seed)

    start = datetime.fromisoformat(start_date)
    products = [f"P{idx:05d}" for idx in range(600)]
    product_category = {p: random.choice(CATEGORIES) for p in products}
    # each product has a "true" quality that drives its average rating
    product_quality = {p: np.clip(np.random.normal(3.6, 0.7), 1, 5) for p in products}

    rows = []
    n_fake_reviewers = int(n_reviewers * fake_ratio)
    reviewer_ids = [f"U{idx:06d}" for idx in range(n_reviewers)]
    fake_reviewer_ids = set(random.sample(reviewer_ids, n_fake_reviewers))

    for reviewer_id in reviewer_ids:
        is_fake = reviewer_id in fake_reviewer_ids

        # account age: fake accounts skew newer
        if is_fake:
            account_created = start + timedelta(days=random.randint(0, days - 5))
        else:
            account_created = start - timedelta(days=random.randint(10, 1500))

        # fake reviewers post in bursts, genuine reviewers post sparsely
        if is_fake:
            n_reviews = np.random.choice([3, 5, 8, 12, 20], p=[0.15, 0.25, 0.3, 0.2, 0.1])
        else:
            n_reviews = np.random.choice([1, 2, 3, 4, 5], p=[0.35, 0.3, 0.2, 0.1, 0.05])

        # pick a burst anchor time (used heavily by fake reviewers)
        anchor_offset = random.randint(0, days - 1)
        anchor_time = account_created + timedelta(days=max(0, anchor_offset))

        # concept drift: after day 150 (of the `days` window), fake reviewers
        # change tactics -> less extreme ratings, longer/varied text, to evade
        # naive detectors. This is what the adaptive model needs to catch.
        drift_day = int(days * 0.62)

        reviewed_products = random.sample(products, min(n_reviews, len(products)))
        for i, product_id in enumerate(reviewed_products):
            if is_fake:
                # burst posting: reviews clustered within hours/a couple days of the anchor
                jitter_hours = np.random.exponential(scale=6) if random.random() < 0.8 else np.random.uniform(0, 72)
                review_time = anchor_time + timedelta(hours=jitter_hours * (i + 1) / max(1, n_reviews))
            else:
                spread_days = random.randint(0, days - 1)
                review_time = account_created + timedelta(days=min(spread_days, days - 1), hours=random.uniform(0, 24))

            review_time = max(review_time, account_created)
            day_index = (review_time - start).days
            post_drift = day_index >= drift_day

            if is_fake:
                if not post_drift:
                    rating = np.random.choice([1, 5], p=[0.25, 0.75])
                    text = _rand_text(FAKE_TEMPLATES)
                    verified = random.random() < 0.15
                    helpful = np.random.poisson(0.3)
                else:
                    # post-drift: fraudsters mimic genuine behavior more closely
                    rating = np.random.choice([1, 2, 3, 4, 5], p=[0.1, 0.1, 0.15, 0.25, 0.4])
                    text = _rand_text(GENUINE_TEMPLATES + FAKE_TEMPLATES)
                    verified = random.random() < 0.35
                    helpful = np.random.poisson(0.8)
            else:
                pq = product_quality[product_id]
                rating = int(np.clip(round(np.random.normal(pq, 0.8)), 1, 5))
                text = _rand_text(GENUINE_TEMPLATES)
                verified = random.random() < 0.8
                helpful = np.random.poisson(2.0)

            rows.append({
                "review_id": str(uuid.uuid4())[:8],
                "reviewer_id": reviewer_id,
                "product_id": product_id,
                "category": product_category[product_id],
                "rating": rating,
                "review_text": text,
                "review_length": _word_count(text),
                "timestamp": review_time.isoformat(),
                "account_created": account_created.isoformat(),
                "verified_purchase": verified,
                "helpful_votes": int(helpful),
                "label": int(is_fake),
            })

    df = pd.DataFrame(rows)
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic fake-review dataset")
    parser.add_argument("--n_reviewers", type=int, default=4000)
    parser.add_argument("--fake_ratio", type=float, default=0.22)
    parser.add_argument("--days", type=int, default=240)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="outputs/reviews.csv")
    args = parser.parse_args()

    df = generate(n_reviewers=args.n_reviewers, fake_ratio=args.fake_ratio, seed=args.seed, days=args.days)

    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} reviews from {args.n_reviewers} reviewers "
          f"({df['label'].mean()*100:.1f}% fake) to {args.out}")


if __name__ == "__main__":
    main()
