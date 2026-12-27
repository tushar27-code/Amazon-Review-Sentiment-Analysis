
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prediction_engine import SentimentPredictor

from business_analytics import (
    load_review_data,
    calculate_kpis,
    sentiment_distribution,
    category_summary,
    yearly_trends,
    product_summary,
    filter_reviews
)

BASE_DIR = Path(__file__).resolve().parent.parent

print("=" * 70)
print("STREAMLIT APPLICATION VERIFICATION")
print("=" * 70)

predictor = SentimentPredictor()

df = load_review_data()

kpis = calculate_kpis(df)
distribution = sentiment_distribution(df)
categories = category_summary(df)
trends = yearly_trends(df)

products = product_summary(
    df,
    minimum_reviews=2
)

sample = pd.DataFrame({
    "review_title": [
        "Excellent",
        "Disappointed",
        "Average",
        ""
    ],
    "review_text": [
        "Amazing quality and great value.",
        "Stopped working after two days.",
        "It works but could be better.",
        ""
    ]
})

batch = predictor.predict_batch(
    sample,
    text_column="review_text",
    title_column="review_title"
)

single = predictor.predict_single(
    "Amazing quality and great value.",
    "Excellent"
)

successful = batch[
    batch["prediction_status"] == "Success"
]

probability_columns = [
    "negative_probability",
    "neutral_probability",
    "positive_probability"
]

probability_matrix = successful[
    probability_columns
].to_numpy()

empty_review_handled = False

try:
    predictor.predict_single("")
except ValueError:
    empty_review_handled = True

category_name = df["category_name"].iloc[0]

filtered = filter_reviews(
    df,
    categories=[category_name]
)

with open(
    BASE_DIR / "reports/final_evaluation_summary.json",
    encoding="utf-8"
) as file:
    evaluation = json.load(file)

checks = {
    "Streamlit application file exists": (
        (BASE_DIR / "app.py").exists()
    ),

    "Streamlit configuration exists": (
        (BASE_DIR / ".streamlit/config.toml").exists()
    ),

    "Review dataset loaded": (
        len(df) == 19864
    ),

    "Five product categories available": (
        kpis["categories"] == 5
    ),

    "Business KPI totals correct": (
        kpis["total_reviews"] == len(df)
    ),

    "Sentiment totals reconciled": (
        distribution["reviews"].sum() == len(df)
    ),

    "Category totals reconciled": (
        categories["reviews"].sum() == len(df)
    ),

    "Historical trends available": (
        not trends.empty
    ),

    "Product analysis available": (
        not products.empty
    ),

    "Category filter working": (
        len(filtered) > 0
        and filtered["category_name"].nunique() == 1
    ),

    "Single prediction valid": (
        single["sentiment"]
        in ["Positive", "Neutral", "Negative"]
    ),

    "Single probability sum valid": (
        np.isclose(
            sum(single["probabilities"].values()),
            1.0
        )
    ),

    "Empty single review handled": (
        empty_review_handled
    ),

    "Batch row count preserved": (
        len(batch) == len(sample)
    ),

    "Three batch predictions successful": (
        len(successful) == 3
    ),

    "Batch probabilities valid": (
        len(successful) > 0
        and np.isfinite(probability_matrix).all()
        and (probability_matrix >= 0).all()
        and (probability_matrix <= 1).all()
        and np.allclose(
            probability_matrix.sum(axis=1),
            1.0
        )
    ),

    "Empty batch review handled": (
        batch.iloc[3]["prediction_status"]
        == "Empty review"
    ),

    "Empty batch review flagged": (
        bool(batch.iloc[3]["manual_review_required"])
    ),

    "Single and batch predictions consistent": (
        batch.iloc[0]["predicted_sentiment"]
        == single["sentiment"]
    ),

    "Single and batch confidence consistent": (
        np.isclose(
            batch.iloc[0]["prediction_confidence"],
            single["confidence"]
        )
    ),

    "Evaluation reports available": (
        evaluation["evaluation_status"] == "COMPLETED"
    ),

    "All evaluation visualizations available": (
        len(list(
            (
                BASE_DIR
                / "reports/figures/model_evaluation"
            ).glob("*.png")
        )) == 13
    )
}

checks = {
    name: bool(value)
    for name, value in checks.items()
}

print("\nVERIFICATION CHECKS")
print("-" * 70)

for name, status in checks.items():
    print(
        f"{name}: "
        f"{'PASSED' if status else 'FAILED'}"
    )

passed = sum(checks.values())

status = (
    "PASSED"
    if all(checks.values())
    else "FAILED"
)

summary = {
    "application": "Amazon Review Sentiment Analysis System",
    "model": evaluation["model"],
    "dataset_reviews": len(df),
    "checks_passed": passed,
    "total_checks": len(checks),
    "verification_status": status,
    "checks": checks
}

output_path = (
    BASE_DIR / "reports/application_verification.json"
)

output_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(
    output_path,
    "w",
    encoding="utf-8"
) as file:
    json.dump(summary, file, indent=4)

print("\n" + "=" * 70)
print("FINAL APPLICATION VERIFICATION")
print("=" * 70)

print("Model:", evaluation["model"])
print("Dataset reviews:", len(df))
print(f"Checks passed: {passed}/{len(checks)}")
print("FINAL STATUS:", status)
print("Verification report:", output_path)

if status != "PASSED":
    raise SystemExit(1)
