
import json
from pathlib import Path

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    classification_report,
    confusion_matrix
)


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR /
    "data/processed/amazon_reviews_cleaned.csv"
)

AUDIT_PATH = (
    BASE_DIR /
    "reports/sentiment_label_audit_completed.csv"
)

REPORT_PATH = (
    BASE_DIR /
    "reports/sentiment_audit_results.json"
)

df = pd.read_csv(DATA_PATH)

audit = pd.read_csv(
    AUDIT_PATH,
    keep_default_na=False
)

audit["manual_sentiment"] = (
    audit["manual_sentiment"]
    .str.strip()
    .str.title()
)

labels = [
    "Negative",
    "Neutral",
    "Positive"
]

allowed = labels + ["Uncertain"]

if not audit["manual_sentiment"].isin(allowed).all():

    raise ValueError(
        "Audit contains blank or invalid annotations."
    )

merged = audit.merge(
    df[["review_id", "sentiment"]],
    on="review_id",
    how="left",
    validate="one_to_one"
)

if merged["sentiment"].isna().any():

    raise ValueError("Unmatched audit review IDs")

valid = merged[
    merged["manual_sentiment"].isin(labels)
].copy()

if valid.empty:

    raise ValueError("No evaluable annotations")

agreement = accuracy_score(
    valid["manual_sentiment"],
    valid["sentiment"]
)

kappa = cohen_kappa_score(
    valid["manual_sentiment"],
    valid["sentiment"],
    labels=labels
)

matrix = confusion_matrix(
    valid["manual_sentiment"],
    valid["sentiment"],
    labels=labels
)

report = {
    "audited_reviews": len(merged),
    "evaluable_reviews": len(valid),
    "uncertain_reviews": len(merged) - len(valid),
    "label_agreement_percentage": round(
        agreement * 100,
        2
    ),
    "cohen_kappa": (
        round(float(kappa), 4)
        if pd.notna(kappa)
        else None
    ),
    "classification_report": classification_report(
        valid["manual_sentiment"],
        valid["sentiment"],
        labels=labels,
        output_dict=True,
        zero_division=0
    ),
    "confusion_matrix": matrix.tolist(),
    "label_order": labels
}

with open(
    REPORT_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(report, file, indent=4)

print("=" * 60)
print("SENTIMENT LABEL QUALITY AUDIT")
print("=" * 60)

print("Audited reviews:", len(merged))
print("Evaluable reviews:", len(valid))

print(
    "Label agreement:",
    round(agreement * 100, 2),
    "%"
)

print("Cohen's Kappa:", kappa)

print("\nConfusion matrix:")

print(
    pd.DataFrame(
        matrix,
        index=labels,
        columns=labels
    )
)

print("\nClassification report:")

print(
    classification_report(
        valid["manual_sentiment"],
        valid["sentiment"],
        labels=labels,
        zero_division=0
    )
)

print("\nAudit report:", REPORT_PATH)
