
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR /
    "data/processed/amazon_reviews_cleaned.csv"
)

AUDIT_PATH = (
    BASE_DIR /
    "reports/sentiment_label_audit.csv"
)

df = pd.read_csv(INPUT_PATH)

if AUDIT_PATH.exists():

    raise FileExistsError(
        "Audit already exists. "
        "Do not overwrite manual annotations."
    )

samples = []

for category in sorted(df["category"].unique()):

    for sentiment in [
        "Negative",
        "Neutral",
        "Positive"
    ]:

        group = df[
            (df["category"] == category) &
            (df["sentiment"] == sentiment)
        ]

        sample = group.sample(
            n=min(10, len(group)),
            random_state=42
        )

        samples.append(sample)

audit = pd.concat(
    samples,
    ignore_index=True
)

audit = audit.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

audit = audit[
    [
        "review_id",
        "category",
        "clean_review_title",
        "clean_review_text"
    ]
].copy()

audit["manual_sentiment"] = ""
audit["annotation_notes"] = ""

audit.to_csv(
    AUDIT_PATH,
    index=False,
    encoding="utf-8-sig"
)

print("=" * 60)
print("SENTIMENT LABEL AUDIT SAMPLE")
print("=" * 60)

print("Audit reviews:", len(audit))

print("\nCategory distribution:")
print(audit["category"].value_counts())

print("\nAudit file:", AUDIT_PATH)

print("\nAUDIT SAMPLE CREATED")
