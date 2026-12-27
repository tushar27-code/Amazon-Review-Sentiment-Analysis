
import json
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

RAW_PATH = (
    BASE_DIR / "data/raw/amazon_reviews_raw.csv"
)

ENRICHED_PATH = (
    BASE_DIR /
    "data/processed/amazon_reviews_enriched.csv"
)

CLEAN_PATH = (
    BASE_DIR /
    "data/processed/amazon_reviews_cleaned.csv"
)

EXCLUDED_PATH = (
    BASE_DIR /
    "data/processed/excluded_reviews.csv"
)

raw = pd.read_csv(RAW_PATH)

enriched = pd.read_csv(ENRICHED_PATH)

df = pd.read_csv(
    CLEAN_PATH,
    keep_default_na=False
)

excluded = pd.read_csv(EXCLUDED_PATH)

normalized = (
    df["clean_review_text"]
    .str.lower()
    .str.strip()
)

expected_sentiment = df["rating"].map({
    1: "Negative",
    2: "Negative",
    3: "Neutral",
    4: "Positive",
    5: "Positive"
})

checks = {
    "Enrichment preserved raw review count":
        len(enriched) == len(raw),

    "Cleaning records reconciled":
        len(df) + len(excluded) == len(raw),

    "Unique review IDs":
        df["review_id"].is_unique,

    "No duplicate cleaned review texts":
        normalized.is_unique,

    "No empty cleaned text":
        normalized.ne("").all(),

    "Minimum character length":
        df["character_count"].ge(10).all(),

    "Minimum word count":
        df["word_count"].ge(2).all(),

    "Valid review ratings":
        df["rating"].isin([1, 2, 3, 4, 5]).all(),

    "Correct sentiment mapping":
        df["sentiment"].eq(expected_sentiment).all(),

    "Three sentiment classes retained":
        df["sentiment"].nunique() == 3,

    "Five categories retained":
        df["category"].nunique() == 5,

    "Valid review dates":
        pd.to_datetime(
            df["review_date"],
            errors="coerce"
        ).notna().all(),

    "Accepted language values":
        df["language"].isin([
            "en",
            "undetermined"
        ]).all(),

    "No empty model input":
        df["model_text"].str.strip().ne("").all(),

    "Original review text preserved":
        df.set_index("review_id")["review_text"].eq(
            raw.set_index("review_id")["review_text"]
            .reindex(df["review_id"])
        ).all(),

    "No overlap between retained and excluded IDs":
        not bool(
            set(df["review_id"]) &
            set(excluded["review_id"])
        )
}

checks = {
    key: bool(value)
    for key, value in checks.items()
}

print("=" * 70)
print("CLEANED DATASET VERIFICATION")
print("=" * 70)

print("\nRaw reviews:", len(raw))
print("Enriched reviews:", len(enriched))
print("Cleaned reviews:", len(df))
print("Excluded reviews:", len(excluded))
print("Total columns:", len(df.columns))

print("\nSentiment distribution:")
print(df["sentiment"].value_counts())

print("\nLanguage distribution:")
print(df["language"].value_counts())

print("\nCategory distribution:")
print(df["category"].value_counts())

print("\nMetadata coverage:")
print(df["metadata_matched"].value_counts())

print("\nValidation checks:")

for check, result in checks.items():

    status = "PASSED" if result else "FAILED"

    print(f"{check}: {status}")

report = {
    "raw_reviews": len(raw),
    "cleaned_reviews": len(df),
    "excluded_reviews": len(excluded),
    "checks_passed": sum(checks.values()),
    "total_checks": len(checks),
    "verification_status": (
        "PASSED" if all(checks.values())
        else "NEEDS REVIEW"
    ),
    "checks": checks
}

with open(
    BASE_DIR / "reports/cleaned_data_verification.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(report, file, indent=4)

print("\n" + "=" * 70)

print(
    f"Checks passed: "
    f"{sum(checks.values())}/{len(checks)}"
)

print(
    "FINAL STATUS:",
    report["verification_status"]
)

print("=" * 70)
