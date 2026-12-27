
import json
from pathlib import Path

import pandas as pd


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data/raw/amazon_reviews_raw.csv"
CONFIG_PATH = BASE_DIR / "config/data_collection.json"
REPORT_PATH = BASE_DIR / "reports/data_verification.json"

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    config = json.load(file)

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH, keep_default_na=False)


# =====================================================
# 2. BASIC DATASET INFORMATION
# =====================================================

print("=" * 70)
print("AMAZON REVIEW DATASET VERIFICATION")
print("=" * 70)

print("\n1. Dataset shape:")
print(df.shape)

print("\n2. Dataset columns:")
print(df.columns.tolist())

print("\n3. Data types:")
print(df.dtypes)

print("\n4. Missing or blank values:")
print(df.replace(r"^\s*$", pd.NA, regex=True).isna().sum())

print("\n5. Duplicate rows:")
print(df.duplicated().sum())

print("\n6. Duplicate review IDs:")
print(df["review_id"].duplicated().sum())


# =====================================================
# 3. DUPLICATE TEXT DETECTION
# =====================================================

normalized_text = (
    df["review_text"]
    .fillna("")
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

print("\n7. Duplicate normalized review texts:")
print(normalized_text.duplicated().sum())


# =====================================================
# 4. DATA DISTRIBUTION
# =====================================================

print("\n8. Unique products:")
print(df["parent_asin"].nunique())

print("\n9. Category distribution:")
print(df["category"].value_counts())

print("\n10. Rating distribution:")
print(df["rating"].value_counts().sort_index())

print("\n11. Sentiment distribution:")
print(df["sentiment"].value_counts())

print("\n12. Sentiment percentages:")
print(
    df["sentiment"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\n13. Category-wise sentiment distribution:")

distribution = pd.crosstab(
    df["category"],
    df["sentiment"]
)

print(distribution)


# =====================================================
# 5. ADDITIONAL DATA QUALITY INFORMATION
# =====================================================

print("\n14. Review length statistics:")

lengths = (
    df["review_text"]
    .fillna("")
    .str.split()
    .str.len()
)

print(lengths.describe())

print("\n15. Date range:")

dates = pd.to_datetime(
    df["review_date"],
    errors="coerce"
)

print("Earliest:", dates.min())
print("Latest:", dates.max())
print("Invalid or missing dates:", dates.isna().sum())

print("\n16. Verified purchase distribution:")
print(df["verified_purchase"].value_counts(dropna=False))

print("\n17. Dataset file size:")

file_size = round(
    DATA_PATH.stat().st_size / (1024 ** 2),
    2
)

print(f"{file_size} MB")

print("\n18. Maximum reviews per product per category:")

maximum_product_count = (
    df.groupby(["category", "parent_asin"])
    .size()
    .max()
)

print(maximum_product_count)


# =====================================================
# 6. VALIDATION RULES
# =====================================================

expected_sentiment = df["rating"].map({
    1: "Negative",
    2: "Negative",
    3: "Neutral",
    4: "Positive",
    5: "Positive"
})

target_reviews = (
    len(config["categories"])
    * config["reviews_per_category"]
)

quota_check = all(
    int(
        (
            (df["category"] == category)
            & (df["sentiment"] == sentiment)
        ).sum()
    ) == target
    for category in config["categories"]
    for sentiment, target in
    config["sentiment_targets"].items()
)

checks = {
    "Target review count":
        len(df) == target_reviews,

    "Correct category names":
        set(df["category"]) == set(config["categories"]),

    "Correct reviews per category":
        df["category"].value_counts().eq(
            config["reviews_per_category"]
        ).all(),

    "Unique review IDs":
        df["review_id"].is_unique,

    "No duplicate normalized review texts":
        normalized_text.is_unique,

    "Valid ratings":
        df["rating"].isin([1, 2, 3, 4, 5]).all(),

    "No missing review text":
        df["review_text"].notna().all(),

    "No blank review text":
        normalized_text.ne("").all(),

    "Minimum review length":
        df["review_text"].fillna("").str.len().ge(
            config["minimum_review_length"]
        ).all(),

    "Valid product identifiers":
        (
            df["parent_asin"].fillna("").str.strip().ne("")
            & df["product_id"].fillna("").str.strip().ne("")
        ).all(),

    "Three sentiment classes":
        df["sentiment"].nunique() == 3,

    "Correct sentiment mapping":
        df["sentiment"].eq(expected_sentiment).all(),

    "Correct category-wise sentiment targets":
        quota_check,

    "Product review limit":
        maximum_product_count <=
        config["max_reviews_per_product"]
}

checks = {
    key: bool(value)
    for key, value in checks.items()
}


# =====================================================
# 7. DISPLAY VALIDATION RESULTS
# =====================================================

print("\n19. Final validation checks:")
print("-" * 70)

for check, result in checks.items():

    status = "PASSED" if result else "FAILED"

    print(f"{check}: {status}")

passed = sum(checks.values())
total = len(checks)


# =====================================================
# 8. GENERATE VERIFICATION REPORT
# =====================================================

report = {
    "total_reviews": len(df),
    "total_columns": len(df.columns),
    "unique_products": int(df["parent_asin"].nunique()),
    "duplicate_rows": int(df.duplicated().sum()),
    "duplicate_review_ids": int(
        df["review_id"].duplicated().sum()
    ),
    "duplicate_normalized_texts": int(
        normalized_text.duplicated().sum()
    ),
    "dataset_size_mb": file_size,
    "checks_passed": passed,
    "total_checks": total,
    "verification_status": (
        "PASSED" if all(checks.values())
        else "NEEDS REVIEW"
    ),
    "checks": checks
}

REPORT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(REPORT_PATH, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=4)


# =====================================================
# 9. FINAL SUMMARY
# =====================================================

print("\n" + "=" * 70)
print("FINAL DATASET VERIFICATION SUMMARY")
print("=" * 70)

print(f"Total reviews: {len(df):,}")
print(f"Total columns: {len(df.columns)}")
print(f"Unique products: {df['parent_asin'].nunique():,}")
print(f"Checks passed: {passed}/{total}")
print(f"FINAL STATUS: {report['verification_status']}")
print(f"Verification report: {REPORT_PATH}")

print("=" * 70)
