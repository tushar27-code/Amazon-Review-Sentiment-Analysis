
import json
import re
import html
import time
import unicodedata
from pathlib import Path

import pandas as pd

from bs4 import BeautifulSoup
from langdetect import detect, DetectorFactory
from langdetect.lang_detect_exception import (
    LangDetectException
)


BASE_DIR = Path(__file__).resolve().parent.parent

with open(
    BASE_DIR / "config/data_cleaning.json",
    encoding="utf-8"
) as file:
    config = json.load(file)

DetectorFactory.seed = config["random_seed"]

INPUT_PATH = (
    BASE_DIR / "data/processed/amazon_reviews_enriched.csv"
)

OUTPUT_PATH = BASE_DIR / config["output_file"]

REPORT_PATH = (
    BASE_DIR / "reports/data_cleaning_summary.json"
)

EXCLUDED_PATH = (
    BASE_DIR / "data/processed/excluded_reviews.csv"
)

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)


def clean_text(value):

    if pd.isna(value):
        return ""

    text = str(value)

    text = html.unescape(text)

    text = unicodedata.normalize("NFC", text)

    if config["remove_html_tags"]:

        if re.search(r"</?[a-zA-Z][^>]*>", text):

            soup = BeautifulSoup(
                text,
                "html.parser"
            )

            for tag in soup(["script", "style"]):
                tag.decompose()

            text = soup.get_text(separator=" ")

    text = re.sub(
        r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]",
        "",
        text
    )

    if config["normalize_whitespace"]:
        text = re.sub(r"\s+", " ", text)

    return text.strip()


def identify_language(text):

    if len(text.split()) < config[
        "language_detection_minimum_words"
    ]:
        return "undetermined"

    try:
        return detect(text)

    except LangDetectException:
        return "undetermined"


def main():

    start = time.time()

    print("=" * 70)
    print("AMAZON REVIEW DATA CLEANING PIPELINE")
    print("=" * 70)

    df = pd.read_csv(
        INPUT_PATH,
        keep_default_na=False,
        dtype={
            "review_id": str,
            "parent_asin": str,
            "product_id": str
        }
    )

    original_count = len(df)

    print("\nOriginal dataset shape:", df.shape)

    # Preserve original text and create cleaned fields

    print("\nCleaning review text...")

    df["clean_review_text"] = (
        df["review_text"].apply(clean_text)
    )

    df["clean_review_title"] = (
        df["review_title"].apply(clean_text)
    )

    df["word_count"] = (
        df["clean_review_text"]
        .str.split()
        .str.len()
    )

    df["character_count"] = (
        df["clean_review_text"].str.len()
    )

    # Standardize dates

    df["review_date"] = pd.to_datetime(
        df["review_date"],
        errors="coerce"
    )

    df["review_year"] = (
        df["review_date"].dt.year
    )

    df["review_month"] = (
        df["review_date"].dt.month
    )

    # Standardize numeric fields

    numeric_columns = [
        "rating",
        "helpful_votes",
        "product_price",
        "product_average_rating",
        "product_rating_count"
    ]

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Standardize boolean fields

    for column in [
        "verified_purchase",
        "metadata_matched"
    ]:

        df[column] = (
            df[column]
            .astype(str)
            .str.lower()
            .str.strip()
            .map({
                "true": True,
                "false": False,
                "1": True,
                "0": False
            })
            .astype("boolean")
        )

    # Handle missing product names without
    # inventing product information

    df["product_name"] = (
        df["product_name"]
        .fillna("")
        .str.strip()
        .replace("", pd.NA)
    )

    # Detect exclusion reasons

    df["exclusion_reason"] = ""

    def mark_excluded(mask, reason):

        df.loc[
            mask & df["exclusion_reason"].eq(""),
            "exclusion_reason"
        ] = reason

    mark_excluded(
        df["character_count"] <
        config["minimum_review_characters"],
        "Insufficient characters"
    )

    mark_excluded(
        df["word_count"] <
        config["minimum_review_words"],
        "Insufficient words"
    )

    mark_excluded(
        ~df["rating"].isin([1, 2, 3, 4, 5]),
        "Invalid rating"
    )

    mark_excluded(
        df["review_date"].isna(),
        "Invalid date"
    )

    mark_excluded(
        df["helpful_votes"].isna() |
        df["helpful_votes"].lt(0),
        "Invalid helpful vote count"
    )

    # Duplicate detection after cleaning

    if config["remove_duplicate_reviews"]:

        normalized = (
            df["clean_review_text"]
            .str.lower()
            .str.strip()
        )

        mark_excluded(
            df["review_id"].duplicated(),
            "Duplicate review ID"
        )

        mark_excluded(
            normalized.duplicated(),
            "Duplicate cleaned text"
        )

    # Language detection

    print("\nDetecting review languages...")

    languages = []

    for index, text in enumerate(
        df["clean_review_text"],
        start=1
    ):

        languages.append(
            identify_language(text)
        )

        if index % 1000 == 0:

            print(
                f"Language detection: "
                f"{index:,}/{len(df):,}"
            )

    df["language"] = languages

    # Preserve short reviews with uncertain language.
    # Exclude detected non-English reviews.

    mark_excluded(
        ~df["language"].isin([
            config["target_language"],
            "undetermined"
        ]),
        "Detected non-English review"
    )

    # Create model input without rating information

    df["model_text"] = (
        df["clean_review_title"] + " " +
        df["clean_review_text"]
    ).str.strip()

    # Separate excluded reviews

    excluded = df[
        df["exclusion_reason"].ne("")
    ].copy()

    cleaned = df[
        df["exclusion_reason"].eq("")
    ].copy()

    cleaned = cleaned.drop(
        columns=["exclusion_reason"]
    )

    cleaned.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    excluded.to_csv(
        EXCLUDED_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    assert (
        len(cleaned) + len(excluded)
        == original_count
    )

    report = {
        "original_reviews": original_count,
        "cleaned_reviews": len(cleaned),
        "excluded_reviews": len(excluded),
        "retention_percentage": round(
            len(cleaned) / original_count * 100,
            2
        ),
        "cleaned_columns": len(cleaned.columns),
        "missing_product_names": int(
            cleaned["product_name"].isna().sum()
        ),
        "language_distribution": {
            str(key): int(value)
            for key, value in
            df["language"].value_counts().items()
        },
        "exclusion_reasons": {
            str(key): int(value)
            for key, value in
            excluded["exclusion_reason"]
            .value_counts().items()
        },
        "sentiment_distribution": {
            str(key): int(value)
            for key, value in
            cleaned["sentiment"]
            .value_counts().items()
        },
        "duration_minutes": round(
            (time.time() - start) / 60,
            2
        )
    }

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    print("\n" + "=" * 70)
    print("FINAL DATA CLEANING SUMMARY")
    print("=" * 70)

    print(json.dumps(report, indent=4))

    print("\nCleaned dataset:", OUTPUT_PATH)
    print("Excluded reviews:", EXCLUDED_PATH)
    print("Cleaning report:", REPORT_PATH)

    print("\nDATA CLEANING COMPLETED")


if __name__ == "__main__":
    main()
