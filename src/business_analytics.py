
from pathlib import Path

import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent

SENTIMENTS = [
    "Negative",
    "Neutral",
    "Positive"
]


def load_review_data():

    path = (
        BASE_DIR
        / "data/processed/amazon_reviews_cleaned.csv"
    )

    df = pd.read_csv(
        path,
        keep_default_na=False,
        low_memory=False
    )

    df["review_date"] = pd.to_datetime(
        df["review_date"],
        errors="coerce"
    )

    for column in [
        "rating",
        "helpful_votes",
        "word_count"
    ]:

        if column in df.columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

    df["verified_purchase"] = (
        df["verified_purchase"]
        .astype(str)
        .str.lower()
        .str.strip()
        .isin(["true", "1", "yes"])
    )

    df["category_name"] = (
        df["category"]
        .str.replace("_", " ", regex=False)
    )

    df["review_year"] = df[
        "review_date"
    ].dt.year

    df["review_month"] = df[
        "review_date"
    ].dt.to_period("M").astype(str)

    return df


def calculate_kpis(df):

    total = len(df)

    counts = df["sentiment"].value_counts()

    positive = int(counts.get("Positive", 0))
    neutral = int(counts.get("Neutral", 0))
    negative = int(counts.get("Negative", 0))

    return {
        "total_reviews": total,
        "unique_products": int(
            df["parent_asin"].nunique()
        ),
        "categories": int(
            df["category"].nunique()
        ),
        "average_rating": (
            float(df["rating"].mean())
            if total else 0.0
        ),
        "positive_reviews": positive,
        "neutral_reviews": neutral,
        "negative_reviews": negative,
        "positive_percentage": (
            positive / total * 100 if total else 0
        ),
        "negative_percentage": (
            negative / total * 100 if total else 0
        ),
        "verified_percentage": (
            float(df["verified_purchase"].mean() * 100)
            if total else 0
        ),
        "helpful_votes": int(
            df["helpful_votes"].fillna(0).sum()
        )
    }


def sentiment_distribution(df):

    return (
        df["sentiment"]
        .value_counts()
        .reindex(SENTIMENTS, fill_value=0)
        .rename_axis("sentiment")
        .reset_index(name="reviews")
    )


def category_summary(df):

    result = (
        df.groupby("category_name")
        .agg(
            reviews=("review_id", "size"),
            average_rating=("rating", "mean"),
            unique_products=("parent_asin", "nunique"),
            verified_percentage=("verified_purchase", "mean"),
            helpful_votes=("helpful_votes", "sum")
        )
        .reset_index()
    )

    sentiment = pd.crosstab(
        df["category_name"],
        df["sentiment"]
    ).reindex(
        columns=SENTIMENTS,
        fill_value=0
    ).reset_index()

    result = result.merge(
        sentiment,
        on="category_name",
        how="left"
    )

    result["positive_percentage"] = (
        result["Positive"] / result["reviews"] * 100
    )

    result["negative_percentage"] = (
        result["Negative"] / result["reviews"] * 100
    )

    result["verified_percentage"] *= 100

    return result


def yearly_trends(df):

    valid = df.dropna(
        subset=["review_year"]
    ).copy()

    valid["review_year"] = (
        valid["review_year"].astype(int)
    )

    return (
        valid.groupby(
            ["review_year", "sentiment"]
        )
        .size()
        .reset_index(name="reviews")
    )


def product_summary(
    df,
    minimum_reviews=5
):

    result = (
        df.groupby("parent_asin")
        .agg(
            reviews=("review_id", "size"),
            average_rating=("rating", "mean"),
            negative_reviews=(
                "sentiment",
                lambda x: (x == "Negative").sum()
            ),
            positive_reviews=(
                "sentiment",
                lambda x: (x == "Positive").sum()
            ),
            helpful_votes=("helpful_votes", "sum")
        )
        .reset_index()
    )

    if "product_name" in df.columns:

        names = df[
            df["product_name"].astype(str).str.strip() != ""
        ][
            ["parent_asin", "product_name"]
        ].drop_duplicates("parent_asin")

        result = result.merge(
            names,
            on="parent_asin",
            how="left"
        )

        result["product_name"] = (
            result["product_name"]
            .fillna(result["parent_asin"])
        )

    else:

        result["product_name"] = result["parent_asin"]

    result = result[
        result["reviews"] >= minimum_reviews
    ].copy()

    result["negative_percentage"] = (
        result["negative_reviews"]
        / result["reviews"] * 100
    )

    return result.sort_values(
        ["negative_percentage", "reviews"],
        ascending=False
    )


def filter_reviews(
    df,
    categories=None,
    sentiments=None,
    start_date=None,
    end_date=None,
    verified_only=False
):

    result = df.copy()

    if categories is not None:

        result = result[
            result["category_name"].isin(categories)
        ]

    if sentiments is not None:

        result = result[
            result["sentiment"].isin(sentiments)
        ]

    if start_date is not None:

        result = result[
            result["review_date"]
            >= pd.Timestamp(start_date)
        ]

    if end_date is not None:

        result = result[
            result["review_date"]
            < pd.Timestamp(end_date) + pd.Timedelta(days=1)
        ]

    if verified_only:

        result = result[
            result["verified_purchase"]
        ]

    return result


if __name__ == "__main__":

    df = load_review_data()

    print("Dataset shape:", df.shape)

    print("\nBUSINESS KPIs")

    for key, value in calculate_kpis(df).items():

        print(f"{key}: {value}")

    print("\nCATEGORY SUMMARY")

    print(
        category_summary(df)
        .round(2)
        .to_string(index=False)
    )

    print("\nBUSINESS ANALYTICS WORKING")
