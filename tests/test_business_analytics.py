
import numpy as np
import pandas as pd
import pytest

from src.business_analytics import (
    load_review_data,
    calculate_kpis,
    sentiment_distribution,
    category_summary,
    yearly_trends,
    product_summary,
    filter_reviews
)


@pytest.fixture(scope="module")
def reviews():
    return load_review_data()


def test_dataset_size(reviews):
    assert len(reviews) == 19864


def test_unique_review_ids(reviews):
    assert reviews["review_id"].is_unique


def test_category_count(reviews):
    assert reviews["category"].nunique() == 5


def test_sentiment_classes(reviews):

    assert set(reviews["sentiment"]) == {
        "Negative",
        "Neutral",
        "Positive"
    }


def test_valid_ratings(reviews):
    assert reviews["rating"].between(1, 5).all()


def test_valid_review_dates(reviews):
    assert reviews["review_date"].notna().all()


def test_valid_helpful_votes(reviews):
    assert (reviews["helpful_votes"] >= 0).all()


def test_kpi_total(reviews):

    result = calculate_kpis(reviews)

    assert result["total_reviews"] == len(reviews)


def test_kpi_unique_products(reviews):

    result = calculate_kpis(reviews)

    assert result["unique_products"] == (
        reviews["parent_asin"].nunique()
    )


def test_kpi_average_rating(reviews):

    result = calculate_kpis(reviews)

    assert np.isclose(
        result["average_rating"],
        reviews["rating"].mean()
    )


def test_kpi_sentiment_counts(reviews):

    result = calculate_kpis(reviews)

    total = (
        result["positive_reviews"]
        + result["neutral_reviews"]
        + result["negative_reviews"]
    )

    assert total == len(reviews)


def test_expected_sentiment_counts(reviews):

    counts = reviews["sentiment"].value_counts()

    assert counts["Positive"] == 7950
    assert counts["Negative"] == 7933
    assert counts["Neutral"] == 3981


def test_verified_percentage(reviews):

    result = calculate_kpis(reviews)

    assert 0 <= result["verified_percentage"] <= 100


def test_sentiment_distribution(reviews):

    result = sentiment_distribution(reviews)

    assert result["reviews"].sum() == len(reviews)


def test_category_summary_total(reviews):

    result = category_summary(reviews)

    assert result["reviews"].sum() == len(reviews)


def test_category_sentiment_reconciliation(reviews):

    result = category_summary(reviews)

    totals = result[
        ["Negative", "Neutral", "Positive"]
    ].sum(axis=1)

    assert (totals == result["reviews"]).all()


def test_category_chart_reshape(reviews):

    summary = category_summary(reviews)

    sentiments = [
        "Negative",
        "Neutral",
        "Positive"
    ]

    result = summary[
        ["category_name"] + sentiments
    ].melt(
        id_vars="category_name",
        value_vars=sentiments,
        var_name="sentiment",
        value_name="reviews"
    )

    assert len(result) == 15
    assert result["reviews"].sum() == len(reviews)


def test_yearly_trend_total(reviews):

    result = yearly_trends(reviews)

    assert result["reviews"].sum() == len(reviews)


@pytest.mark.parametrize("minimum", [2, 5, 10])
def test_product_minimum_reviews(reviews, minimum):

    result = product_summary(
        reviews,
        minimum_reviews=minimum
    )

    assert (result["reviews"] >= minimum).all()


def test_product_negative_percentage(reviews):

    result = product_summary(
        reviews,
        minimum_reviews=2
    )

    assert result["negative_percentage"].between(
        0, 100
    ).all()


def test_category_filter(reviews):

    category = reviews["category_name"].iloc[0]

    result = filter_reviews(
        reviews,
        categories=[category]
    )

    assert len(result) > 0
    assert (result["category_name"] == category).all()


@pytest.mark.parametrize("sentiment", [
    "Negative",
    "Neutral",
    "Positive"
])
def test_sentiment_filter(reviews, sentiment):

    result = filter_reviews(
        reviews,
        sentiments=[sentiment]
    )

    assert len(result) > 0
    assert (result["sentiment"] == sentiment).all()


def test_verified_filter(reviews):

    result = filter_reviews(
        reviews,
        verified_only=True
    )

    assert len(result) > 0
    assert result["verified_purchase"].all()


def test_date_range_filter(reviews):

    result = filter_reviews(
        reviews,
        start_date="2020-01-01",
        end_date="2022-12-31"
    )

    assert len(result) > 0

    assert (
        result["review_date"]
        >= pd.Timestamp("2020-01-01")
    ).all()

    assert (
        result["review_date"]
        < pd.Timestamp("2023-01-01")
    ).all()


def test_combined_filters(reviews):

    category = reviews["category_name"].iloc[0]

    result = filter_reviews(
        reviews,
        categories=[category],
        sentiments=["Negative"],
        verified_only=True
    )

    assert len(result) > 0
    assert (result["category_name"] == category).all()
    assert (result["sentiment"] == "Negative").all()
    assert result["verified_purchase"].all()


def test_empty_filter_result(reviews):

    result = filter_reviews(
        reviews,
        categories=[]
    )

    assert result.empty


def test_empty_dataset_kpis(reviews):

    result = calculate_kpis(
        reviews.iloc[0:0]
    )

    assert result["total_reviews"] == 0
    assert result["average_rating"] == 0
    assert result["positive_percentage"] == 0
    assert result["negative_percentage"] == 0


def test_filter_preserves_original_data(reviews):

    original_count = len(reviews)

    filter_reviews(
        reviews,
        sentiments=["Positive"]
    )

    assert len(reviews) == original_count
