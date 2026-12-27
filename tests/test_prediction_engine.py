
import numpy as np
import pandas as pd
import pytest

from src.prediction_engine import SentimentPredictor


SENTIMENTS = {"Negative", "Neutral", "Positive"}


@pytest.fixture(scope="module")
def predictor():
    return SentimentPredictor()


@pytest.fixture
def sample_reviews():
    return pd.DataFrame({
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


def test_model_loaded(predictor):
    assert predictor.model is not None


def test_vectorizer_loaded(predictor):
    assert predictor.vectorizer is not None


def test_feature_dimensions(predictor):
    assert predictor.model.n_features_in_ == 30000
    assert len(predictor.vectorizer.vocabulary_) == 30000


def test_model_classes(predictor):
    assert set(predictor.model.classes_) == {0, 1, 2}


@pytest.mark.parametrize("review", [
    "Amazing quality and excellent value.",
    "Terrible product and waste of money.",
    "It works but could be better.",
    "I love the design but dislike the quality.",
    "This product is not good.",
    "Excellent quality! 😊",
    "<p>This is a great product.</p>",
    "GREAT PRODUCT AND AMAZING QUALITY.",
    "   Good product with excellent quality.   ",
    "Good quality and excellent value. " * 300
])
def test_valid_review_prediction(predictor, review):

    result = predictor.predict_single(review)

    assert result["sentiment"] in SENTIMENTS
    assert 0 <= result["confidence"] <= 1
    assert result["recognized_features"] > 0


@pytest.mark.parametrize("review", [
    "",
    " ",
    "     ",
    "\n\t",
    None,
    np.nan
])
def test_empty_review_rejected(predictor, review):

    with pytest.raises(ValueError):
        predictor.predict_single(review)


def test_probability_sum(predictor):

    result = predictor.predict_single(
        "This is a great product."
    )

    assert np.isclose(
        sum(result["probabilities"].values()),
        1.0
    )


def test_probability_range(predictor):

    result = predictor.predict_single(
        "Good quality and great value."
    )

    assert all(
        0 <= value <= 1
        for value in result["probabilities"].values()
    )


def test_probability_labels(predictor):

    result = predictor.predict_single(
        "Excellent product."
    )

    assert set(result["probabilities"]) == SENTIMENTS


def test_confidence_matches_probability(predictor):

    result = predictor.predict_single(
        "Excellent product."
    )

    assert np.isclose(
        result["confidence"],
        max(result["probabilities"].values())
    )


def test_prediction_matches_max_probability(predictor):

    result = predictor.predict_single(
        "Excellent product."
    )

    expected = max(
        result["probabilities"],
        key=result["probabilities"].get
    )

    assert result["sentiment"] == expected


def test_deterministic_prediction(predictor):

    review = "Excellent quality and great value."

    first = predictor.predict_single(review)
    second = predictor.predict_single(review)

    assert first["sentiment"] == second["sentiment"]

    assert np.isclose(
        first["confidence"],
        second["confidence"]
    )


def test_single_manual_review_flag(predictor):

    result = predictor.predict_single(
        "It works but could be better."
    )

    assert result["manual_review_required"] == (
        result["confidence"] < 0.70
    )


def test_batch_row_count(predictor, sample_reviews):

    result = predictor.predict_batch(
        sample_reviews,
        "review_text",
        "review_title"
    )

    assert len(result) == len(sample_reviews)


def test_batch_output_columns(predictor, sample_reviews):

    result = predictor.predict_batch(
        sample_reviews,
        "review_text",
        "review_title"
    )

    expected = {
        "predicted_sentiment",
        "prediction_confidence",
        "negative_probability",
        "neutral_probability",
        "positive_probability",
        "manual_review_required",
        "prediction_status"
    }

    assert expected.issubset(result.columns)


def test_batch_empty_review(predictor, sample_reviews):

    result = predictor.predict_batch(
        sample_reviews,
        "review_text",
        "review_title"
    )

    assert result.iloc[3]["prediction_status"] == "Empty review"
    assert bool(result.iloc[3]["manual_review_required"])


def test_batch_successful_predictions(predictor, sample_reviews):

    result = predictor.predict_batch(
        sample_reviews,
        "review_text",
        "review_title"
    )

    assert (
        result["prediction_status"] == "Success"
    ).sum() == 3


def test_batch_probability_sum(predictor, sample_reviews):

    result = predictor.predict_batch(
        sample_reviews,
        "review_text",
        "review_title"
    )

    valid = result[
        result["prediction_status"] == "Success"
    ]

    columns = [
        "negative_probability",
        "neutral_probability",
        "positive_probability"
    ]

    probabilities = valid[columns].to_numpy()

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0
    )


def test_single_batch_consistency(predictor, sample_reviews):

    batch = predictor.predict_batch(
        sample_reviews,
        "review_text",
        "review_title"
    )

    for index in range(3):

        single = predictor.predict_single(
            sample_reviews.iloc[index]["review_text"],
            sample_reviews.iloc[index]["review_title"]
        )

        assert (
            batch.iloc[index]["predicted_sentiment"]
            == single["sentiment"]
        )

        assert np.isclose(
            batch.iloc[index]["prediction_confidence"],
            single["confidence"]
        )


def test_batch_without_title(predictor):

    df = pd.DataFrame({
        "review": [
            "Great product.",
            "Poor quality."
        ]
    })

    result = predictor.predict_batch(
        df,
        text_column="review"
    )

    assert len(result) == 2


def test_invalid_text_column(predictor, sample_reviews):

    with pytest.raises(ValueError):

        predictor.predict_batch(
            sample_reviews,
            "missing_column"
        )


def test_invalid_title_column(predictor, sample_reviews):

    with pytest.raises(ValueError):

        predictor.predict_batch(
            sample_reviews,
            "review_text",
            "missing_title"
        )


@pytest.mark.parametrize("threshold", [-0.1, 1.1])
def test_invalid_threshold(
    predictor,
    sample_reviews,
    threshold
):

    with pytest.raises(ValueError):

        predictor.predict_batch(
            sample_reviews,
            "review_text",
            threshold=threshold
        )


def test_threshold_flagging(predictor, sample_reviews):

    result = predictor.predict_batch(
        sample_reviews,
        "review_text",
        "review_title",
        threshold=0.85
    )

    valid = result[
        result["prediction_status"] == "Success"
    ]

    assert (
        valid["manual_review_required"]
        == (valid["prediction_confidence"] < 0.85)
    ).all()


def test_original_dataframe_unchanged(
    predictor,
    sample_reviews
):

    original = sample_reviews.copy(deep=True)

    predictor.predict_batch(
        sample_reviews,
        "review_text",
        "review_title"
    )

    pd.testing.assert_frame_equal(
        sample_reviews,
        original
    )


def test_batch_size_consistency(
    predictor,
    sample_reviews
):

    first = predictor.predict_batch(
        sample_reviews,
        "review_text",
        "review_title",
        batch_size=1
    )

    second = predictor.predict_batch(
        sample_reviews,
        "review_text",
        "review_title",
        batch_size=1000
    )

    pd.testing.assert_frame_equal(
        first,
        second,
        check_exact=False,
        atol=1e-10
    )
