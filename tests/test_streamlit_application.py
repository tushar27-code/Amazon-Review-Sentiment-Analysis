
from pathlib import Path

import pytest

from streamlit.testing.v1 import AppTest


BASE_DIR = Path(__file__).resolve().parent.parent

APP_FILE = BASE_DIR / "app.py"

PAGES = [
    "Executive Overview",
    "Single Prediction",
    "Batch Prediction",
    "Business Analytics",
    "Review Explorer",
    "Model Performance",
    "Model Explainability",
    "About Project"
]


def create_app():

    return AppTest.from_file(
        str(APP_FILE),
        default_timeout=120
    ).run()


def assert_no_exceptions(app):

    errors = [
        str(error.value)
        for error in app.exception
    ]

    assert not errors, "\n".join(errors)


def test_application_startup():

    app = create_app()

    assert_no_exceptions(app)

    assert len(app.title) > 0


@pytest.mark.parametrize("page", PAGES)
def test_navigation_page(page):

    app = create_app()

    assert_no_exceptions(app)

    navigation = next(
        widget
        for widget in app.radio
        if widget.label == "Navigation"
    )

    navigation.set_value(page).run()

    assert_no_exceptions(app)

    assert len(app.title) > 0

    # Resource-loading failures may be displayed
    # using st.error rather than raised exceptions.
    assert len(app.error) == 0, [
        str(error.value)
        for error in app.error
    ]


def test_single_prediction_submission():

    app = create_app()

    navigation = next(
        widget
        for widget in app.radio
        if widget.label == "Navigation"
    )

    navigation.set_value(
        "Single Prediction"
    ).run()

    assert_no_exceptions(app)

    title_input = next(
        widget
        for widget in app.text_input
        if widget.label == "Review title (optional)"
    )

    title_input.set_value("Excellent")

    review_input = next(
        widget
        for widget in app.text_area
        if widget.label == "Customer review"
    )

    review_input.set_value(
        "Amazing quality and great value."
    )

    submit_button = next(
        widget
        for widget in app.button
        if widget.label == "Analyze Sentiment"
    )

    submit_button.click().run()

    assert_no_exceptions(app)

    metrics = {
        metric.label: metric.value
        for metric in app.metric
    }

    assert "Predicted Sentiment" in metrics

    assert metrics["Predicted Sentiment"] in {
        "Negative",
        "Neutral",
        "Positive"
    }

    assert "Model Confidence" in metrics


def test_business_analytics_category_filter():

    app = create_app()

    navigation = next(
        widget
        for widget in app.radio
        if widget.label == "Navigation"
    )

    navigation.set_value(
        "Business Analytics"
    ).run()

    assert_no_exceptions(app)

    category_filter = next(
        widget
        for widget in app.multiselect
        if widget.label == "Product categories"
    )

    category = category_filter.options[0]

    category_filter.set_value(
        [category]
    ).run()

    assert_no_exceptions(app)

    metrics = {
        metric.label: metric.value
        for metric in app.metric
    }

    count = int(
        metrics["Filtered Reviews"].replace(",", "")
    )

    assert 0 < count < 19864


def test_review_explorer_search():

    app = create_app()

    navigation = next(
        widget
        for widget in app.radio
        if widget.label == "Navigation"
    )

    navigation.set_value(
        "Review Explorer"
    ).run()

    assert_no_exceptions(app)

    search = next(
        widget
        for widget in app.text_input
        if widget.label == "Search customer feedback"
    )

    search.set_value("quality").run()

    assert_no_exceptions(app)

    metrics = {
        metric.label: metric.value
        for metric in app.metric
    }

    count = int(
        metrics["Matching Reviews"].replace(",", "")
    )

    assert 0 < count < 19864
