
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from src.prediction_engine import SentimentPredictor

from src.business_analytics import (
    load_review_data,
    calculate_kpis,
    sentiment_distribution,
    category_summary,
    yearly_trends,
    product_summary,
    filter_reviews
)


# =====================================================
# APPLICATION CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

REPORTS = BASE_DIR / "reports"

TABLES = REPORTS / "evaluation_tables"

FIGURES = REPORTS / "figures/model_evaluation"

COLORS = {
    "Negative": "#DC2626",
    "Neutral": "#D97706",
    "Positive": "#16A34A"
}

SENTIMENTS = [
    "Negative",
    "Neutral",
    "Positive"
]

st.set_page_config(
    page_title="Amazon Review Sentiment Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    [data-testid="stMetric"] {
        border: 1px solid #DCE3EC;
        border-radius: 10px;
        padding: 15px;
    }

    [data-testid="stMetricValue"] {
        font-weight: 650;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# =====================================================
# CACHED RESOURCES
# =====================================================

@st.cache_resource
def get_predictor():

    return SentimentPredictor()


@st.cache_data
def get_data():

    return load_review_data()


@st.cache_data
def load_json(filename):

    with open(
        REPORTS / filename,
        encoding="utf-8"
    ) as file:

        return json.load(file)


@st.cache_data
def load_table(filename):

    return pd.read_csv(TABLES / filename)


def download_csv(df, filename, label):

    export = df.copy()

    # Prevent spreadsheet formula execution
    # when exporting untrusted review text.
    for column in export.select_dtypes(
        include=["object", "string"]
    ).columns:

        export[column] = export[column].map(
            lambda value:
            "'" + value
            if isinstance(value, str)
            and value.lstrip().startswith(
                ("=", "+", "-", "@", "\t", "\r")
            )
            else value
        )

    st.download_button(
        label=label,
        data=export.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name=filename,
        mime="text/csv"
    )


try:

    df = get_data()

    evaluation = load_json(
        "final_evaluation_summary.json"
    )

    training = load_json(
        "model_training_summary.json"
    )

except Exception as error:

    st.error(
        f"Unable to load project resources: {error}"
    )

    st.stop()


metrics = evaluation["test_metrics"]


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.title("Review Intelligence")

    st.caption(
        "Amazon Review Sentiment Analysis System"
    )

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Executive Overview",
            "Single Prediction",
            "Batch Prediction",
            "Business Analytics",
            "Review Explorer",
            "Model Performance",
            "Model Explainability",
            "About Project"
        ]
    )

    st.divider()

    st.subheader("Model information")

    st.write(
        "Algorithm:",
        evaluation["model"]
    )

    st.write(
        "Test accuracy:",
        f"{metrics['accuracy']:.2%}"
    )

    st.write(
        "Macro F1:",
        f"{metrics['macro_f1']:.2%}"
    )

    st.caption(
        "Portfolio project | Python, NLP and ML"
    )


# =====================================================
# SHARED COMPONENTS
# =====================================================

def sentiment_chart(data):

    distribution = sentiment_distribution(data)

    fig = px.pie(
        distribution,
        names="sentiment",
        values="reviews",
        hole=0.55,
        color="sentiment",
        color_discrete_map=COLORS
    )

    fig.update_traces(
        textposition="inside",
        textinfo="percent+label"
    )

    fig.update_layout(
        legend_title_text="Sentiment"
    )

    return fig


def dashboard_filters(data, key):

    categories = sorted(
        data["category_name"].unique()
    )

    minimum_date = data["review_date"].min().date()

    maximum_date = data["review_date"].max().date()

    c1, c2, c3 = st.columns(3)

    with c1:

        selected_categories = st.multiselect(
            "Product categories",
            categories,
            default=categories,
            key=f"{key}_categories"
        )

    with c2:

        selected_sentiments = st.multiselect(
            "Sentiment",
            SENTIMENTS,
            default=SENTIMENTS,
            key=f"{key}_sentiments"
        )

    with c3:

        dates = st.date_input(
            "Review date range",
            value=(minimum_date, maximum_date),
            min_value=minimum_date,
            max_value=maximum_date,
            key=f"{key}_dates"
        )

    verified = st.checkbox(
        "Verified purchases only",
        key=f"{key}_verified"
    )

    if len(dates) != 2:

        st.info("Select a complete date range.")

        st.stop()

    return filter_reviews(
        data,
        categories=selected_categories,
        sentiments=selected_sentiments,
        start_date=dates[0],
        end_date=dates[1],
        verified_only=verified
    )


def sample_notice():

    st.caption(
        "Historical quota-based sample. "
        "Sentiment labels are derived from ratings. "
        "Distributions describe the collected sample, "
        "not overall Amazon customer satisfaction."
    )


# =====================================================
# PAGE 1: EXECUTIVE OVERVIEW
# =====================================================

if page == "Executive Overview":

    st.title("Executive Overview")

    st.write(
        "Customer feedback analytics and "
        "machine learning performance."
    )

    sample_notice()

    kpis = calculate_kpis(df)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Collected Reviews",
        "20,000"
    )

    c2.metric(
        "Cleaned Reviews",
        f"{len(df):,}"
    )

    c3.metric(
        "Unique Products",
        f"{kpis['unique_products']:,}"
    )

    c4.metric(
        "Product Categories",
        kpis["categories"]
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Average Sample Rating",
        f"{kpis['average_rating']:.2f}/5"
    )

    c2.metric(
        "Verified Purchases",
        f"{kpis['verified_percentage']:.1f}%"
    )

    c3.metric(
        "Model Test Accuracy",
        f"{metrics['accuracy']:.2%}"
    )

    c4.metric(
        "Model Macro F1",
        f"{metrics['macro_f1']:.2%}"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Sample Sentiment Distribution")

        st.plotly_chart(
            sentiment_chart(df),
            use_container_width=True
        )

    with right:

        st.subheader("Reviews by Category")

        summary = category_summary(df)

        fig = px.bar(
            summary,
            x="reviews",
            y="category_name",
            orientation="h",
            text_auto=True,
            labels={
                "reviews": "Reviews",
                "category_name": "Category"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    left, right = st.columns(2)

    with left:

        st.subheader("Rating Distribution")

        ratings = (
            df["rating"]
            .value_counts()
            .sort_index()
            .rename_axis("rating")
            .reset_index(name="reviews")
        )

        fig = px.bar(
            ratings,
            x="rating",
            y="reviews",
            text_auto=True
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        st.subheader("Historical Review Volume")

        trends = yearly_trends(df)

        fig = px.line(
            trends,
            x="review_year",
            y="reviews",
            color="sentiment",
            color_discrete_map=COLORS,
            markers=True
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Project Highlights")

    st.write(
        f"""
        - {evaluation['test_reviews']:,} independent test reviews.
        - {evaluation['test_unique_products']:,} unseen test products.
        - {training['total_experiments']} model training experiments.
        - {evaluation['tfidf_features']:,} TF-IDF features.
        - {metrics['macro_roc_auc']:.2%} multiclass ROC-AUC.
        """
    )


# =====================================================
# PAGE 2: SINGLE PREDICTION
# =====================================================

elif page == "Single Prediction":

    st.title("Single Review Prediction")

    st.write(
        "Enter a customer review to classify "
        "its sentiment in real time."
    )

    examples = {
        "Custom review": ("", ""),
        "Positive example": (
            "Excellent product",
            "Amazing quality. Works perfectly "
            "and is worth the money."
        ),
        "Negative example": (
            "Waste of money",
            "The product stopped working "
            "after two days. Very disappointed."
        ),
        "Neutral example": (
            "Average product",
            "It works but the quality could be better."
        )
    }

    example = st.selectbox(
        "Choose a sample or enter your own review",
        list(examples)
    )

    default_title, default_text = examples[example]

    with st.form(
        f"single_prediction_{example}"
    ):

        title = st.text_input(
            "Review title (optional)",
            value=default_title
        )

        review = st.text_area(
            "Customer review",
            value=default_text,
            height=180,
            max_chars=20000
        )

        submitted = st.form_submit_button(
            "Analyze Sentiment",
            type="primary"
        )

    if submitted:

        try:

            predictor = get_predictor()

            result = predictor.predict_single(
                review,
                title
            )

            sentiment = result["sentiment"]

            st.subheader("Prediction Result")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Predicted Sentiment",
                sentiment
            )

            c2.metric(
                "Model Confidence",
                f"{result['confidence']:.2%}"
            )

            c3.metric(
                "Recognized Features",
                result["recognized_features"]
            )

            if sentiment == "Positive":

                st.success("Positive customer feedback.")

            elif sentiment == "Negative":

                st.error("Negative customer feedback.")

            else:

                st.warning("Neutral or mixed customer feedback.")

            probability_df = pd.DataFrame({
                "sentiment": list(
                    result["probabilities"]
                ),
                "probability": list(
                    result["probabilities"].values()
                )
            })

            fig = px.bar(
                probability_df,
                x="probability",
                y="sentiment",
                orientation="h",
                color="sentiment",
                color_discrete_map=COLORS,
                text_auto=".1%"
            )

            fig.update_xaxes(
                range=[0, 1],
                tickformat=".0%"
            )

            fig.update_layout(
                showlegend=False
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            if result["manual_review_required"]:

                st.warning(
                    "Suggested action: manual review. "
                    "Model confidence is below 70%."
                )

            else:

                st.info(
                    "Prediction exceeds the illustrative "
                    "70% confidence threshold."
                )

            with st.expander("NLP Processing Details"):

                st.write(
                    result["processed_text"]
                )

            st.caption(
                "Probabilities are model estimates, "
                "not guaranteed correctness rates."
            )

        except Exception as error:

            st.error(str(error))


# =====================================================
# PAGE 3: BATCH PREDICTION
# =====================================================

elif page == "Batch Prediction":

    st.title("Bulk Review Sentiment Analysis")

    st.write(
        "Upload a CSV containing customer reviews "
        "and classify them in batches."
    )

    template = pd.DataFrame({
        "review_title": [
            "Excellent",
            "Disappointed",
            "Average"
        ],
        "review_text": [
            "Amazing product and great quality.",
            "Stopped working after two days.",
            "It works but could be better."
        ]
    })

    download_csv(
        template,
        "batch_prediction_template.csv",
        "Download Sample CSV"
    )

    uploaded = st.file_uploader(
        "Upload review dataset",
        type=["csv"]
    )

    if uploaded is not None:

        try:

            uploaded.seek(0)

            batch_df = pd.read_csv(
                uploaded,
                keep_default_na=False
            )

        except Exception as error:

            st.error(f"Unable to read CSV: {error}")

            st.stop()

        if batch_df.empty:

            st.warning("The uploaded dataset is empty.")

            st.stop()

        if len(batch_df) > 50000:

            st.error(
                "Maximum supported batch: 50,000 reviews."
            )

            st.stop()

        st.metric(
            "Uploaded Reviews",
            f"{len(batch_df):,}"
        )

        st.dataframe(
            batch_df.head(10),
            use_container_width=True
        )

        columns = list(batch_df.columns)

        default_text_index = (
            columns.index("review_text")
            if "review_text" in columns
            else 0
        )

        text_column = st.selectbox(
            "Review text column",
            columns,
            index=default_text_index
        )

        title_options = ["None"] + columns

        default_title_index = (
            title_options.index("review_title")
            if "review_title" in title_options
            else 0
        )

        title_column = st.selectbox(
            "Review title column (optional)",
            title_options,
            index=default_title_index
        )

        threshold = st.slider(
            "Manual review confidence threshold",
            min_value=0.35,
            max_value=0.95,
            value=0.70,
            step=0.05
        )

        if st.button(
            "Analyze All Reviews",
            type="primary"
        ):

            try:

                with st.spinner(
                    "Processing customer reviews..."
                ):

                    predictor = get_predictor()

                    result = predictor.predict_batch(
                        batch_df,
                        text_column=text_column,
                        title_column=(
                            None
                            if title_column == "None"
                            else title_column
                        ),
                        threshold=threshold
                    )

                st.session_state[
                    "batch_results"
                ] = result

                st.session_state[
                    "batch_signature"
                ] = (
                    uploaded.file_id,
                    text_column,
                    title_column,
                    threshold
                )

            except Exception as error:

                st.error(str(error))

        signature = (
            uploaded.file_id,
            text_column,
            title_column,
            threshold
        )

        if (
            "batch_results" in st.session_state
            and st.session_state.get(
                "batch_signature"
            ) == signature
        ):

            result = st.session_state[
                "batch_results"
            ]

            successful = result[
                result["prediction_status"] == "Success"
            ]

            counts = successful[
                "predicted_sentiment"
            ].value_counts()

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Classified Reviews",
                len(successful)
            )

            c2.metric(
                "Positive",
                int(counts.get("Positive", 0))
            )

            c3.metric(
                "Neutral",
                int(counts.get("Neutral", 0))
            )

            c4.metric(
                "Negative",
                int(counts.get("Negative", 0))
            )

            st.metric(
                "Flagged for Manual Review",
                int(
                    result[
                        "manual_review_required"
                    ].sum()
                )
            )

            if not successful.empty:

                chart_data = (
                    counts.rename_axis("sentiment")
                    .reset_index(name="reviews")
                )

                fig = px.pie(
                    chart_data,
                    names="sentiment",
                    values="reviews",
                    color="sentiment",
                    color_discrete_map=COLORS,
                    hole=0.5
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            st.subheader("Prediction Results")

            st.dataframe(
                result,
                use_container_width=True,
                height=400
            )

            download_csv(
                result,
                "sentiment_prediction_results.csv",
                "Download Complete Results"
            )

            flagged = result[
                result["manual_review_required"]
            ]

            download_csv(
                flagged,
                "manual_review_required.csv",
                "Download Flagged Reviews"
            )


# =====================================================
# PAGE 4: BUSINESS ANALYTICS
# =====================================================

elif page == "Business Analytics":

    st.title("Business Intelligence Dashboard")

    sample_notice()

    filtered = dashboard_filters(
        df,
        "business"
    )

    if filtered.empty:

        st.warning("No reviews match the selected filters.")

        st.stop()

    kpis = calculate_kpis(filtered)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Filtered Reviews",
        f"{kpis['total_reviews']:,}"
    )

    c2.metric(
        "Average Rating",
        f"{kpis['average_rating']:.2f}"
    )

    c3.metric(
        "Positive Sample Share",
        f"{kpis['positive_percentage']:.1f}%"
    )

    c4.metric(
        "Negative Sample Share",
        f"{kpis['negative_percentage']:.1f}%"
    )

    summary = category_summary(filtered)

    st.subheader("Category Sentiment Analysis")

    long_df = summary[["category_name"] + SENTIMENTS].melt(
        id_vars="category_name",
        value_vars=SENTIMENTS,
        var_name="sentiment",
        value_name="reviews"
    )

    fig = px.bar(
        long_df,
        x="category_name",
        y="reviews",
        color="sentiment",
        color_discrete_map=COLORS,
        barmode="group"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Average Rating by Category")

        fig = px.bar(
            summary,
            x="average_rating",
            y="category_name",
            orientation="h",
            text_auto=".2f"
        )

        fig.update_xaxes(range=[0, 5])

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        st.subheader("Verified Purchase Analysis")

        verified = (
            filtered.groupby(
                ["verified_purchase", "sentiment"]
            )
            .size()
            .reset_index(name="reviews")
        )

        verified["purchase_type"] = verified[
            "verified_purchase"
        ].map({
            True: "Verified",
            False: "Not Verified"
        })

        fig = px.bar(
            verified,
            x="purchase_type",
            y="reviews",
            color="sentiment",
            color_discrete_map=COLORS,
            barmode="group"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Historical Sentiment Trends")

    fig = px.line(
        yearly_trends(filtered),
        x="review_year",
        y="reviews",
        color="sentiment",
        color_discrete_map=COLORS,
        markers=True
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Product Feedback Investigation")

    minimum = st.slider(
        "Minimum sampled reviews per product",
        2,
        20,
        5
    )

    products = product_summary(
        filtered,
        minimum_reviews=minimum
    )

    st.caption(
        "Products ranked by negative review share "
        "within this quota-based sample. "
        "Use for feedback investigation, not "
        "definitive product quality rankings."
    )

    if products.empty:

        st.info(
            "No products meet the minimum review count."
        )

    else:

        st.dataframe(
            products.head(50).round(2),
            use_container_width=True
        )

        download_csv(
            products,
            "product_feedback_analysis.csv",
            "Download Product Analysis"
        )

    st.subheader("Category Summary Table")

    st.dataframe(
        summary.round(2),
        use_container_width=True
    )

    download_csv(
        summary,
        "category_business_analysis.csv",
        "Download Category Report"
    )


# =====================================================
# PAGE 5: REVIEW EXPLORER
# =====================================================

elif page == "Review Explorer":

    st.title("Customer Review Explorer")

    filtered = dashboard_filters(
        df,
        "explorer"
    )

    search = st.text_input(
        "Search customer feedback",
        placeholder="Example: quality, battery, delivery"
    )

    if search.strip():

        mask = (
            filtered["clean_review_text"]
            .astype(str)
            .str.contains(
                search,
                case=False,
                regex=False,
                na=False
            )
        )

        if "clean_review_title" in filtered.columns:

            mask = mask | (
                filtered["clean_review_title"]
                .astype(str)
                .str.contains(
                    search,
                    case=False,
                    regex=False,
                    na=False
                )
            )

        filtered = filtered[mask]

    sort_option = st.selectbox(
        "Sort reviews",
        [
            "Most Helpful",
            "Newest First",
            "Lowest Rating",
            "Highest Rating"
        ]
    )

    sort_mapping = {
        "Most Helpful": ("helpful_votes", False),
        "Newest First": ("review_date", False),
        "Lowest Rating": ("rating", True),
        "Highest Rating": ("rating", False)
    }

    sort_column, ascending = sort_mapping[
        sort_option
    ]

    filtered = filtered.sort_values(
        sort_column,
        ascending=ascending
    )

    st.metric(
        "Matching Reviews",
        f"{len(filtered):,}"
    )

    display_columns = [
        "review_id",
        "parent_asin",
        "product_name",
        "category_name",
        "rating",
        "sentiment",
        "clean_review_title",
        "clean_review_text",
        "review_date",
        "verified_purchase",
        "helpful_votes"
    ]

    display_columns = [
        col for col in display_columns
        if col in filtered.columns
    ]

    st.dataframe(
        filtered[display_columns],
        use_container_width=True,
        height=500
    )

    download_csv(
        filtered[display_columns],
        "filtered_customer_reviews.csv",
        "Download Filtered Reviews"
    )


# =====================================================
# PAGE 6: MODEL PERFORMANCE
# =====================================================

elif page == "Model Performance":

    st.title("Machine Learning Performance")

    st.caption(
        "Independent test evaluation using "
        "rating-derived sentiment labels."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Accuracy",
        f"{metrics['accuracy']:.2%}"
    )

    c2.metric(
        "Macro F1",
        f"{metrics['macro_f1']:.2%}"
    )

    c3.metric(
        "ROC-AUC",
        f"{metrics['macro_roc_auc']:.2%}"
    )

    c4.metric(
        "Weighted F1",
        f"{metrics['weighted_f1']:.2%}"
    )

    tabs = st.tabs([
        "Model Comparison",
        "Confusion Matrix",
        "Class Performance",
        "ROC & PR Curves",
        "Category Performance",
        "Confidence & Calibration",
        "Error Analysis"
    ])

    with tabs[0]:

        comparison = pd.read_csv(
            REPORTS / "model_comparison.csv"
        )

        fig = px.bar(
            comparison,
            x="model",
            y=["accuracy", "macro_f1"],
            barmode="group"
        )

        fig.update_yaxes(
            range=[0, 1],
            tickformat=".0%"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            comparison.round(4),
            use_container_width=True
        )

        generalization = load_table(
            "dataset_performance_comparison.csv"
        )

        fig = px.bar(
            generalization,
            x="dataset",
            y=["accuracy", "macro_f1"],
            barmode="group"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with tabs[1]:

        matrix = pd.read_csv(
            TABLES / "test_confusion_matrix.csv",
            index_col=0
        )

        fig = px.imshow(
            matrix,
            text_auto=True,
            color_continuous_scale="Blues",
            labels={
                "x": "Predicted Sentiment",
                "y": "Actual Sentiment",
                "color": "Reviews"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.image(
            str(
                FIGURES
                / "02_normalized_confusion_matrix.png"
            )
        )

    with tabs[2]:

        class_df = pd.DataFrame(
            evaluation["classwise_metrics"]
        ).transpose()

        st.dataframe(
            class_df.round(4),
            use_container_width=True
        )

        fig = px.bar(
            class_df.reset_index(
                names="sentiment"
            ),
            x="sentiment",
            y=[
                "precision",
                "recall",
                "f1-score"
            ],
            barmode="group"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with tabs[3]:

        left, right = st.columns(2)

        left.image(
            str(FIGURES / "03_roc_curves.png")
        )

        right.image(
            str(
                FIGURES
                / "04_precision_recall_curves.png"
            )
        )

        st.dataframe(
            load_table("roc_auc_by_class.csv"),
            use_container_width=True
        )

    with tabs[4]:

        category = load_table(
            "category_model_performance.csv"
        )

        fig = px.bar(
            category,
            x="macro_f1",
            y="category",
            orientation="h",
            text_auto=".2%"
        )

        fig.update_xaxes(
            range=[0, 1],
            tickformat=".0%"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            category.round(4),
            use_container_width=True
        )

    with tabs[5]:

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Average Confidence",
            f"{evaluation['average_prediction_confidence']:.2%}"
        )

        c2.metric(
            "Calibration Error",
            f"{evaluation['expected_calibration_error']:.2%}"
        )

        c3.metric(
            "Brier Score",
            f"{evaluation['multiclass_brier_score']:.4f}"
        )

        confidence = load_table(
            "confidence_analysis.csv"
        )

        fig = px.bar(
            confidence,
            x="confidence_group",
            y=[
                "actual_accuracy",
                "average_confidence"
            ],
            barmode="group"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            confidence.round(4),
            use_container_width=True
        )

        st.image(
            str(
                FIGURES
                / "09_calibration_curves.png"
            )
        )

        st.caption(
            "The model has not been independently "
            "recalibrated. Confidence thresholds are "
            "illustrative decision-support settings."
        )

    with tabs[6]:

        errors = load_table(
            "misclassification_patterns.csv"
        )

        errors["error_type"] = (
            errors["actual_sentiment"]
            + " → "
            + errors["predicted_sentiment"]
        )

        fig = px.bar(
            errors,
            x="error_count",
            y="error_type",
            orientation="h",
            text_auto=True
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        misclassified = load_table(
            "misclassified_reviews.csv"
        )

        st.dataframe(
            misclassified.head(100),
            use_container_width=True
        )

        download_csv(
            misclassified,
            "misclassified_reviews.csv",
            "Download Error Analysis"
        )


# =====================================================
# PAGE 7: MODEL EXPLAINABILITY
# =====================================================

elif page == "Model Explainability":

    st.title("Model Explainability")

    st.write(
        "Explore the words and phrases associated "
        "with each sentiment class."
    )

    keywords = load_table(
        "model_important_keywords.csv"
    )

    left, right = st.columns(2)

    with left:

        sentiment = st.selectbox(
            "Sentiment Class",
            SENTIMENTS
        )

    with right:

        direction = st.selectbox(
            "Feature Direction",
            [
                "supports_class",
                "opposes_class"
            ]
        )

    top_n = st.slider(
        "Number of Features",
        5,
        20,
        15
    )

    selected = keywords[
        (keywords["sentiment"] == sentiment)
        & (keywords["direction"] == direction)
    ].sort_values(
        "rank"
    ).head(top_n)

    fig = px.bar(
        selected,
        x="coefficient",
        y="keyword",
        orientation="h",
        color_discrete_sequence=[
            COLORS[sentiment]
        ]
    )

    fig.update_yaxes(
        autorange="reversed"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        selected.round(4),
        use_container_width=True
    )

    st.info(
        "Feature coefficients describe learned "
        "associations. They do not establish causation "
        "or explain every individual prediction."
    )

    st.warning(
        "Explicit star-rating phrases are present "
        "among learned features. Since labels are "
        "rating-derived, these phrases can make "
        "evaluation performance optimistic."
    )

    download_csv(
        keywords,
        "model_important_keywords.csv",
        "Download Feature Importance Report"
    )


# =====================================================
# PAGE 8: ABOUT PROJECT
# =====================================================

elif page == "About Project":

    st.title("About the Project")

    st.subheader("Project Objective")

    st.write(
        """
        An end-to-end customer feedback analytics
        system that collects historical Amazon reviews,
        performs data cleaning and exploratory analysis,
        trains machine learning sentiment classifiers,
        and presents business insights through an
        interactive application.
        """
    )

    st.subheader("Dataset Source")

    st.markdown(
        "[Amazon Reviews 2023 — McAuley Lab]"
        "(https://huggingface.co/datasets/"
        "McAuley-Lab/Amazon-Reviews-2023)"
    )

    st.write(
        "20,000 historical reviews collected "
        "across five product categories."
    )

    st.subheader("Technology Stack")

    tech = pd.DataFrame({
        "Technology": [
            "Python",
            "Google Sheets",
            "Pandas and NumPy",
            "NLTK",
            "Scikit-learn",
            "TF-IDF",
            "Logistic Regression",
            "Matplotlib and Seaborn",
            "Plotly",
            "Streamlit",
            "Joblib",
            "Git and GitHub"
        ],
        "Purpose": [
            "Core development",
            "Dataset organization",
            "Data processing",
            "Natural language processing",
            "Machine learning",
            "Text feature extraction",
            "Sentiment classification",
            "Evaluation visualizations",
            "Interactive charts",
            "Application frontend",
            "Model serialization",
            "Version control"
        ]
    })

    st.dataframe(
        tech,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("System Architecture")

    st.code(
        """
Historical Amazon Reviews
        |
Data Collection and Google Sheets
        |
Data Cleaning and Validation
        |
Exploratory Data Analysis
        |
NLP Preprocessing
        |
Product-Independent Dataset Split
        |
TF-IDF Feature Extraction
        |
Machine Learning Training
        |
Independent Test Evaluation
        |
Streamlit Business Intelligence Dashboard
        """,
        language="text"
    )

    st.subheader("Final Model Results")

    st.json(metrics)

    st.subheader("Project Limitations")

    for limitation in evaluation["limitations"]:

        st.write("- " + limitation)

    st.write(
        "- Explicit rating expressions may act "
        "as textual proxies for the target."
    )

    st.write(
        "- Product-level review counts are often small."
    )

    st.write(
        "- Portfolio prototype, not a validated "
        "production decision system."
    )

    st.subheader("Developed By")

    st.write("Tushar Kumar")

    st.markdown(
        "[GitHub Profile]"
        "(https://github.com/tushar27-code)"
    )


# =====================================================
# APPLICATION FOOTER
# =====================================================

st.divider()

st.caption(
    "Amazon Review Sentiment Analysis System | "
    "Customer Feedback Intelligence | "
    "Educational Portfolio Project"
)
