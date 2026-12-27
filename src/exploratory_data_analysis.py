
import json
import time
from pathlib import Path

import pandas as pd
import numpy as np

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import (
    CountVectorizer,
    ENGLISH_STOP_WORDS
)


# =====================================================
# 1. CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

with open(
    BASE_DIR / "config/eda_config.json",
    encoding="utf-8"
) as file:
    config = json.load(file)

INPUT_PATH = BASE_DIR / config["input_file"]

FIGURES_DIR = (
    BASE_DIR / config["figures_directory"]
)

TABLES_DIR = (
    BASE_DIR / config["tables_directory"]
)

SUMMARY_PATH = (
    BASE_DIR / config["summary_file"]
)

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TABLES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

sns.set_theme(style="whitegrid")

SENTIMENT_ORDER = [
    "Negative",
    "Neutral",
    "Positive"
]

COLORS = {
    "Negative": "#DC2626",
    "Neutral": "#EAB308",
    "Positive": "#16A34A"
}

start = time.time()


# =====================================================
# 2. LOAD DATASET
# =====================================================

print("=" * 70)
print("AMAZON REVIEW EXPLORATORY DATA ANALYSIS")
print("=" * 70)

df = pd.read_csv(
    INPUT_PATH,
    keep_default_na=False,
    dtype={
        "review_id": str,
        "product_id": str,
        "parent_asin": str
    }
)

df["review_date"] = pd.to_datetime(
    df["review_date"],
    errors="coerce"
)

for column in [
    "rating",
    "word_count",
    "character_count",
    "helpful_votes",
    "review_year"
]:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

df["verified_purchase"] = (
    df["verified_purchase"]
    .astype(str)
    .str.lower()
    .map({
        "true": True,
        "false": False
    })
)

print("\nDataset shape:", df.shape)

print("\nDataset information:")

df.info()


# =====================================================
# 3. HELPER FUNCTIONS
# =====================================================

generated_figures = []
generated_tables = []


def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / filename,
        dpi=config["figure_dpi"],
        bbox_inches="tight"
    )

    plt.close()

    generated_figures.append(filename)

    print("Figure saved:", filename)


def save_table(data, filename, index=True):

    data.to_csv(
        TABLES_DIR / filename,
        index=index,
        encoding="utf-8-sig"
    )

    generated_tables.append(filename)

    print("Table saved:", filename)


def add_bar_labels(ax):

    for container in ax.containers:

        ax.bar_label(
            container,
            fmt="%.0f",
            padding=3,
            fontsize=9
        )


# =====================================================
# 4. STATISTICAL ANALYSIS
# =====================================================

print("\nSTEP 24: STATISTICAL ANALYSIS")

statistics = df[
    [
        "rating",
        "word_count",
        "character_count",
        "helpful_votes"
    ]
].describe().round(2)

print(statistics)

save_table(
    statistics,
    "01_descriptive_statistics.csv"
)

missing_values = (
    df.replace(
        r"^\s*$",
        pd.NA,
        regex=True
    )
    .isna()
    .sum()
    .to_frame("missing_count")
)

missing_values["missing_percentage"] = (
    missing_values["missing_count"]
    / len(df) * 100
).round(2)

save_table(
    missing_values,
    "02_missing_values.csv"
)


# =====================================================
# 5. SENTIMENT DISTRIBUTION
# =====================================================

print("\nSTEP 25: SENTIMENT DISTRIBUTION")

sentiment_counts = (
    df["sentiment"]
    .value_counts()
    .reindex(SENTIMENT_ORDER)
)

sentiment_table = (
    sentiment_counts.to_frame("review_count")
)

sentiment_table["percentage"] = (
    sentiment_counts / len(df) * 100
).round(2)

print(sentiment_table)

save_table(
    sentiment_table,
    "03_sentiment_distribution.csv"
)

plt.figure(figsize=(8, 5))

ax = sentiment_counts.plot(
    kind="bar",
    color=[
        COLORS[label]
        for label in SENTIMENT_ORDER
    ]
)

add_bar_labels(ax)

plt.title("Sentiment Distribution - Quota Sample")
plt.xlabel("Rating-derived sentiment")
plt.ylabel("Number of Reviews")
plt.xticks(rotation=0)
plt.ylim(0, sentiment_counts.max() * 1.15)

save_figure("01_sentiment_distribution.png")


# =====================================================
# 6. CATEGORY ANALYSIS
# =====================================================

print("\nSTEP 26: CATEGORY ANALYSIS")

category_counts = (
    df["category"].value_counts()
)

save_table(
    category_counts.to_frame("review_count"),
    "04_category_distribution.csv"
)

category_sentiment = pd.crosstab(
    df["category"],
    df["sentiment"]
).reindex(
    columns=SENTIMENT_ORDER
)

print(category_sentiment)

save_table(
    category_sentiment,
    "05_category_sentiment_counts.csv"
)

category_percentages = (
    category_sentiment.div(
        category_sentiment.sum(axis=1),
        axis=0
    ) * 100
).round(2)

save_table(
    category_percentages,
    "06_category_sentiment_percentages.csv"
)

category_sentiment.plot(
    kind="barh",
    stacked=True,
    figsize=(11, 6),
    color=[
        COLORS[label]
        for label in SENTIMENT_ORDER
    ]
)

plt.title("Category-wise Sentiment Counts")
plt.xlabel("Number of Reviews")
plt.ylabel("Product Category")

save_figure("02_category_sentiment_counts.png")

plt.figure(figsize=(10, 5))

sns.heatmap(
    category_percentages,
    annot=True,
    fmt=".2f",
    cmap="Blues"
)

plt.title("Category Sentiment Share - Quota Sample")

save_figure("03_category_sentiment_heatmap.png")


# =====================================================
# 7. RATING ANALYSIS
# =====================================================

print("\nSTEP 27: RATING ANALYSIS")

rating_counts = (
    df["rating"]
    .value_counts()
    .sort_index()
)

save_table(
    rating_counts.to_frame("review_count"),
    "07_rating_distribution.csv"
)

plt.figure(figsize=(8, 5))

ax = rating_counts.plot(
    kind="bar",
    color=[
        "#DC2626",
        "#F97316",
        "#EAB308",
        "#84CC16",
        "#16A34A"
    ]
)

add_bar_labels(ax)

plt.title("Star Rating Distribution")
plt.xlabel("Star Rating")
plt.ylabel("Number of Reviews")
plt.xticks(rotation=0)
plt.ylim(0, rating_counts.max() * 1.15)

save_figure("04_rating_distribution.png")


# =====================================================
# 8. REVIEW LENGTH ANALYSIS
# =====================================================

print("\nSTEP 28: REVIEW LENGTH ANALYSIS")

length_summary = (
    df.groupby("sentiment")["word_count"]
    .agg([
        "count",
        "mean",
        "median",
        "min",
        "max",
        "std"
    ])
    .round(2)
)

print(length_summary)

save_table(
    length_summary,
    "08_review_length_by_sentiment.csv"
)

plt.figure(figsize=(10, 5))

sns.histplot(
    df["word_count"],
    bins=50,
    color="#2563EB"
)

plt.title("Review Word Count Distribution")
plt.xlabel("Number of Words")
plt.ylabel("Frequency")

save_figure("05_review_length_distribution.png")

plt.figure(figsize=(9, 5))

sns.boxplot(
    data=df,
    x="sentiment",
    y="word_count",
    hue="sentiment",
    order=SENTIMENT_ORDER,
    palette=COLORS,
    legend=False,
    showfliers=False
)

plt.title("Review Length by Sentiment")
plt.ylabel("Word Count - Outliers Hidden")
plt.xlabel("Sentiment")

save_figure("06_review_length_boxplot.png")


# =====================================================
# 9. VERIFIED PURCHASE ANALYSIS
# =====================================================

print("\nSTEP 29: VERIFIED PURCHASE ANALYSIS")

purchase_sentiment = pd.crosstab(
    df["verified_purchase"],
    df["sentiment"]
).reindex(
    columns=SENTIMENT_ORDER,
    fill_value=0
)

print(purchase_sentiment)

save_table(
    purchase_sentiment,
    "09_verified_purchase_sentiment.csv"
)

purchase_sentiment.plot(
    kind="bar",
    figsize=(9, 5),
    color=[
        COLORS[label]
        for label in SENTIMENT_ORDER
    ]
)

plt.title("Verified Purchase vs Sentiment")
plt.xlabel("Verified Purchase")
plt.ylabel("Number of Reviews")
plt.xticks(rotation=0)

save_figure("07_verified_purchase_sentiment.png")


# =====================================================
# 10. HELPFUL VOTES ANALYSIS
# =====================================================

print("\nSTEP 30: HELPFUL VOTES ANALYSIS")

helpful_summary = (
    df.groupby("sentiment")["helpful_votes"]
    .agg([
        "count",
        "sum",
        "mean",
        "median",
        "max"
    ])
    .round(2)
)

print(helpful_summary)

save_table(
    helpful_summary,
    "10_helpful_votes_by_sentiment.csv"
)

plt.figure(figsize=(8, 5))

helpful_summary["mean"].reindex(
    SENTIMENT_ORDER
).plot(
    kind="bar",
    color=[
        COLORS[label]
        for label in SENTIMENT_ORDER
    ]
)

plt.title("Average Helpful Votes by Sentiment")
plt.xlabel("Sentiment")
plt.ylabel("Average Helpful Votes")
plt.xticks(rotation=0)

save_figure("08_average_helpful_votes.png")

top_helpful = df.nlargest(
    20,
    "helpful_votes"
)[
    [
        "review_id",
        "parent_asin",
        "category",
        "product_name",
        "rating",
        "sentiment",
        "helpful_votes",
        "clean_review_title",
        "clean_review_text"
    ]
]

save_table(
    top_helpful,
    "11_top_helpful_reviews.csv",
    index=False
)


# =====================================================
# 11. HISTORICAL REVIEW TRENDS
# =====================================================

print("\nSTEP 31: HISTORICAL REVIEW TRENDS")

yearly_reviews = (
    df.groupby("review_year")
    .size()
    .sort_index()
)

save_table(
    yearly_reviews.to_frame("review_count"),
    "12_yearly_review_counts.csv"
)

plt.figure(figsize=(11, 5))

yearly_reviews.plot(
    marker="o",
    color="#2563EB"
)

plt.title("Historical Review Counts in Sample")
plt.xlabel("Review Year")
plt.ylabel("Number of Sampled Reviews")

save_figure("09_yearly_review_counts.png")

yearly_sentiment = pd.crosstab(
    df["review_year"],
    df["sentiment"]
).reindex(
    columns=SENTIMENT_ORDER,
    fill_value=0
)

save_table(
    yearly_sentiment,
    "13_yearly_sentiment_counts.csv"
)

yearly_sentiment.plot(
    figsize=(11, 6),
    marker="o",
    color=[
        COLORS[label]
        for label in SENTIMENT_ORDER
    ]
)

plt.title("Historical Sentiment Counts in Sample")
plt.xlabel("Review Year")
plt.ylabel("Number of Sampled Reviews")

save_figure("10_yearly_sentiment_trends.png")


# =====================================================
# 12. FREQUENT WORDS AND PHRASES
# =====================================================

print("\nSTEP 32: WORD AND PHRASE ANALYSIS")

# Preserve important negation words.

stop_words = sorted(
    set(ENGLISH_STOP_WORDS)
    - {"no", "not", "never", "nor", "cannot"}
)


def extract_frequent_terms(
    texts,
    ngram_range,
    top_n
):

    vectorizer = CountVectorizer(
        stop_words=stop_words,
        ngram_range=ngram_range,
        min_df=config[
            "minimum_word_document_frequency"
        ],
        max_features=30000
    )

    matrix = vectorizer.fit_transform(texts)

    frequencies = np.asarray(
        matrix.sum(axis=0)
    ).ravel()

    document_counts = np.asarray(
        (matrix > 0).sum(axis=0)
    ).ravel()

    terms = pd.DataFrame({
        "term": vectorizer.get_feature_names_out(),
        "frequency": frequencies,
        "review_count": document_counts
    })

    return terms.sort_values(
        "frequency",
        ascending=False
    ).head(top_n)


for sentiment in SENTIMENT_ORDER:

    subset = df.loc[
        df["sentiment"] == sentiment,
        "model_text"
    ]

    for name, ngram in [
        ("words", (1, 1)),
        ("phrases", (2, 2))
    ]:

        terms = extract_frequent_terms(
            subset,
            ngram,
            config["top_n_words"]
        )

        prefix = sentiment.lower()

        save_table(
            terms,
            f"{prefix}_top_{name}.csv",
            index=False
        )

        plt.figure(figsize=(10, 7))

        plot_data = terms.sort_values(
            "frequency"
        )

        plt.barh(
            plot_data["term"],
            plot_data["frequency"],
            color=COLORS[sentiment]
        )

        plt.title(
            f"Top {sentiment} Review {name.title()}"
        )

        plt.xlabel("Term Frequency")

        save_figure(
            f"{prefix}_top_{name}.png"
        )


# =====================================================
# 13. PRODUCT LEVEL ANALYSIS
# =====================================================

print("\nSTEP 33: PRODUCT LEVEL ANALYSIS")

df["product_display_name"] = (
    df["product_name"].astype(str).str.strip()
)

missing_name = (
    df["product_display_name"].eq("")
)

df.loc[
    missing_name,
    "product_display_name"
] = (
    "ASIN: " +
    df.loc[missing_name, "parent_asin"]
)

product_summary = (
    df.groupby("parent_asin")
    .agg(
        product_name=(
            "product_display_name",
            "first"
        ),
        review_count=("review_id", "count"),
        average_rating=("rating", "mean"),
        helpful_votes=("helpful_votes", "sum")
    )
)

product_sentiment = pd.crosstab(
    df["parent_asin"],
    df["sentiment"]
).reindex(
    columns=SENTIMENT_ORDER,
    fill_value=0
)

product_summary = product_summary.join(
    product_sentiment
)

product_summary["negative_share"] = (
    product_summary["Negative"]
    / product_summary["review_count"]
    * 100
).round(2)

product_summary["average_rating"] = (
    product_summary["average_rating"]
    .round(2)
)

eligible_products = product_summary[
    product_summary["review_count"]
    >= config["minimum_product_reviews"]
].copy()

save_table(
    product_summary,
    "14_all_product_statistics.csv"
)

save_table(
    eligible_products.sort_values(
        "review_count",
        ascending=False
    ),
    "15_eligible_product_statistics.csv"
)

top_products = (
    eligible_products
    .sort_values(
        "review_count",
        ascending=False
    )
    .head(config["top_n_products"])
)

save_table(
    top_products,
    "16_top_sampled_products.csv"
)

if not top_products.empty:

    plt.figure(figsize=(10, 6))

    top_products["review_count"].sort_values().plot(
        kind="barh",
        color="#2563EB"
    )

    plt.title("Products with Most Reviews in Sample")
    plt.xlabel("Sampled Review Count")
    plt.ylabel("Parent ASIN")

    save_figure("11_top_sampled_products.png")


# =====================================================
# 14. CORRELATION ANALYSIS
# =====================================================

print("\nCORRELATION ANALYSIS")

correlation = df[
    [
        "rating",
        "word_count",
        "character_count",
        "helpful_votes"
    ]
].corr(
    method="spearman"
).round(3)

save_table(
    correlation,
    "17_spearman_correlation.csv"
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    fmt=".3f"
)

plt.title("Spearman Correlation Matrix")

save_figure("12_correlation_matrix.png")


# =====================================================
# 15. BUSINESS INSIGHTS REPORT
# =====================================================

print("\nSTEP 34: BUSINESS INSIGHTS REPORT")

summary = {
    "total_reviews": len(df),
    "total_columns": len(df.columns) - 1,
    "unique_products": int(
        df["parent_asin"].nunique()
    ),
    "total_categories": int(
        df["category"].nunique()
    ),
    "average_rating": round(
        float(df["rating"].mean()),
        4
    ),
    "average_review_words": round(
        float(df["word_count"].mean()),
        2
    ),
    "median_review_words": float(
        df["word_count"].median()
    ),
    "verified_purchase_percentage": round(
        float(df["verified_purchase"].mean())
        * 100,
        2
    ),
    "total_helpful_votes": int(
        df["helpful_votes"].sum()
    ),
    "sentiment_distribution": {
        str(key): int(value)
        for key, value in
        sentiment_counts.items()
    },
    "category_distribution": {
        str(key): int(value)
        for key, value in
        category_counts.items()
    },
    "earliest_review_date": str(
        df["review_date"].min().date()
    ),
    "latest_review_date": str(
        df["review_date"].max().date()
    ),
    "products_meeting_minimum_reviews": len(
        eligible_products
    ),
    "longest_average_reviews_sentiment": str(
        length_summary["mean"].idxmax()
    ),
    "highest_average_helpful_votes_sentiment": str(
        helpful_summary["mean"].idxmax()
    ),
    "generated_figures": len(
        generated_figures
    ),
    "generated_tables": len(
        generated_tables
    ),
    "figure_files": generated_figures,
    "table_files": generated_tables,
    "sampling_limitations": [
        "Sequential quota-based sample",
        "Sentiment proportions intentionally controlled",
        "Rating-derived sentiment labels",
        "Historical data, not current Amazon reviews",
        "Product-level sample sizes are often small",
        "Incomplete product metadata",
        "Language detection may misclassify reviews",
        "Review counts do not measure sales or popularity"
    ],
    "duration_minutes": round(
        (time.time() - start) / 60,
        2
    )
}

with open(
    SUMMARY_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )

print("\n" + "=" * 70)
print("FINAL EDA SUMMARY")
print("=" * 70)

print(json.dumps(summary, indent=4))

print("\nEDA figures:", FIGURES_DIR)
print("EDA tables:", TABLES_DIR)
print("EDA summary:", SUMMARY_PATH)

print("\nEXPLORATORY DATA ANALYSIS COMPLETED")
print("=" * 70)
