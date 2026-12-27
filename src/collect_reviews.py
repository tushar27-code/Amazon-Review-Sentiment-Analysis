
import json
import hashlib
import logging
import time
from pathlib import Path
from collections import Counter

import requests
import pandas as pd


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

CONFIG_PATH = BASE_DIR / "config" / "data_collection.json"

LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    config = json.load(file)

BASE_URL = config["base_url"]
CATEGORIES = config["categories"]
TARGET = config["reviews_per_category"]
SENTIMENT_TARGETS = config["sentiment_targets"]
RANDOM_SEED = config["random_seed"]
MAX_PER_PRODUCT = config["max_reviews_per_product"]
MIN_LENGTH = config["minimum_review_length"]
MAX_SCAN = config["maximum_records_scanned_per_category"]

OUTPUT_PATH = BASE_DIR / config["output_file"]
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

SUMMARY_PATH = BASE_DIR / "reports" / "data_collection_summary.json"
SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)

assert sum(SENTIMENT_TARGETS.values()) == TARGET


# =====================================================
# 2. LOGGING CONFIGURATION
# =====================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(
            LOG_DIR / "data_collection.log",
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ]
)

COLUMNS = [
    "review_id",
    "product_id",
    "parent_asin",
    "product_name",
    "category",
    "rating",
    "review_title",
    "review_text",
    "review_date",
    "verified_purchase",
    "helpful_votes",
    "sentiment"
]


# =====================================================
# 3. HELPER FUNCTIONS
# =====================================================

def get_sentiment(rating):

    if rating <= 2:
        return "Negative"

    if rating == 3:
        return "Neutral"

    return "Positive"


def generate_review_id(review):

    fields = [
        review.get("user_id"),
        review.get("asin"),
        review.get("timestamp"),
        review.get("text")
    ]

    value = json.dumps(
        fields,
        ensure_ascii=False,
        default=str
    )

    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()[:24]


def convert_date(timestamp):

    date = pd.to_datetime(
        timestamp,
        unit="ms",
        errors="coerce",
        utc=True
    )

    if pd.isna(date):
        return None

    return date.strftime("%Y-%m-%d")


def normalize_text(text):

    return " ".join(
        str(text).lower().split()
    )


def text_hash(text):

    return hashlib.sha256(
        normalize_text(text).encode("utf-8")
    ).hexdigest()


def save_checkpoint(records, path):

    df = pd.DataFrame(records, columns=COLUMNS)

    temporary_path = path.with_suffix(".tmp")

    df.to_csv(
        temporary_path,
        index=False,
        encoding="utf-8-sig"
    )

    temporary_path.replace(path)


# =====================================================
# 4. CATEGORY COLLECTION
# =====================================================

def collect_category(
    category,
    global_seen_ids,
    global_seen_texts
):

    data_url = f"{BASE_URL}{category}.jsonl"

    category_path = (
        OUTPUT_PATH.parent /
        f"{category}_reviews.csv"
    )

    records = []
    sentiment_counts = Counter()
    product_counts = Counter()

    scanned = 0
    skipped = 0

    logging.info("=" * 60)
    logging.info(f"Category: {category}")
    logging.info(f"Source: {data_url}")

    # Resume previously collected records
    if category_path.exists():

        existing = pd.read_csv(
            category_path,
            keep_default_na=False
        )

        for record in existing.to_dict("records"):

            review_id = record["review_id"]
            sentiment = record["sentiment"]
            parent_asin = record["parent_asin"]
            review_hash = text_hash(record["review_text"])

            if sentiment not in SENTIMENT_TARGETS:
                continue

            if sentiment_counts[sentiment] >= SENTIMENT_TARGETS[sentiment]:
                continue

            if product_counts[parent_asin] >= MAX_PER_PRODUCT:
                continue

            if review_id in global_seen_ids:
                continue

            if review_hash in global_seen_texts:
                continue

            records.append(record)

            global_seen_ids.add(review_id)
            global_seen_texts.add(review_hash)

            sentiment_counts[sentiment] += 1
            product_counts[parent_asin] += 1

        logging.info(
            f"Resumed {len(records)} existing reviews"
        )

    if len(records) == TARGET:

        logging.info("Category already completed")

        save_checkpoint(records, category_path)

        return pd.DataFrame(records, columns=COLUMNS)

    # Stream remote JSONL file
    try:

        with requests.get(
            data_url,
            stream=True,
            timeout=(30, 120)
        ) as response:

            response.raise_for_status()

            logging.info(
                f"HTTP status: {response.status_code}"
            )

            for line in response.iter_lines(
                chunk_size=65536
            ):

                if not line:
                    continue

                scanned += 1

                if scanned > MAX_SCAN:
                    logging.warning("Scan limit reached")
                    break

                try:
                    review = json.loads(line)

                except (json.JSONDecodeError, UnicodeError):
                    skipped += 1
                    continue

                text = str(
                    review.get("text") or ""
                ).strip()

                rating = review.get("rating")

                product_id = review.get("asin")

                parent_asin = (
                    review.get("parent_asin")
                    or product_id
                )

                # Basic data quality checks
                if len(text) < MIN_LENGTH:
                    skipped += 1
                    continue

                if rating not in [1, 2, 3, 4, 5]:
                    skipped += 1
                    continue

                if not product_id or not parent_asin:
                    skipped += 1
                    continue

                sentiment = get_sentiment(rating)

                # Enforce sentiment targets
                if (
                    sentiment_counts[sentiment]
                    >= SENTIMENT_TARGETS[sentiment]
                ):
                    skipped += 1
                    continue

                # Limit product dominance
                if product_counts[parent_asin] >= MAX_PER_PRODUCT:
                    skipped += 1
                    continue

                review_id = generate_review_id(review)
                review_hash = text_hash(text)

                # Remove duplicates across categories
                if review_id in global_seen_ids:
                    skipped += 1
                    continue

                if review_hash in global_seen_texts:
                    skipped += 1
                    continue

                record = {
                    "review_id": review_id,
                    "product_id": product_id,
                    "parent_asin": parent_asin,
                    "product_name": None,
                    "category": category,
                    "rating": int(rating),
                    "review_title": review.get("title"),
                    "review_text": text,
                    "review_date": convert_date(
                        review.get("timestamp")
                    ),
                    "verified_purchase": review.get(
                        "verified_purchase"
                    ),
                    "helpful_votes": review.get(
                        "helpful_vote", 0
                    ),
                    "sentiment": sentiment
                }

                records.append(record)

                global_seen_ids.add(review_id)
                global_seen_texts.add(review_hash)

                sentiment_counts[sentiment] += 1
                product_counts[parent_asin] += 1

                # Save every 250 accepted reviews
                if len(records) % 250 == 0:

                    save_checkpoint(
                        records,
                        category_path
                    )

                    logging.info(
                        f"{category}: "
                        f"{len(records)}/{TARGET} | "
                        f"Positive: {sentiment_counts['Positive']} | "
                        f"Neutral: {sentiment_counts['Neutral']} | "
                        f"Negative: {sentiment_counts['Negative']} | "
                        f"Scanned: {scanned}"
                    )

                if len(records) >= TARGET:
                    break

    except (requests.RequestException, OSError) as error:

        logging.error(
            f"Collection interrupted: {error}"
        )

        save_checkpoint(records, category_path)

        logging.info("Partial progress saved")

        raise

    finally:

        save_checkpoint(records, category_path)

    logging.info(
        f"Category completed: {len(records)}/{TARGET}"
    )

    logging.info(
        f"Source records scanned: {scanned}"
    )

    logging.info(
        f"Skipped records: {skipped}"
    )

    logging.info(
        f"Sentiment distribution: {dict(sentiment_counts)}"
    )

    if len(records) < TARGET:

        logging.warning(
            f"Category target not reached: {category}"
        )

    return pd.DataFrame(records, columns=COLUMNS)


# =====================================================
# 5. MAIN COLLECTION PIPELINE
# =====================================================

def main():

    start_time = time.time()

    all_data = []

    global_seen_ids = set()
    global_seen_texts = set()

    print("=" * 70)
    print("AMAZON REVIEW SENTIMENT ANALYSIS")
    print("AUTOMATED DATA COLLECTION PIPELINE")
    print("=" * 70)

    print(f"\nCategories: {len(CATEGORIES)}")
    print(f"Reviews per category: {TARGET:,}")
    print(f"Total target: {len(CATEGORIES) * TARGET:,}")

    for category in CATEGORIES:

        category_df = collect_category(
            category,
            global_seen_ids,
            global_seen_texts
        )

        all_data.append(category_df)

    final_df = pd.concat(
        all_data,
        ignore_index=True
    )

    # Final duplicate verification
    final_df = final_df.drop_duplicates(
        subset=["review_id"]
    )

    # Shuffle consolidated dataset
    final_df = final_df.sample(
        frac=1,
        random_state=RANDOM_SEED
    ).reset_index(drop=True)

    final_df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    duration = round(
        (time.time() - start_time) / 60,
        2
    )

    expected_total = len(CATEGORIES) * TARGET

    category_distribution = {
        str(key): int(value)
        for key, value in
        final_df["category"].value_counts().items()
    }

    sentiment_distribution = {
        str(key): int(value)
        for key, value in
        final_df["sentiment"].value_counts().items()
    }

    complete = all(
        category_distribution.get(category, 0) == TARGET
        for category in CATEGORIES
    )

    summary = {
        "dataset_source": config["dataset_name"],
        "sampling_method": "Sequential streaming with sentiment quotas",
        "target_reviews": expected_total,
        "collected_reviews": len(final_df),
        "collection_status": (
            "COMPLETED" if complete else "INCOMPLETE"
        ),
        "unique_review_ids": int(
            final_df["review_id"].nunique()
        ),
        "unique_products": int(
            final_df["parent_asin"].nunique()
        ),
        "category_distribution": category_distribution,
        "sentiment_distribution": sentiment_distribution,
        "collection_duration_minutes": duration,
        "output_file": str(OUTPUT_PATH)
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
    print("FINAL DATA COLLECTION SUMMARY")
    print("=" * 70)

    print(
        f"\nCollection status: "
        f"{summary['collection_status']}"
    )

    print(f"Target reviews: {expected_total:,}")
    print(f"Collected reviews: {len(final_df):,}")

    print(
        f"Unique products: "
        f"{final_df['parent_asin'].nunique():,}"
    )

    print("\nCategory distribution:")
    print(final_df["category"].value_counts())

    print("\nRating distribution:")
    print(final_df["rating"].value_counts().sort_index())

    print("\nSentiment distribution:")
    print(final_df["sentiment"].value_counts())

    print("\nCategory-wise sentiment distribution:")

    print(
        pd.crosstab(
            final_df["category"],
            final_df["sentiment"]
        )
    )

    print(f"\nDuration: {duration} minutes")

    print(f"\nDataset saved: {OUTPUT_PATH}")
    print(f"Summary saved: {SUMMARY_PATH}")

    print("=" * 70)


if __name__ == "__main__":
    main()
