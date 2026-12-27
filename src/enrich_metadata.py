
import json
import time
from pathlib import Path

import pandas as pd
import requests


BASE_DIR = Path(__file__).resolve().parent.parent

with open(
    BASE_DIR / "config/metadata_config.json",
    encoding="utf-8"
) as file:
    config = json.load(file)

INPUT_PATH = BASE_DIR / config["input_file"]
METADATA_PATH = BASE_DIR / config["metadata_file"]
OUTPUT_PATH = BASE_DIR / config["output_file"]

REPORT_PATH = (
    BASE_DIR / "reports/metadata_enrichment.json"
)

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

REPORT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

COLUMNS = [
    "parent_asin",
    "category",
    "product_name",
    "product_main_category",
    "product_store",
    "product_price",
    "product_average_rating",
    "product_rating_count"
]


def collect_metadata(category, required_asins):

    cache_path = (
        METADATA_PATH.parent /
        f"{category}_metadata.csv"
    )

    matched = {}

    if cache_path.exists():

        cached = pd.read_csv(
            cache_path,
            keep_default_na=False,
            dtype={"parent_asin": str}
        )

        matched = {
            row["parent_asin"]: row
            for row in cached.to_dict("records")
            if row["parent_asin"] in required_asins
        }

    remaining = required_asins - set(matched)

    print("\n" + "=" * 60)
    print("Category:", category)
    print("Required products:", len(required_asins))
    print("Cached products:", len(matched))

    if not remaining:
        return list(matched.values())

    url = (
        f"{config['base_url']}"
        f"meta_{category}.jsonl"
    )

    scanned = 0

    def save_cache():

        pd.DataFrame(
            list(matched.values()),
            columns=COLUMNS
        ).to_csv(
            cache_path,
            index=False,
            encoding="utf-8-sig"
        )

    try:

        with requests.get(
            url,
            stream=True,
            timeout=(30, 120)
        ) as response:

            response.raise_for_status()

            print("HTTP status:", response.status_code)

            for line in response.iter_lines(
                chunk_size=65536
            ):

                if not line:
                    continue

                if scanned >= config[
                    "maximum_records_scanned_per_category"
                ]:
                    print("Configured scan limit reached")
                    break

                scanned += 1

                try:
                    product = json.loads(line)
                except (json.JSONDecodeError, UnicodeError):
                    continue

                asin = product.get("parent_asin")

                if asin in remaining:

                    matched[asin] = {
                        "parent_asin": asin,
                        "category": category,
                        "product_name": product.get("title"),
                        "product_main_category": product.get(
                            "main_category"
                        ),
                        "product_store": product.get("store"),
                        "product_price": product.get("price"),
                        "product_average_rating": product.get(
                            "average_rating"
                        ),
                        "product_rating_count": product.get(
                            "rating_number"
                        )
                    }

                    remaining.remove(asin)

                    if len(matched) % 250 == 0:

                        save_cache()

                        print(
                            f"Matched: {len(matched):,}/"
                            f"{len(required_asins):,} | "
                            f"Scanned: {scanned:,}"
                        )

                if scanned % 50000 == 0:

                    print(
                        f"Scanned: {scanned:,} | "
                        f"Matched: {len(matched):,}"
                    )

                if not remaining:
                    break

    finally:
        save_cache()

    print("Records scanned:", scanned)
    print("Matched products:", len(matched))
    print("Unmatched products:", len(remaining))

    return list(matched.values())


def main():

    start = time.time()

    reviews = pd.read_csv(
        INPUT_PATH,
        keep_default_na=False,
        dtype={
            "parent_asin": str,
            "product_id": str,
            "review_id": str
        }
    )

    all_metadata = []

    for category in config["categories"]:

        required_asins = set(
            reviews.loc[
                reviews["category"] == category,
                "parent_asin"
            ]
        )

        records = collect_metadata(
            category,
            required_asins
        )

        all_metadata.extend(records)

    metadata = pd.DataFrame(
        all_metadata,
        columns=COLUMNS
    )

    metadata = metadata.drop_duplicates(
        subset=["category", "parent_asin"]
    )

    metadata.to_csv(
        METADATA_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    reviews = reviews.drop(
        columns=["product_name"],
        errors="ignore"
    )

    enriched = reviews.merge(
        metadata,
        on=["category", "parent_asin"],
        how="left",
        validate="many_to_one",
        indicator=True
    )

    enriched["metadata_matched"] = (
        enriched["_merge"] == "both"
    )

    enriched = enriched.drop(columns=["_merge"])

    assert len(enriched) == len(reviews)

    assert enriched["review_id"].is_unique

    enriched.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    matched_reviews = int(
        enriched["metadata_matched"].sum()
    )

    coverage = round(
        matched_reviews / len(enriched) * 100,
        2
    )

    report = {
        "total_reviews": len(enriched),
        "unique_parent_products": int(
            enriched["parent_asin"].nunique()
        ),
        "matched_category_product_pairs": len(metadata),
        "matched_reviews": matched_reviews,
        "unmatched_reviews": len(enriched) - matched_reviews,
        "metadata_coverage_percentage": coverage,
        "missing_product_names": int(
            enriched["product_name"]
            .fillna("")
            .str.strip()
            .eq("")
            .sum()
        ),
        "duration_minutes": round(
            (time.time() - start) / 60,
            2
        ),
        "output_file": str(OUTPUT_PATH)
    }

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    print("\n" + "=" * 60)
    print("METADATA ENRICHMENT SUMMARY")
    print("=" * 60)

    print(json.dumps(report, indent=4))

    print("\nMETADATA ENRICHMENT COMPLETED")


if __name__ == "__main__":
    main()
