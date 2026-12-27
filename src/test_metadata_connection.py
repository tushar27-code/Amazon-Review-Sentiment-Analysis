
import requests
import json

BASE_URL = (
    "https://huggingface.co/datasets/"
    "McAuley-Lab/Amazon-Reviews-2023/"
    "resolve/main/raw/meta_categories/"
)

CATEGORY = "Electronics"

DATA_URL = f"{BASE_URL}meta_{CATEGORY}.jsonl"

print("=" * 60)
print("PRODUCT METADATA CONNECTION TEST")
print("=" * 60)

print(f"\nSource: {DATA_URL}")

with requests.get(
    DATA_URL,
    stream=True,
    timeout=(30, 120)
) as response:

    print(f"\nHTTP status: {response.status_code}")

    response.raise_for_status()

    count = 0

    for line in response.iter_lines(chunk_size=8192):

        if not line:
            continue

        product = json.loads(line)

        count += 1

        if count == 1:

            print("\nAvailable metadata columns:")

            for column in product.keys():
                print(column)

        print(f"\nProduct {count}")

        print("Parent ASIN:", product.get("parent_asin"))
        print("Product name:", product.get("title"))
        print("Main category:", product.get("main_category"))
        print("Average rating:", product.get("average_rating"))
        print("Rating count:", product.get("rating_number"))
        print("Price:", product.get("price"))
        print("Store:", product.get("store"))

        if count >= 5:
            break

print("\n" + "=" * 60)
print(f"Products retrieved: {count}")

if count == 5:
    print("METADATA CONNECTION TEST PASSED")
else:
    print("METADATA CONNECTION TEST FAILED")

print("=" * 60)
