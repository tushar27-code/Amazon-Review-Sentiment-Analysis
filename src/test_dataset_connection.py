import requests
import json

BASE_URL = (
    "https://huggingface.co/datasets/"
    "McAuley-Lab/Amazon-Reviews-2023/"
    "resolve/main/raw/review_categories/"
)

CATEGORY = "Electronics"

DATA_URL = f"{BASE_URL}{CATEGORY}.jsonl"

print("=" * 60)
print("AMAZON REVIEW DATASET CONNECTION TEST")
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

        review = json.loads(line)

        count += 1

        if count == 1:

            print("\nConnection successful!")

            print("\nAvailable columns:")

            for column in review.keys():
                print(column)

        print(f"\nReview {count}")
        print("Product ASIN:", review.get("asin"))
        print("Rating:", review.get("rating"))
        print("Title:", review.get("title"))
        print("Review:", review.get("text"))

        if count >= 5:
            break

print("\n" + "=" * 60)
print(f"Reviews retrieved: {count}")

if count == 5:
    print("DATASET CONNECTION TEST PASSED")
else:
    print("DATASET CONNECTION TEST FAILED")

print("=" * 60)