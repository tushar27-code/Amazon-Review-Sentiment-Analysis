
import json
from pathlib import Path

import pandas as pd
import numpy as np
import joblib

from scipy.sparse import load_npz


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data/processed/nlp"

MODELS_DIR = BASE_DIR / "models"

REPORTS_DIR = BASE_DIR / "reports"

print("=" * 70)
print("NLP FEATURE VERIFICATION")
print("=" * 70)

vectorizer = joblib.load(
    MODELS_DIR / "tfidf_vectorizer.joblib"
)

with open(
    REPORTS_DIR / "nlp_preprocessing_summary.json",
    encoding="utf-8"
) as file:

    summary = json.load(file)

datasets = {}
matrices = {}
labels = {}

for name in ["train", "validation", "test"]:

    datasets[name] = pd.read_csv(
        DATA_DIR / f"{name}_dataset.csv",
        keep_default_na=False,
        dtype={
            "review_id": str,
            "parent_asin": str
        }
    )

    matrices[name] = load_npz(
        DATA_DIR / f"X_{name}.npz"
    )

    labels[name] = np.load(
        DATA_DIR / f"y_{name}.npy",
        allow_pickle=False
    )

    print(f"\n{name.upper()}")

    print("Dataset:", datasets[name].shape)
    print("Features:", matrices[name].shape)
    print("Labels:", labels[name].shape)

    print(
        "Sentiment distribution:",
        datasets[name]["sentiment"]
        .value_counts()
        .to_dict()
    )

vocab_size = len(vectorizer.vocabulary_)

combined = pd.concat(
    datasets.values(),
    ignore_index=True
)

checks = {
    "Total records reconciled": (
        len(combined)
        == summary["final_nlp_reviews"]
    ),
    "Original records reconciled": (
        len(combined)
        + summary["empty_reviews_removed"]
        + summary["conflicting_label_reviews_removed"]
        + summary["duplicate_reviews_removed"]
        == summary["original_cleaned_reviews"]
    ),
    "Unique review IDs": (
        combined["review_id"].is_unique
    ),
    "Unique normalized texts": (
        combined["text_hash"].is_unique
    ),
    "No empty NLP text": bool(
        combined["nlp_text"]
        .str.strip()
        .ne("")
        .all()
    ),
    "No product overlap": (
        combined["parent_asin"].nunique()
        == sum(
            subset["parent_asin"].nunique()
            for subset in datasets.values()
        )
    ),
    "Three classes in every split": all(
        set(y.tolist()) == {0, 1, 2}
        for y in labels.values()
    ),
    "Feature rows match dataset rows": all(
        matrices[name].shape[0]
        == len(datasets[name])
        for name in datasets
    ),
    "Label counts match dataset rows": all(
        len(labels[name])
        == len(datasets[name])
        for name in datasets
    ),
    "Labels aligned with CSV datasets": all(
        np.array_equal(
            labels[name],
            datasets[name]["label"].to_numpy()
        )
        for name in datasets
    ),
    "Feature dimensions consistent": all(
        matrix.shape[1] == vocab_size
        for matrix in matrices.values()
    ),
    "All feature values finite": all(
        bool(np.isfinite(matrix.data).all())
        for matrix in matrices.values()
    ),
    "TF-IDF values nonnegative": all(
        bool((matrix.data >= 0).all())
        for matrix in matrices.values()
    ),
    "Vectorizer vocabulary valid": (
        0 < vocab_size <= 30000
    ),
    "Saved vectorizer transformation consistent": all(
        (
            vectorizer.transform(
                datasets[name]["nlp_text"].head(10)
            )
            - matrices[name][:10]
        ).power(2).sum() < 1e-8
        for name in datasets
    )
}

checks = {
    name: bool(result)
    for name, result in checks.items()
}

print("\nVALIDATION CHECKS")
print("-" * 70)

for name, result in checks.items():

    print(
        f"{name}: "
        f"{'PASSED' if result else 'FAILED'}"
    )

passed = sum(checks.values())

status = (
    "PASSED"
    if all(checks.values())
    else "FAILED"
)

report = {
    "total_reviews": len(combined),
    "vocabulary_size": vocab_size,
    "checks_passed": passed,
    "total_checks": len(checks),
    "verification_status": status,
    "checks": checks
}

with open(
    REPORTS_DIR / "nlp_verification.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(report, file, indent=4)

print("\n" + "=" * 70)
print("FINAL NLP VERIFICATION")
print("=" * 70)

print(f"Checks passed: {passed}/{len(checks)}")
print("FINAL STATUS:", status)

if status != "PASSED":

    raise SystemExit(1)
