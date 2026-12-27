
import json
import time
import hashlib
from pathlib import Path

import pandas as pd
import numpy as np
import joblib

from scipy.sparse import save_npz

from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer

from text_preprocessing import prepare_review


# =====================================================
# 1. CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

with open(
    BASE_DIR / "config/nlp_config.json",
    encoding="utf-8"
) as file:

    config = json.load(file)

INPUT_PATH = BASE_DIR / config["input_file"]

OUTPUT_DIR = BASE_DIR / config["output_directory"]

MODELS_DIR = BASE_DIR / config["models_directory"]

REPORT_PATH = BASE_DIR / config["report_file"]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS_DIR.mkdir(parents=True, exist_ok=True)

SEED = config["random_seed"]

LABEL_MAPPING = config["label_mapping"]

start = time.time()

print("=" * 70)
print("NLP PREPROCESSING AND FEATURE ENGINEERING")
print("=" * 70)


# =====================================================
# 2. LOAD CLEANED DATASET
# =====================================================

df = pd.read_csv(
    INPUT_PATH,
    keep_default_na=False,
    dtype={
        "review_id": str,
        "parent_asin": str
    }
)

original_count = len(df)

required_columns = [
    "review_id",
    "parent_asin",
    "sentiment",
    "clean_review_title",
    "clean_review_text"
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:

    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

print("\nOriginal dataset shape:", df.shape)


# =====================================================
# 3. NLP TEXT NORMALIZATION
# =====================================================

print("\nNormalizing review text...")

df["nlp_text"] = [
    prepare_review(title, review)
    for title, review in zip(
        df["clean_review_title"],
        df["clean_review_text"]
    )
]

empty_mask = df["nlp_text"].str.strip().eq("")

empty_count = int(empty_mask.sum())

df = df.loc[~empty_mask].copy()

# Hash normalized text to detect duplicates.

df["text_hash"] = df["nlp_text"].apply(
    lambda text: hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()
)

# Remove all copies of identical texts that have
# conflicting sentiment labels.

label_counts = (
    df.groupby("text_hash")["sentiment"]
    .transform("nunique")
)

conflict_mask = label_counts > 1

conflicting_count = int(conflict_mask.sum())

df = df.loc[~conflict_mask].copy()

duplicate_count = int(
    df.duplicated("text_hash").sum()
)

df = (
    df.drop_duplicates("text_hash")
    .reset_index(drop=True)
)

print("Empty normalized reviews:", empty_count)

print(
    "Conflicting-label reviews removed:",
    conflicting_count
)

print(
    "Duplicate normalized reviews removed:",
    duplicate_count
)

print("Final NLP dataset:", df.shape)

print("\nSample normalized reviews:")

for text in df["nlp_text"].head(3):

    print(text[:250])
    print("-" * 60)


# =====================================================
# 4. LABEL ENCODING
# =====================================================

print("\nEncoding sentiment labels...")

df["label"] = df["sentiment"].map(
    LABEL_MAPPING
)

if df["label"].isna().any():

    raise ValueError("Unknown sentiment labels found.")

df["label"] = df["label"].astype(int)

print("\nLabel mapping:", LABEL_MAPPING)

print(df["label"].value_counts().sort_index())


# =====================================================
# 5. PRODUCT-INDEPENDENT SPLITTING
# =====================================================

print("\nCreating product-independent dataset splits...")

# First split: 70% train and 30% temporary.
# Products are kept together using parent_asin.

splitter = GroupShuffleSplit(
    n_splits=1,
    train_size=config["train_size"],
    random_state=SEED
)

train_idx, temp_idx = next(
    splitter.split(
        df,
        df["label"],
        groups=df["parent_asin"]
    )
)

train_df = df.iloc[train_idx].copy()

temp_df = df.iloc[temp_idx].copy()

# Second split: divide temporary data into
# validation and testing sets.

validation_fraction = (
    config["validation_size"]
    / (
        config["validation_size"]
        + config["test_size"]
    )
)

second_splitter = GroupShuffleSplit(
    n_splits=1,
    train_size=validation_fraction,
    random_state=SEED
)

val_idx, test_idx = next(
    second_splitter.split(
        temp_df,
        temp_df["label"],
        groups=temp_df["parent_asin"]
    )
)

val_df = temp_df.iloc[val_idx].copy()

test_df = temp_df.iloc[test_idx].copy()

train_df.reset_index(drop=True, inplace=True)

val_df.reset_index(drop=True, inplace=True)

test_df.reset_index(drop=True, inplace=True)

splits = {
    "train": train_df,
    "validation": val_df,
    "test": test_df
}

split_summary = {}

for name, subset in splits.items():

    split_summary[name] = {
        "reviews": len(subset),
        "percentage": round(
            len(subset) / len(df) * 100,
            2
        ),
        "unique_products": int(
            subset["parent_asin"].nunique()
        ),
        "sentiment_distribution": {
            str(key): int(value)
            for key, value in
            subset["sentiment"].value_counts().items()
        }
    }

    print(f"\n{name.upper()} DATASET")

    print(json.dumps(
        split_summary[name],
        indent=4
    ))


# =====================================================
# 6. DATA LEAKAGE VERIFICATION
# =====================================================

print("\nChecking for data leakage...")

train_products = set(train_df["parent_asin"])
val_products = set(val_df["parent_asin"])
test_products = set(test_df["parent_asin"])

train_hashes = set(train_df["text_hash"])
val_hashes = set(val_df["text_hash"])
test_hashes = set(test_df["text_hash"])

train_ids = set(train_df["review_id"])
val_ids = set(val_df["review_id"])
test_ids = set(test_df["review_id"])

leakage_checks = {
    "train_validation_product_overlap": len(
        train_products & val_products
    ),
    "train_test_product_overlap": len(
        train_products & test_products
    ),
    "validation_test_product_overlap": len(
        val_products & test_products
    ),
    "train_validation_text_overlap": len(
        train_hashes & val_hashes
    ),
    "train_test_text_overlap": len(
        train_hashes & test_hashes
    ),
    "validation_test_text_overlap": len(
        val_hashes & test_hashes
    ),
    "train_validation_id_overlap": len(
        train_ids & val_ids
    ),
    "train_test_id_overlap": len(
        train_ids & test_ids
    ),
    "validation_test_id_overlap": len(
        val_ids & test_ids
    )
}

for name, value in leakage_checks.items():

    print(f"{name}: {value}")

if any(leakage_checks.values()):

    raise ValueError("Data leakage detected.")

assert sum(
    len(subset)
    for subset in splits.values()
) == len(df)

for name, subset in splits.items():

    assert subset["label"].nunique() == 3, (
        f"Missing sentiment class in {name}"
    )

print("DATA LEAKAGE VERIFICATION PASSED")


# =====================================================
# 7. TF-IDF FEATURE EXTRACTION
# =====================================================

print("\nInitializing TF-IDF vectorizer...")

vectorizer = TfidfVectorizer(
    max_features=config["max_features"],
    ngram_range=tuple(config["ngram_range"]),
    min_df=config["min_df"],
    max_df=config["max_df"],
    sublinear_tf=config["sublinear_tf"],
    lowercase=False,
    stop_words=None,
    token_pattern=r"(?u)\b\w+\b",
    norm="l2",
    dtype=np.float32
)

# Fit ONLY on training reviews.

print("Fitting TF-IDF on training data...")

X_train = vectorizer.fit_transform(
    train_df["nlp_text"]
)

# Transform validation and testing data
# without learning new vocabulary.

print("Transforming validation data...")

X_val = vectorizer.transform(
    val_df["nlp_text"]
)

print("Transforming testing data...")

X_test = vectorizer.transform(
    test_df["nlp_text"]
)

y_train = train_df["label"].to_numpy(
    dtype=np.int64
)

y_val = val_df["label"].to_numpy(
    dtype=np.int64
)

y_test = test_df["label"].to_numpy(
    dtype=np.int64
)

print("\nTraining features:", X_train.shape)
print("Validation features:", X_val.shape)
print("Testing features:", X_test.shape)

print(
    "Vocabulary size:",
    len(vectorizer.vocabulary_)
)


# =====================================================
# 8. FEATURE MATRIX ANALYSIS
# =====================================================

def matrix_statistics(matrix):

    rows, columns = matrix.shape

    total_elements = rows * columns

    density = (
        matrix.nnz / total_elements
        if total_elements
        else 0
    )

    return {
        "rows": int(rows),
        "columns": int(columns),
        "nonzero_elements": int(matrix.nnz),
        "density_percentage": round(
            density * 100,
            4
        ),
        "sparsity_percentage": round(
            (1 - density) * 100,
            4
        ),
        "zero_feature_rows": int(
            (matrix.getnnz(axis=1) == 0).sum()
        )
    }


feature_statistics = {
    "train": matrix_statistics(X_train),
    "validation": matrix_statistics(X_val),
    "test": matrix_statistics(X_test)
}

print("\nFeature matrix statistics:")

print(json.dumps(
    feature_statistics,
    indent=4
))


# =====================================================
# 9. SAVE DATASET SPLITS
# =====================================================

print("\nSaving dataset splits...")

export_columns = [
    "review_id",
    "parent_asin",
    "category",
    "sentiment",
    "label",
    "nlp_text",
    "text_hash"
]

for name, subset in splits.items():

    path = OUTPUT_DIR / f"{name}_dataset.csv"

    subset[export_columns].to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    print("Saved:", path.name)


# =====================================================
# 10. SAVE SPARSE FEATURE MATRICES
# =====================================================

print("\nSaving TF-IDF feature matrices...")

save_npz(
    OUTPUT_DIR / "X_train.npz",
    X_train
)

save_npz(
    OUTPUT_DIR / "X_validation.npz",
    X_val
)

save_npz(
    OUTPUT_DIR / "X_test.npz",
    X_test
)

np.save(
    OUTPUT_DIR / "y_train.npy",
    y_train
)

np.save(
    OUTPUT_DIR / "y_validation.npy",
    y_val
)

np.save(
    OUTPUT_DIR / "y_test.npy",
    y_test
)


# =====================================================
# 11. SAVE VECTORIZER AND LABEL MAPPING
# =====================================================

vectorizer_path = (
    MODELS_DIR / "tfidf_vectorizer.joblib"
)

joblib.dump(
    vectorizer,
    vectorizer_path,
    compress=3
)

with open(
    MODELS_DIR / "label_mapping.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        LABEL_MAPPING,
        file,
        indent=4
    )

feature_names = pd.DataFrame({
    "feature": vectorizer.get_feature_names_out(),
    "idf": vectorizer.idf_
})

feature_names.to_csv(
    OUTPUT_DIR / "tfidf_vocabulary.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nSaved TF-IDF vectorizer.")

print("Saved sentiment label mapping.")

print("Saved vocabulary.")


# =====================================================
# 12. FINAL PREPROCESSING REPORT
# =====================================================

summary = {
    "original_cleaned_reviews": original_count,
    "final_nlp_reviews": len(df),
    "empty_reviews_removed": empty_count,
    "conflicting_label_reviews_removed": (
        conflicting_count
    ),
    "duplicate_reviews_removed": duplicate_count,
    "split_method": "GroupShuffleSplit",
    "group_column": "parent_asin",
    "random_seed": SEED,
    "label_mapping": LABEL_MAPPING,
    "dataset_splits": split_summary,
    "leakage_checks": leakage_checks,
    "vectorizer": "TF-IDF",
    "vectorizer_fit_dataset": "Training only",
    "vocabulary_size": len(
        vectorizer.vocabulary_
    ),
    "ngram_range": config["ngram_range"],
    "feature_statistics": feature_statistics,
    "preprocessing_status": "COMPLETED",
    "duration_minutes": round(
        (time.time() - start) / 60,
        2
    )
}

with open(
    REPORT_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )

print("\n" + "=" * 70)
print("FINAL NLP PREPROCESSING SUMMARY")
print("=" * 70)

print(json.dumps(summary, indent=4))

print("\nNLP PREPROCESSING COMPLETED")

print("=" * 70)
