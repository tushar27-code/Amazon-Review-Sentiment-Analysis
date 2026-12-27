
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import load_npz

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score
)


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data/processed/nlp"

MODELS_DIR = BASE_DIR / "models"

REPORTS_DIR = BASE_DIR / "reports"

TABLES_DIR = REPORTS_DIR / "evaluation_tables"

FIGURES_DIR = REPORTS_DIR / "figures/model_evaluation"

print("=" * 70)

print("FINAL MODEL EVALUATION VERIFICATION")

print("=" * 70)


# =====================================================
# LOAD GENERATED ARTIFACTS
# =====================================================

with open(
    REPORTS_DIR / "final_evaluation_summary.json",
    encoding="utf-8"
) as file:

    summary = json.load(file)

model = joblib.load(
    MODELS_DIR / "best_sentiment_model.joblib"
)

X_test = load_npz(
    DATA_DIR / "X_test.npz"
)

y_test = np.load(
    DATA_DIR / "y_test.npy",
    allow_pickle=False
)

test_df = pd.read_csv(
    DATA_DIR / "test_dataset.csv",
    keep_default_na=False
)

train_df = pd.read_csv(
    DATA_DIR / "train_dataset.csv",
    keep_default_na=False
)

validation_df = pd.read_csv(
    DATA_DIR / "validation_dataset.csv",
    keep_default_na=False
)

saved_predictions = pd.read_csv(
    TABLES_DIR / "test_predictions.csv"
)

errors = pd.read_csv(
    TABLES_DIR / "misclassified_reviews.csv"
)

cm = pd.read_csv(
    TABLES_DIR / "test_confusion_matrix.csv",
    index_col=0
)

category_df = pd.read_csv(
    TABLES_DIR / "category_model_performance.csv"
)

keywords = pd.read_csv(
    TABLES_DIR / "model_important_keywords.csv"
)

predictions = model.predict(X_test)

probabilities = model.predict_proba(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)

macro_f1 = f1_score(
    y_test,
    predictions,
    labels=[0, 1, 2],
    average="macro",
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    probabilities,
    labels=[0, 1, 2],
    multi_class="ovr",
    average="macro"
)

train_products = set(train_df["parent_asin"])

validation_products = set(
    validation_df["parent_asin"]
)

test_products = set(test_df["parent_asin"])

metrics = summary["test_metrics"]


# =====================================================
# VERIFICATION CHECKS
# =====================================================

checks = {
    "Evaluation completed": (
        summary["evaluation_status"]
        == "COMPLETED"
    ),
    "Correct test dataset size": (
        len(y_test)
        == len(test_df)
        == summary["test_reviews"]
        == 2991
    ),
    "Test feature dimensions correct": (
        X_test.shape
        == (len(y_test), 30000)
    ),
    "Test labels aligned": np.array_equal(
        test_df["label"].to_numpy(),
        y_test
    ),
    "No training-test product overlap": (
        len(train_products & test_products) == 0
    ),
    "No validation-test product overlap": (
        len(validation_products & test_products) == 0
    ),
    "Prediction count correct": (
        len(predictions) == len(y_test)
    ),
    "Prediction probabilities valid": (
        np.isfinite(probabilities).all()
        and (probabilities >= 0).all()
        and (probabilities <= 1).all()
    ),
    "Probability rows sum to one": np.allclose(
        probabilities.sum(axis=1),
        1.0
    ),
    "Saved accuracy reproducible": np.isclose(
        accuracy,
        metrics["accuracy"]
    ),
    "Saved macro F1 reproducible": np.isclose(
        macro_f1,
        metrics["macro_f1"]
    ),
    "Saved ROC-AUC reproducible": np.isclose(
        roc_auc,
        metrics["macro_roc_auc"]
    ),
    "Saved predictions reproducible": np.array_equal(
        predictions,
        saved_predictions["predicted_label"].to_numpy()
    ),
    "Confusion matrix reconciled": (
        cm.to_numpy().sum() == len(y_test)
        and np.trace(cm.to_numpy())
        == summary["correct_predictions"]
    ),
    "Misclassification count correct": (
        len(errors)
        == summary["incorrect_predictions"]
    ),
    "Correct and incorrect counts reconciled": (
        summary["correct_predictions"]
        + summary["incorrect_predictions"]
        == len(y_test)
    ),
    "All five categories evaluated": (
        len(category_df) == 5
        and category_df["reviews"].sum()
        == len(y_test)
    ),
    "Model explainability generated": (
        len(keywords) == 120
        and keywords["sentiment"].nunique() == 3
    ),
    "All evaluation figures generated": (
        len(list(FIGURES_DIR.glob("*.png"))) == 13
    ),
    "All evaluation tables generated": (
        len(list(TABLES_DIR.glob("*.csv"))) == 11
    ),
    "Calibration error valid": (
        0 <= summary["expected_calibration_error"] <= 1
    ),
    "Model not retrained on test": (
        summary["model_retrained_on_test"] is False
    )
}

checks = {
    name: bool(value)
    for name, value in checks.items()
}

print("\nVERIFICATION CHECKS")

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

verification = {
    "model": summary["model"],
    "test_reviews": len(y_test),
    "test_accuracy": float(accuracy),
    "test_macro_f1": float(macro_f1),
    "test_macro_roc_auc": float(roc_auc),
    "checks_passed": passed,
    "total_checks": len(checks),
    "verification_status": status,
    "checks": checks
}

with open(
    REPORTS_DIR / "final_evaluation_verification.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        verification,
        file,
        indent=4
    )

print("\n" + "=" * 70)

print("FINAL EVALUATION VERIFICATION")

print("=" * 70)

print("Model:", summary["model"])

print(f"Test accuracy: {accuracy:.4f}")

print(f"Test macro F1: {macro_f1:.4f}")

print(f"Test ROC-AUC: {roc_auc:.4f}")

print(f"Checks passed: {passed}/{len(checks)}")

print("FINAL STATUS:", status)

if status != "PASSED":

    raise SystemExit(1)
