
import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from scipy.sparse import load_npz

from sklearn.metrics import (
    accuracy_score,
    f1_score
)

from text_preprocessing import prepare_review


BASE_DIR = Path(__file__).resolve().parent.parent

MODELS_DIR = BASE_DIR / "models"

DATA_DIR = BASE_DIR / "data/processed/nlp"

REPORTS_DIR = BASE_DIR / "reports"

FIGURES_DIR = REPORTS_DIR / "figures/model_training"

print("=" * 70)
print("TRAINED MODEL VERIFICATION")
print("=" * 70)

with open(
    REPORTS_DIR / "model_training_summary.json",
    encoding="utf-8"
) as file:

    summary = json.load(file)

model = joblib.load(
    MODELS_DIR / "best_sentiment_model.joblib"
)

vectorizer = joblib.load(
    MODELS_DIR / "tfidf_vectorizer.joblib"
)

X_val = load_npz(
    DATA_DIR / "X_validation.npz"
)

y_val = np.load(
    DATA_DIR / "y_validation.npy",
    allow_pickle=False
)

comparison = pd.read_csv(
    REPORTS_DIR / "model_comparison.csv"
)

experiments = pd.read_csv(
    REPORTS_DIR / "all_model_experiments.csv"
)

predictions = model.predict(X_val)

accuracy = accuracy_score(
    y_val,
    predictions
)

macro_f1 = f1_score(
    y_val,
    predictions,
    labels=[0, 1, 2],
    average="macro",
    zero_division=0
)

print("\nBest model:", summary["best_model"])

print("Validation accuracy:", round(accuracy, 4))

print("Validation macro F1:", round(macro_f1, 4))

expected_model_files = [
    "dummy_classifier.joblib",
    "multinomial_nb.joblib",
    "complement_nb.joblib",
    "logistic_regression.joblib",
    "linear_svm.joblib",
    "best_sentiment_model.joblib",
    "tfidf_vectorizer.joblib",
    "label_mapping.json"
]

eligible = comparison[
    comparison["model"] != "Dummy Classifier"
]

expected_winner = eligible.sort_values(
    "macro_f1",
    ascending=False
).iloc[0]["model"]

saved_predictions = pd.read_csv(
    REPORTS_DIR / "validation_predictions.csv"
)

checks = {
    "Training completed": (
        summary["training_status"]
        == "COMPLETED"
    ),
    "All model files available": all(
        (MODELS_DIR / name).exists()
        for name in expected_model_files
    ),
    "Five model families trained": (
        len(comparison) == 5
    ),
    "All 23 experiments completed": (
        len(experiments) == 23
    ),
    "Best model selected correctly": (
        summary["best_model"]
        == expected_winner
    ),
    "Correct feature dimensions": (
        model.n_features_in_
        == X_val.shape[1]
        == len(vectorizer.vocabulary_)
    ),
    "Correct sentiment classes": (
        set(model.classes_.tolist())
        == {0, 1, 2}
    ),
    "Prediction count correct": (
        len(predictions) == len(y_val)
    ),
    "Predicted labels valid": (
        set(predictions.tolist())
        .issubset({0, 1, 2})
    ),
    "Saved accuracy reproducible": (
        np.isclose(
            accuracy,
            summary["validation_accuracy"]
        )
    ),
    "Saved macro F1 reproducible": (
        np.isclose(
            macro_f1,
            summary["validation_macro_f1"]
        )
    ),
    "Outperforms dummy baseline": (
        macro_f1 > summary["baseline_macro_f1"]
    ),
    "Test dataset remains reserved": (
        summary["test_dataset_used"] is False
    ),
    "All five visualizations generated": (
        len(list(FIGURES_DIR.glob("*.png"))) == 5
    ),
    "Saved predictions reproducible": (
        np.array_equal(
            predictions,
            saved_predictions[
                "predicted_label"
            ].to_numpy()
        )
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


# =====================================================
# SAMPLE REVIEW PREDICTIONS
# =====================================================

print("\nSAMPLE SENTIMENT PREDICTIONS")
print("-" * 70)

examples = [
    (
        "Excellent product",
        "Amazing quality and great value for money."
    ),
    (
        "Very disappointed",
        "The product stopped working after two days."
    ),
    (
        "Average product",
        "It works but the quality could be better."
    ),
    (
        "Highly recommended",
        "Exceeded my expectations. I love it."
    ),
    (
        "Waste of money",
        "Terrible quality and completely useless."
    ),
    (
        "Mixed experience",
        "The design is good but performance is average."
    )
]

mapping = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

for title, review in examples:

    text = prepare_review(title, review)

    features = vectorizer.transform([text])

    prediction = model.predict(features)[0]

    print("\nTitle:", title)

    print("Review:", review)

    print("Predicted sentiment:", mapping[prediction])


# =====================================================
# FINAL VERIFICATION REPORT
# =====================================================

passed = sum(checks.values())

status = (
    "PASSED"
    if all(checks.values())
    else "FAILED"
)

verification = {
    "best_model": summary["best_model"],
    "validation_accuracy": float(accuracy),
    "validation_macro_f1": float(macro_f1),
    "checks_passed": passed,
    "total_checks": len(checks),
    "verification_status": status,
    "checks": checks
}

with open(
    REPORTS_DIR / "model_training_verification.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        verification,
        file,
        indent=4
    )

print("\n" + "=" * 70)
print("FINAL MODEL VERIFICATION")
print("=" * 70)

print(
    f"Checks passed: {passed}/{len(checks)}"
)

print("FINAL STATUS:", status)

if status != "PASSED":

    raise SystemExit(1)
