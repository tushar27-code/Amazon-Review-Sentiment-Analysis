
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from scipy.sparse import load_npz

from sklearn.preprocessing import label_binarize

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    log_loss
)

from sklearn.calibration import calibration_curve


# =====================================================
# 1. CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data/processed/nlp"

MODELS_DIR = BASE_DIR / "models"

REPORTS_DIR = BASE_DIR / "reports"

FIGURES_DIR = REPORTS_DIR / "figures/model_evaluation"

TABLES_DIR = REPORTS_DIR / "evaluation_tables"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

TABLES_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["Negative", "Neutral", "Positive"]

LABELS = [0, 1, 2]

MAPPING = dict(zip(LABELS, CLASS_NAMES))

start_time = time.time()

sns.set_theme(style="whitegrid")

print("=" * 70)
print("FINAL SENTIMENT MODEL EVALUATION")
print("=" * 70)


# =====================================================
# 2. LOAD SAVED MODEL AND TEST DATA
# =====================================================

model = joblib.load(
    MODELS_DIR / "best_sentiment_model.joblib"
)

vectorizer = joblib.load(
    MODELS_DIR / "tfidf_vectorizer.joblib"
)

with open(
    REPORTS_DIR / "model_training_summary.json",
    encoding="utf-8"
) as file:

    training_summary = json.load(file)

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

assert len(test_df) == len(y_test)
assert X_test.shape[0] == len(y_test)

assert X_test.shape[1] == len(
    vectorizer.vocabulary_
)

assert np.array_equal(
    test_df["label"].to_numpy(),
    y_test
)

assert np.array_equal(
    model.classes_,
    LABELS
)

print("\nModel:", training_summary["best_model"])

print("Test feature shape:", X_test.shape)

print("Test labels:", y_test.shape)

print("Test dataset:", test_df.shape)

print("Dataset verification passed.")


# =====================================================
# 3. GENERATE TEST PREDICTIONS
# =====================================================

prediction_start = time.perf_counter()

predictions = model.predict(X_test)

prediction_seconds = (
    time.perf_counter() - prediction_start
)

probabilities = model.predict_proba(X_test)

assert probabilities.shape == (len(y_test), 3)

assert np.allclose(
    probabilities.sum(axis=1),
    1.0
)

confidence = probabilities.max(axis=1)

correct = predictions == y_test

y_binary = label_binarize(
    y_test,
    classes=LABELS
)

print("\nTest predictions generated successfully.")


# =====================================================
# 4. FINAL PERFORMANCE METRICS
# =====================================================

metrics = {
    "accuracy": float(
        accuracy_score(y_test, predictions)
    ),
    "balanced_accuracy": float(
        balanced_accuracy_score(
            y_test, predictions
        )
    ),
    "macro_precision": float(
        precision_score(
            y_test,
            predictions,
            labels=LABELS,
            average="macro",
            zero_division=0
        )
    ),
    "macro_recall": float(
        recall_score(
            y_test,
            predictions,
            labels=LABELS,
            average="macro",
            zero_division=0
        )
    ),
    "macro_f1": float(
        f1_score(
            y_test,
            predictions,
            labels=LABELS,
            average="macro",
            zero_division=0
        )
    ),
    "weighted_f1": float(
        f1_score(
            y_test,
            predictions,
            labels=LABELS,
            average="weighted",
            zero_division=0
        )
    ),
    "macro_roc_auc": float(
        roc_auc_score(
            y_test,
            probabilities,
            multi_class="ovr",
            average="macro",
            labels=LABELS
        )
    ),
    "macro_average_precision": float(
        average_precision_score(
            y_binary,
            probabilities,
            average="macro"
        )
    ),
    "log_loss": float(
        log_loss(
            y_test,
            probabilities,
            labels=LABELS
        )
    )
}

print("\nFINAL TEST PERFORMANCE")
print("-" * 70)

for name, value in metrics.items():

    print(f"{name:25s}: {value:.4f}")


# =====================================================
# 5. CLASSIFICATION REPORT
# =====================================================

report = classification_report(
    y_test,
    predictions,
    labels=LABELS,
    target_names=CLASS_NAMES,
    zero_division=0,
    output_dict=True
)

report_df = pd.DataFrame(report).transpose()

report_df.to_csv(
    TABLES_DIR / "test_classification_report.csv"
)

print("\nTEST CLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        predictions,
        labels=LABELS,
        target_names=CLASS_NAMES,
        zero_division=0
    )
)


# =====================================================
# 6. CONFUSION MATRIX
# =====================================================

cm = confusion_matrix(
    y_test,
    predictions,
    labels=LABELS
)

cm_df = pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
)

cm_df.to_csv(
    TABLES_DIR / "test_confusion_matrix.csv"
)

print("\nTEST CONFUSION MATRIX")
print(cm_df)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES
)

plt.title("Independent Test Confusion Matrix")

plt.xlabel("Predicted Sentiment")
plt.ylabel("Actual Sentiment")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "01_test_confusion_matrix.png",
    dpi=150
)

plt.close()


# =====================================================
# 7. NORMALIZED CONFUSION MATRIX
# =====================================================

normalized_cm = confusion_matrix(
    y_test,
    predictions,
    labels=LABELS,
    normalize="true"
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    normalized_cm,
    annot=True,
    fmt=".1%",
    cmap="Blues",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES
)

plt.title("Normalized Test Confusion Matrix")

plt.xlabel("Predicted Sentiment")
plt.ylabel("Actual Sentiment")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "02_normalized_confusion_matrix.png",
    dpi=150
)

plt.close()


# =====================================================
# 8. ROC-AUC ANALYSIS
# =====================================================

roc_results = []

plt.figure(figsize=(9, 7))

for index, name in enumerate(CLASS_NAMES):

    fpr, tpr, _ = roc_curve(
        y_binary[:, index],
        probabilities[:, index]
    )

    auc_score = roc_auc_score(
        y_binary[:, index],
        probabilities[:, index]
    )

    roc_results.append({
        "sentiment": name,
        "roc_auc": float(auc_score)
    })

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"{name} (AUC={auc_score:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray"
)

plt.title("Multiclass ROC Curves")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.legend(loc="lower right")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "03_roc_curves.png",
    dpi=150
)

plt.close()

pd.DataFrame(roc_results).to_csv(
    TABLES_DIR / "roc_auc_by_class.csv",
    index=False
)

print("\nCLASS-WISE ROC-AUC")

print(pd.DataFrame(roc_results))


# =====================================================
# 9. PRECISION-RECALL ANALYSIS
# =====================================================

pr_results = []

plt.figure(figsize=(9, 7))

for index, name in enumerate(CLASS_NAMES):

    precision, recall, _ = precision_recall_curve(
        y_binary[:, index],
        probabilities[:, index]
    )

    ap = average_precision_score(
        y_binary[:, index],
        probabilities[:, index]
    )

    pr_results.append({
        "sentiment": name,
        "average_precision": float(ap)
    })

    plt.plot(
        recall,
        precision,
        linewidth=2,
        label=f"{name} (AP={ap:.3f})"
    )

plt.title("Multiclass Precision-Recall Curves")

plt.xlabel("Recall")
plt.ylabel("Precision")

plt.legend()

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "04_precision_recall_curves.png",
    dpi=150
)

plt.close()

pd.DataFrame(pr_results).to_csv(
    TABLES_DIR / "average_precision_by_class.csv",
    index=False
)


# =====================================================
# 10. CLASS-WISE PERFORMANCE
# =====================================================

class_metrics = report_df.loc[
    CLASS_NAMES,
    ["precision", "recall", "f1-score"]
]

ax = class_metrics.plot(
    kind="bar",
    figsize=(10, 6)
)

ax.set_title("Test Class-wise Performance")

ax.set_ylabel("Score")

ax.set_ylim(0, 1.1)

plt.xticks(rotation=0)

for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%.3f",
        fontsize=9
    )

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "05_classwise_test_performance.png",
    dpi=150
)

plt.close()


# =====================================================
# 11. SAVE DETAILED TEST PREDICTIONS
# =====================================================

test_df["actual_sentiment"] = [
    MAPPING[int(value)]
    for value in y_test
]

test_df["predicted_label"] = predictions

test_df["predicted_sentiment"] = [
    MAPPING[int(value)]
    for value in predictions
]

test_df["negative_probability"] = probabilities[:, 0]

test_df["neutral_probability"] = probabilities[:, 1]

test_df["positive_probability"] = probabilities[:, 2]

test_df["prediction_confidence"] = confidence

test_df["correct_prediction"] = correct

test_df.to_csv(
    TABLES_DIR / "test_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================================
# 12. MISCLASSIFICATION ANALYSIS
# =====================================================

errors = test_df[
    ~test_df["correct_prediction"]
].copy()

errors = errors.sort_values(
    "prediction_confidence",
    ascending=False
)

errors.to_csv(
    TABLES_DIR / "misclassified_reviews.csv",
    index=False,
    encoding="utf-8-sig"
)

error_patterns = (
    errors.groupby(
        [
            "actual_sentiment",
            "predicted_sentiment"
        ]
    )
    .size()
    .reset_index(name="error_count")
    .sort_values(
        "error_count",
        ascending=False
    )
)

error_patterns.to_csv(
    TABLES_DIR / "misclassification_patterns.csv",
    index=False
)

print("\nMISCLASSIFICATION ANALYSIS")

print("Correct predictions:", int(correct.sum()))

print("Incorrect predictions:", len(errors))

print(error_patterns.to_string(index=False))

error_patterns["error_type"] = (
    error_patterns["actual_sentiment"]
    + " -> "
    + error_patterns["predicted_sentiment"]
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=error_patterns,
    x="error_count",
    y="error_type"
)

plt.title("Most Common Classification Errors")

plt.xlabel("Number of Errors")
plt.ylabel("Actual to Predicted Sentiment")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "06_misclassification_patterns.png",
    dpi=150
)

plt.close()


# =====================================================
# 13. CATEGORY-WISE PERFORMANCE
# =====================================================

category_results = []

for category, group in test_df.groupby("category"):

    actual = group["label"]

    predicted = group["predicted_label"]

    category_results.append({
        "category": category,
        "reviews": len(group),
        "accuracy": accuracy_score(
            actual,
            predicted
        ),
        "macro_f1": f1_score(
            actual,
            predicted,
            labels=LABELS,
            average="macro",
            zero_division=0
        )
    })

category_df = pd.DataFrame(
    category_results
).sort_values(
    "macro_f1",
    ascending=False
)

category_df.to_csv(
    TABLES_DIR / "category_model_performance.csv",
    index=False
)

print("\nCATEGORY-WISE PERFORMANCE")

print(category_df.round(4).to_string(index=False))

ax = category_df.set_index("category")[
    ["accuracy", "macro_f1"]
].plot(
    kind="bar",
    figsize=(12, 6)
)

ax.set_title("Model Performance Across Product Categories")

ax.set_ylabel("Score")

ax.set_ylim(0, 1.1)

plt.xticks(rotation=20, ha="right")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "07_category_model_performance.png",
    dpi=150
)

plt.close()


# =====================================================
# 14. PREDICTION CONFIDENCE ANALYSIS
# =====================================================

test_df["confidence_group"] = pd.cut(
    confidence,
    bins=[0, 0.50, 0.70, 0.85, 1.0],
    labels=[
        "Below 50%",
        "50-70%",
        "70-85%",
        "85-100%"
    ],
    include_lowest=True
)

confidence_df = (
    test_df.groupby(
        "confidence_group",
        observed=False
    )
    .agg(
        reviews=("correct_prediction", "size"),
        actual_accuracy=("correct_prediction", "mean"),
        average_confidence=(
            "prediction_confidence",
            "mean"
        )
    )
    .reset_index()
)

confidence_df.to_csv(
    TABLES_DIR / "confidence_analysis.csv",
    index=False
)

print("\nCONFIDENCE ANALYSIS")

print(confidence_df.round(4).to_string(index=False))

plt.figure(figsize=(10, 6))

sns.histplot(
    data=test_df,
    x="prediction_confidence",
    hue="correct_prediction",
    bins=25,
    element="step",
    stat="count",
    common_norm=False
)

plt.title("Prediction Confidence: Correct vs Incorrect")

plt.xlabel("Maximum Predicted Probability")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "08_confidence_distribution.png",
    dpi=150
)

plt.close()


# =====================================================
# 15. PROBABILITY CALIBRATION ASSESSMENT
# =====================================================

plt.figure(figsize=(9, 7))

for index, name in enumerate(CLASS_NAMES):

    observed, predicted = calibration_curve(
        y_binary[:, index],
        probabilities[:, index],
        n_bins=10,
        strategy="quantile"
    )

    plt.plot(
        predicted,
        observed,
        marker="o",
        label=name
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Perfect calibration"
)

plt.title("Probability Calibration Curves")

plt.xlabel("Mean Predicted Probability")

plt.ylabel("Observed Positive Fraction")

plt.legend()

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "09_calibration_curves.png",
    dpi=150
)

plt.close()

multiclass_brier = float(
    np.mean(
        np.sum(
            (probabilities - y_binary) ** 2,
            axis=1
        )
    )
)

# Top-label Expected Calibration Error

ece = 0.0

bin_edges = np.linspace(0, 1, 11)

for index in range(10):

    lower = bin_edges[index]

    upper = bin_edges[index + 1]

    if index == 9:

        mask = (
            (confidence >= lower)
            & (confidence <= upper)
        )

    else:

        mask = (
            (confidence >= lower)
            & (confidence < upper)
        )

    if mask.any():

        bin_accuracy = correct[mask].mean()

        bin_confidence = confidence[mask].mean()

        ece += (
            mask.mean()
            * abs(bin_accuracy - bin_confidence)
        )

print("\nCALIBRATION ASSESSMENT")

print("Multiclass Brier score:", round(multiclass_brier, 4))

print("Expected calibration error:", round(ece, 4))

print("Mean prediction confidence:", round(confidence.mean(), 4))


# =====================================================
# 16. MODEL EXPLAINABILITY
# =====================================================

feature_names = np.asarray(
    vectorizer.get_feature_names_out()
)

keyword_records = []

for index, name in enumerate(CLASS_NAMES):

    coefficients = model.coef_[index]

    top_indices = np.argsort(
        coefficients
    )[-20:][::-1]

    bottom_indices = np.argsort(
        coefficients
    )[:20]

    for rank, feature_index in enumerate(
        top_indices,
        start=1
    ):

        keyword_records.append({
            "sentiment": name,
            "rank": rank,
            "keyword": feature_names[feature_index],
            "coefficient": float(
                coefficients[feature_index]
            ),
            "direction": "supports_class"
        })

    for rank, feature_index in enumerate(
        bottom_indices,
        start=1
    ):

        keyword_records.append({
            "sentiment": name,
            "rank": rank,
            "keyword": feature_names[feature_index],
            "coefficient": float(
                coefficients[feature_index]
            ),
            "direction": "opposes_class"
        })

    top_features = pd.DataFrame({
        "keyword": feature_names[top_indices],
        "coefficient": coefficients[top_indices]
    })

    print(f"\nTOP KEYWORDS: {name.upper()}")

    print(
        top_features.head(10)
        .round(4)
        .to_string(index=False)
    )

    plt.figure(figsize=(10, 8))

    sns.barplot(
        data=top_features,
        x="coefficient",
        y="keyword"
    )

    plt.title(
        f"Important Model Features - {name}"
    )

    plt.xlabel("Logistic Regression Coefficient")

    plt.ylabel("Word or Phrase")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR
        / f"10_{name.lower()}_important_features.png",
        dpi=150
    )

    plt.close()

keyword_df = pd.DataFrame(keyword_records)

keyword_df.to_csv(
    TABLES_DIR / "model_important_keywords.csv",
    index=False
)


# =====================================================
# 17. TRAINING, VALIDATION AND TEST COMPARISON
# =====================================================

comparison_df = pd.DataFrame({
    "dataset": [
        "Training",
        "Validation",
        "Testing"
    ],
    "accuracy": [
        training_summary["training_accuracy"],
        training_summary["validation_accuracy"],
        metrics["accuracy"]
    ],
    "macro_f1": [
        training_summary["training_macro_f1"],
        training_summary["validation_macro_f1"],
        metrics["macro_f1"]
    ]
})

comparison_df.to_csv(
    TABLES_DIR / "dataset_performance_comparison.csv",
    index=False
)

print("\nTRAINING VS VALIDATION VS TESTING")

print(comparison_df.round(4).to_string(index=False))

ax = comparison_df.set_index("dataset").plot(
    kind="bar",
    figsize=(10, 6)
)

ax.set_title("Model Generalization Performance")

ax.set_ylabel("Score")

ax.set_ylim(0, 1.1)

plt.xticks(rotation=0)

for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%.3f",
        fontsize=9
    )

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "11_dataset_performance_comparison.png",
    dpi=150
)

plt.close()


# =====================================================
# 18. FINAL EVALUATION SUMMARY
# =====================================================

summary = {
    "evaluation_status": "COMPLETED",
    "model": training_summary["best_model"],
    "test_reviews": int(len(y_test)),
    "test_unique_products": int(
        test_df["parent_asin"].nunique()
    ),
    "tfidf_features": int(X_test.shape[1]),
    "correct_predictions": int(correct.sum()),
    "incorrect_predictions": int((~correct).sum()),
    "test_metrics": metrics,
    "classwise_metrics": {
        name: report[name]
        for name in CLASS_NAMES
    },
    "validation_accuracy": (
        training_summary["validation_accuracy"]
    ),
    "validation_macro_f1": (
        training_summary["validation_macro_f1"]
    ),
    "training_test_accuracy_gap": float(
        training_summary["training_accuracy"]
        - metrics["accuracy"]
    ),
    "validation_test_macro_f1_gap": float(
        training_summary["validation_macro_f1"]
        - metrics["macro_f1"]
    ),
    "average_prediction_confidence": float(
        confidence.mean()
    ),
    "multiclass_brier_score": multiclass_brier,
    "expected_calibration_error": float(ece),
    "prediction_seconds": prediction_seconds,
    "model_retrained_on_test": False,
    "probabilities_recalibrated": False,
    "generated_figures": len(
        list(FIGURES_DIR.glob("*.png"))
    ),
    "generated_tables": len(
        list(TABLES_DIR.glob("*.csv"))
    ),
    "duration_minutes": round(
        (time.time() - start_time) / 60,
        2
    ),
    "limitations": [
        "Rating-derived sentiment labels",
        "Historical quota-based dataset",
        "Neutral sentiment ambiguity",
        "Probabilities not independently calibrated",
        "Feature coefficients are associations, not causes"
    ]
}

with open(
    REPORTS_DIR / "final_evaluation_summary.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(summary, file, indent=4)

print("\n" + "=" * 70)

print("FINAL MODEL EVALUATION SUMMARY")

print("=" * 70)

print(json.dumps(summary, indent=4))

print("\nFigures:", FIGURES_DIR)

print("Tables:", TABLES_DIR)

print("\nFINAL MODEL EVALUATION COMPLETED")

print("=" * 70)
