
import json
import time
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn

from scipy.sparse import load_npz

from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import (
    MultinomialNB,
    ComplementNB
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# =====================================================
# 1. CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

with open(
    BASE_DIR / "config/model_config.json",
    encoding="utf-8"
) as file:
    config = json.load(file)

DATA_DIR = BASE_DIR / config["feature_directory"]

MODELS_DIR = BASE_DIR / config["models_directory"]

REPORTS_DIR = BASE_DIR / config["reports_directory"]

FIGURES_DIR = REPORTS_DIR / "figures/model_training"

MODELS_DIR.mkdir(parents=True, exist_ok=True)

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

SEED = config["random_seed"]

CLASS_NAMES = config["class_names"]

LABELS = [0, 1, 2]

start_time = time.time()

print("=" * 70)
print("AMAZON REVIEW SENTIMENT MODEL TRAINING")
print("=" * 70)


# =====================================================
# 2. LOAD TRAINING AND VALIDATION DATA
# =====================================================

print("\nLoading TF-IDF feature matrices...")

X_train = load_npz(DATA_DIR / "X_train.npz")

X_val = load_npz(DATA_DIR / "X_validation.npz")

y_train = np.load(
    DATA_DIR / "y_train.npy",
    allow_pickle=False
)

y_val = np.load(
    DATA_DIR / "y_validation.npy",
    allow_pickle=False
)

print("Training features:", X_train.shape)
print("Validation features:", X_val.shape)

print("Training labels:", y_train.shape)
print("Validation labels:", y_val.shape)

assert X_train.shape[0] == len(y_train)
assert X_val.shape[0] == len(y_val)
assert X_train.shape[1] == X_val.shape[1]

assert set(y_train.tolist()) == set(LABELS)
assert set(y_val.tolist()) == set(LABELS)

print("\nDataset validation passed.")

print("Test dataset reserved for Phase 7.")


# =====================================================
# 3. EVALUATION FUNCTION
# =====================================================

def evaluate_model(y_true, y_pred):

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "macro_precision": float(
            precision_score(
                y_true,
                y_pred,
                labels=LABELS,
                average="macro",
                zero_division=0
            )
        ),
        "macro_recall": float(
            recall_score(
                y_true,
                y_pred,
                labels=LABELS,
                average="macro",
                zero_division=0
            )
        ),
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=LABELS,
                average="macro",
                zero_division=0
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=LABELS,
                average="weighted",
                zero_division=0
            )
        )
    }


# =====================================================
# 4. MODEL TRAINING FUNCTION
# =====================================================

all_results = []

best_models = {}

best_results = {}


def train_candidate(
    model_name,
    model,
    parameters
):

    training_start = time.perf_counter()

    model.fit(X_train, y_train)

    training_seconds = (
        time.perf_counter() - training_start
    )

    prediction_start = time.perf_counter()

    val_predictions = model.predict(X_val)

    prediction_seconds = (
        time.perf_counter() - prediction_start
    )

    train_predictions = model.predict(X_train)

    train_metrics = evaluate_model(
        y_train,
        train_predictions
    )

    val_metrics = evaluate_model(
        y_val,
        val_predictions
    )

    result = {
        "model": model_name,
        "parameters": json.dumps(parameters),
        "training_accuracy": (
            train_metrics["accuracy"]
        ),
        "training_macro_f1": (
            train_metrics["macro_f1"]
        ),
        **val_metrics,
        "f1_generalization_gap": (
            train_metrics["macro_f1"]
            - val_metrics["macro_f1"]
        ),
        "training_seconds": training_seconds,
        "prediction_seconds": prediction_seconds
    }

    all_results.append(result)

    print(
        f"{model_name:25s} | "
        f"Accuracy: {val_metrics['accuracy']:.4f} | "
        f"Macro F1: {val_metrics['macro_f1']:.4f} | "
        f"Time: {training_seconds:.2f}s"
    )

    if (
        model_name not in best_results
        or result["macro_f1"]
        > best_results[model_name]["macro_f1"]
    ):

        best_results[model_name] = result.copy()

        best_models[model_name] = model

    return result


# =====================================================
# 5. DUMMY CLASSIFIER BASELINE
# =====================================================

print("\nSTEP 48: BASELINE MODEL")
print("-" * 70)

dummy = DummyClassifier(
    strategy="most_frequent",
    random_state=SEED
)

train_candidate(
    "Dummy Classifier",
    dummy,
    {"strategy": "most_frequent"}
)


# =====================================================
# 6. MULTINOMIAL NAIVE BAYES
# =====================================================

print("\nMULTINOMIAL NAIVE BAYES")
print("-" * 70)

for alpha in config["models"]["multinomial_nb"]["alpha"]:

    model = MultinomialNB(alpha=alpha)

    train_candidate(
        "Multinomial NB",
        model,
        {"alpha": alpha}
    )


# =====================================================
# 7. COMPLEMENT NAIVE BAYES
# =====================================================

print("\nCOMPLEMENT NAIVE BAYES")
print("-" * 70)

for alpha in config["models"]["complement_nb"]["alpha"]:

    model = ComplementNB(alpha=alpha)

    train_candidate(
        "Complement NB",
        model,
        {"alpha": alpha}
    )


# =====================================================
# 8. LOGISTIC REGRESSION
# =====================================================

print("\nLOGISTIC REGRESSION")
print("-" * 70)

lr_config = config["models"]["logistic_regression"]

for c, weight in product(
    lr_config["C"],
    lr_config["class_weight"]
):

    parameters = {
        "C": c,
        "class_weight": weight,
        "max_iter": lr_config["max_iter"]
    }

    model = LogisticRegression(
        **parameters,
        solver="lbfgs",
        random_state=SEED
    )

    train_candidate(
        "Logistic Regression",
        model,
        parameters
    )


# =====================================================
# 9. LINEAR SUPPORT VECTOR MACHINE
# =====================================================

print("\nLINEAR SUPPORT VECTOR MACHINE")
print("-" * 70)

svm_config = config["models"]["linear_svm"]

for c, weight in product(
    svm_config["C"],
    svm_config["class_weight"]
):

    parameters = {
        "C": c,
        "class_weight": weight,
        "max_iter": svm_config["max_iter"]
    }

    model = LinearSVC(
        **parameters,
        random_state=SEED,
        dual="auto"
    )

    train_candidate(
        "Linear SVM",
        model,
        parameters
    )


# =====================================================
# 10. MODEL PERFORMANCE COMPARISON
# =====================================================

results_df = pd.DataFrame(all_results)

results_df = results_df.sort_values(
    "macro_f1",
    ascending=False
).reset_index(drop=True)

results_df.to_csv(
    REPORTS_DIR / "all_model_experiments.csv",
    index=False
)

comparison_df = pd.DataFrame(
    best_results.values()
)

comparison_df = comparison_df.sort_values(
    "macro_f1",
    ascending=False
).reset_index(drop=True)

comparison_df.to_csv(
    REPORTS_DIR / "model_comparison.csv",
    index=False
)

print("\n" + "=" * 70)
print("FINAL MODEL PERFORMANCE COMPARISON")
print("=" * 70)

display_columns = [
    "model",
    "accuracy",
    "balanced_accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1"
]

print(
    comparison_df[display_columns]
    .round(4)
    .to_string(index=False)
)


# =====================================================
# 11. SELECT BEST MACHINE LEARNING MODEL
# =====================================================

eligible_results = comparison_df[
    comparison_df["model"] != "Dummy Classifier"
]

winner = eligible_results.iloc[0]

best_model_name = winner["model"]

best_model = best_models[best_model_name]

best_model_result = best_results[best_model_name]

baseline_f1 = best_results[
    "Dummy Classifier"
]["macro_f1"]

print("\n" + "=" * 70)
print("BEST MODEL SELECTED")
print("=" * 70)

print("Model:", best_model_name)

print(
    "Best parameters:",
    best_model_result["parameters"]
)

print(
    "Training accuracy:",
    round(
        best_model_result["training_accuracy"],
        4
    )
)

print(
    "Validation accuracy:",
    round(best_model_result["accuracy"], 4)
)

print(
    "Validation macro F1:",
    round(best_model_result["macro_f1"], 4)
)

print(
    "Generalization gap:",
    round(
        best_model_result["f1_generalization_gap"],
        4
    )
)

print(
    "Improvement over baseline:",
    round(
        best_model_result["macro_f1"]
        - baseline_f1,
        4
    )
)


# =====================================================
# 12. CLASSIFICATION REPORTS
# =====================================================

for model_name, model in best_models.items():

    predictions = model.predict(X_val)

    report = classification_report(
        y_val,
        predictions,
        labels=LABELS,
        target_names=CLASS_NAMES,
        zero_division=0,
        output_dict=True
    )

    filename = (
        model_name.lower()
        .replace(" ", "_")
    )

    pd.DataFrame(report).transpose().to_csv(
        REPORTS_DIR
        / f"{filename}_validation_report.csv"
    )

best_predictions = best_model.predict(X_val)

print("\nBEST MODEL CLASSIFICATION REPORT")

print(
    classification_report(
        y_val,
        best_predictions,
        labels=LABELS,
        target_names=CLASS_NAMES,
        zero_division=0
    )
)


# =====================================================
# 13. SAVE TRAINED MODELS
# =====================================================

print("\nSaving trained models...")

for model_name, model in best_models.items():

    filename = (
        model_name.lower()
        .replace(" ", "_")
        + ".joblib"
    )

    joblib.dump(
        model,
        MODELS_DIR / filename,
        compress=3
    )

    print("Saved:", filename)

joblib.dump(
    best_model,
    MODELS_DIR / "best_sentiment_model.joblib",
    compress=3
)

print("Saved: best_sentiment_model.joblib")


# =====================================================
# 14. MODEL COMPARISON VISUALIZATION
# =====================================================

sns.set_theme(style="whitegrid")

plot_df = comparison_df.set_index("model")[
    [
        "accuracy",
        "macro_f1",
        "weighted_f1"
    ]
]

ax = plot_df.plot(
    kind="bar",
    figsize=(12, 6),
    width=0.75
)

ax.set_title(
    "Sentiment Classification Model Comparison"
)

ax.set_ylabel("Validation Score")

ax.set_xlabel("Machine Learning Model")

ax.set_ylim(0, 1.1)

plt.xticks(rotation=20, ha="right")

for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%.3f",
        fontsize=8
    )

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "01_model_comparison.png",
    dpi=150
)

plt.close()


# =====================================================
# 15. CONFUSION MATRIX VISUALIZATION
# =====================================================

cm = confusion_matrix(
    y_val,
    best_predictions,
    labels=LABELS
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES
)

plt.title(
    f"Validation Confusion Matrix - {best_model_name}"
)

plt.xlabel("Predicted Sentiment")

plt.ylabel("Actual Sentiment")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "02_validation_confusion_matrix.png",
    dpi=150
)

plt.close()

pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
).to_csv(
    REPORTS_DIR / "validation_confusion_matrix.csv"
)


# =====================================================
# 16. CLASS-WISE PERFORMANCE
# =====================================================

report = classification_report(
    y_val,
    best_predictions,
    labels=LABELS,
    target_names=CLASS_NAMES,
    zero_division=0,
    output_dict=True
)

class_df = pd.DataFrame({
    name: report[name]
    for name in CLASS_NAMES
}).transpose()

ax = class_df[
    ["precision", "recall", "f1-score"]
].plot(
    kind="bar",
    figsize=(10, 6)
)

ax.set_title("Class-wise Validation Performance")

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
    FIGURES_DIR / "03_classwise_performance.png",
    dpi=150
)

plt.close()


# =====================================================
# 17. TRAINING VS VALIDATION PERFORMANCE
# =====================================================

ax = comparison_df.set_index("model")[
    [
        "training_macro_f1",
        "macro_f1"
    ]
].plot(
    kind="bar",
    figsize=(12, 6)
)

ax.set_title(
    "Training vs Validation Macro F1"
)

ax.set_ylabel("Macro F1 Score")

ax.set_ylim(0, 1.1)

plt.xticks(rotation=20, ha="right")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "04_generalization_comparison.png",
    dpi=150
)

plt.close()


# =====================================================
# 18. TRAINING TIME COMPARISON
# =====================================================

plt.figure(figsize=(10, 6))

sns.barplot(
    data=comparison_df,
    x="training_seconds",
    y="model"
)

plt.title("Model Training Time Comparison")

plt.xlabel("Training Time (Seconds)")

plt.ylabel("Model")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "05_training_time_comparison.png",
    dpi=150
)

plt.close()


# =====================================================
# 19. SAVE VALIDATION PREDICTIONS
# =====================================================

validation_df = pd.read_csv(
    DATA_DIR / "validation_dataset.csv",
    keep_default_na=False
)

validation_df["predicted_label"] = (
    best_predictions
)

reverse_mapping = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

validation_df["predicted_sentiment"] = (
    validation_df["predicted_label"]
    .map(reverse_mapping)
)

validation_df["correct_prediction"] = (
    validation_df["label"]
    == validation_df["predicted_label"]
)

validation_df.to_csv(
    REPORTS_DIR / "validation_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================================
# 20. FINAL TRAINING SUMMARY
# =====================================================

summary = {
    "training_status": "COMPLETED",
    "random_seed": SEED,
    "scikit_learn_version": sklearn.__version__,
    "training_reviews": int(len(y_train)),
    "validation_reviews": int(len(y_val)),
    "tfidf_features": int(X_train.shape[1]),
    "total_model_families": len(best_models),
    "total_experiments": len(all_results),
    "selection_metric": "macro_f1",
    "selection_dataset": "Validation",
    "best_model": best_model_name,
    "best_parameters": json.loads(
        best_model_result["parameters"]
    ),
    "training_accuracy": (
        best_model_result["training_accuracy"]
    ),
    "training_macro_f1": (
        best_model_result["training_macro_f1"]
    ),
    "validation_accuracy": (
        best_model_result["accuracy"]
    ),
    "validation_balanced_accuracy": (
        best_model_result["balanced_accuracy"]
    ),
    "validation_macro_precision": (
        best_model_result["macro_precision"]
    ),
    "validation_macro_recall": (
        best_model_result["macro_recall"]
    ),
    "validation_macro_f1": (
        best_model_result["macro_f1"]
    ),
    "validation_weighted_f1": (
        best_model_result["weighted_f1"]
    ),
    "generalization_gap": (
        best_model_result["f1_generalization_gap"]
    ),
    "baseline_macro_f1": baseline_f1,
    "baseline_improvement": (
        best_model_result["macro_f1"]
        - baseline_f1
    ),
    "best_model_training_seconds": (
        best_model_result["training_seconds"]
    ),
    "test_dataset_used": False,
    "generated_figures": 5,
    "duration_minutes": round(
        (time.time() - start_time) / 60,
        2
    )
}

with open(
    REPORTS_DIR / "model_training_summary.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(summary, file, indent=4)

print("\n" + "=" * 70)
print("FINAL MODEL TRAINING SUMMARY")
print("=" * 70)

print(json.dumps(summary, indent=4))

print("\nMODEL TRAINING COMPLETED")

print("=" * 70)
