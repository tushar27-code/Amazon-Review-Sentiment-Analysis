
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from prediction_engine import SentimentPredictor
from business_analytics import load_review_data


BASE_DIR = Path(__file__).resolve().parent.parent

REPORTS = BASE_DIR / "reports"

FIGURES = REPORTS / "figures/system_testing"

REPORTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

SIZES = [100, 500, 1000, 5000, 10000]
REPEATS = 3

print("=" * 70)
print("APPLICATION PERFORMANCE BENCHMARK")
print("=" * 70)

start = time.perf_counter()

predictor = SentimentPredictor()

model_loading_seconds = time.perf_counter() - start

df = load_review_data()

sample = df[
    ["clean_review_title", "clean_review_text"]
].sample(
    n=max(SIZES),
    random_state=42
).reset_index(drop=True)

sample = sample.rename(columns={
    "clean_review_title": "review_title",
    "clean_review_text": "review_text"
})

# Warm-up before timed tests
predictor.predict_single(
    "Excellent quality and great value."
)

single_times = []

for _ in range(30):

    start = time.perf_counter()

    predictor.predict_single(
        "Excellent quality and great value."
    )

    single_times.append(
        time.perf_counter() - start
    )

results = []

print(
    f"\nModel loading time: "
    f"{model_loading_seconds:.4f} seconds"
)

print(
    f"Average single prediction: "
    f"{np.mean(single_times) * 1000:.2f} ms"
)

print("\nBATCH BENCHMARKS")
print("-" * 70)

for size in SIZES:

    batch = sample.iloc[:size].copy()

    durations = []

    for _ in range(REPEATS):

        start = time.perf_counter()

        result = predictor.predict_batch(
            batch,
            text_column="review_text",
            title_column="review_title",
            batch_size=1000
        )

        durations.append(
            time.perf_counter() - start
        )

        assert len(result) == size

    successful = int(
        (result["prediction_status"] == "Success").sum()
    )

    flagged = int(
        result["manual_review_required"].sum()
    )

    average_seconds = float(np.mean(durations))

    throughput = size / average_seconds

    record = {
        "batch_size": size,
        "successful_predictions": successful,
        "unsuccessful_predictions": size - successful,
        "flagged_reviews": flagged,
        "average_seconds": average_seconds,
        "minimum_seconds": float(np.min(durations)),
        "maximum_seconds": float(np.max(durations)),
        "reviews_per_second": throughput,
        "milliseconds_per_review": (
            average_seconds / size * 1000
        ),
        "success_percentage": successful / size * 100
    }

    results.append(record)

    print(
        f"Batch: {size:>6,} | "
        f"Time: {average_seconds:>8.3f}s | "
        f"Throughput: {throughput:>8.2f}/s | "
        f"Success: {successful:,}/{size:,}"
    )

benchmark_df = pd.DataFrame(results)

benchmark_df.to_csv(
    REPORTS / "application_benchmark.csv",
    index=False
)

# Figure 1: Processing time

plt.figure(figsize=(10, 6))

plt.plot(
    benchmark_df["batch_size"],
    benchmark_df["average_seconds"],
    marker="o",
    linewidth=2
)

plt.title("Batch Size vs Processing Time")
plt.xlabel("Number of Reviews")
plt.ylabel("Average Processing Time (Seconds)")
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIGURES / "01_batch_processing_time.png",
    dpi=150
)

plt.close()

# Figure 2: Throughput

plt.figure(figsize=(10, 6))

plt.bar(
    benchmark_df["batch_size"].astype(str),
    benchmark_df["reviews_per_second"]
)

plt.title("Sentiment Prediction Throughput")
plt.xlabel("Batch Size")
plt.ylabel("Reviews Processed per Second")
plt.tight_layout()

plt.savefig(
    FIGURES / "02_prediction_throughput.png",
    dpi=150
)

plt.close()

summary = {
    "benchmark_status": "COMPLETED",
    "operating_system": platform.system(),
    "python_version": platform.python_version(),
    "processor": platform.processor(),
    "model": type(predictor.model).__name__,
    "model_loading_seconds": model_loading_seconds,
    "single_prediction_mean_ms": (
        float(np.mean(single_times) * 1000)
    ),
    "single_prediction_median_ms": (
        float(np.median(single_times) * 1000)
    ),
    "single_prediction_p95_ms": (
        float(np.percentile(single_times, 95) * 1000)
    ),
    "benchmark_repeats": REPEATS,
    "maximum_tested_batch": max(SIZES),
    "batch_results": results,
    "limitations": [
        "Measured on the local computer",
        "Single-process sequential execution",
        "Historical cleaned review sample",
        "Does not include browser upload or rendering time",
        "Successful processing does not mean correct sentiment",
        "Maximum application upload limit not stress-tested"
    ]
}

with open(
    REPORTS / "application_benchmark.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(summary, file, indent=4)

print("\n" + "=" * 70)
print("BENCHMARK SUMMARY")
print("=" * 70)

print(
    benchmark_df.round(3).to_string(index=False)
)

print("\nBENCHMARK COMPLETED")

print(
    "Report:",
    REPORTS / "application_benchmark.json"
)

print("Figures:", FIGURES)
