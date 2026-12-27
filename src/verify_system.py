
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

REPORTS = BASE_DIR / "reports"


def load_json(filename):

    with open(
        REPORTS / filename,
        encoding="utf-8"
    ) as file:

        return json.load(file)


application = load_json(
    "application_verification.json"
)

evaluation = load_json(
    "final_evaluation_summary.json"
)

benchmark = load_json(
    "application_benchmark.json"
)

tree = ET.parse(
    REPORTS / "system_test_results.xml"
)

root = tree.getroot()

test_cases = list(root.iter("testcase"))

total = len(test_cases)

failures = sum(
    case.find("failure") is not None
    for case in test_cases
)

errors = sum(
    case.find("error") is not None
    for case in test_cases
)

skipped = sum(
    case.find("skipped") is not None
    for case in test_cases
)

passed = total - failures - errors - skipped

test_duration = sum(
    float(case.attrib.get("time", 0))
    for case in test_cases
)

test_details = []

for case in test_cases:

    if case.find("failure") is not None:
        status = "FAILED"

    elif case.find("error") is not None:
        status = "ERROR"

    elif case.find("skipped") is not None:
        status = "SKIPPED"

    else:
        status = "PASSED"

    test_details.append({
        "module": case.attrib.get("classname", ""),
        "test": case.attrib.get("name", ""),
        "status": status,
        "duration_seconds": float(
            case.attrib.get("time", 0)
        )
    })

pd.DataFrame(test_details).to_csv(
    REPORTS / "system_test_details.csv",
    index=False
)

batch_results = benchmark["batch_results"]

expected_sizes = {
    100, 500, 1000, 5000, 10000
}

actual_sizes = {
    item["batch_size"]
    for item in batch_results
}

checks = {
    "Application verification passed": (
        application["verification_status"] == "PASSED"
    ),

    "All 22 application checks passed": (
        application["checks_passed"] == 22
    ),

    "Correct cleaned dataset size": (
        application["dataset_reviews"] == 19864
    ),

    "Final model evaluation completed": (
        evaluation["evaluation_status"] == "COMPLETED"
    ),

    "Independent test dataset verified": (
        evaluation["test_reviews"] == 2991
    ),

    "Model not retrained on test": (
        evaluation["model_retrained_on_test"] is False
    ),

    "Automated tests executed": (
        total > 0
    ),

    "No failed tests": (
        failures == 0
    ),

    "No test execution errors": (
        errors == 0
    ),

    "No skipped tests": (
        skipped == 0
    ),

    "All automated tests passed": (
        total > 0 and passed == total
    ),

    "Prediction engine tests executed": (
        any(
            "test_prediction_engine"
            in item["module"]
            for item in test_details
        )
    ),

    "Business analytics tests executed": (
        any(
            "test_business_analytics"
            in item["module"]
            for item in test_details
        )
    ),

    "Frontend tests executed": (
        any(
            "test_streamlit_application"
            in item["module"]
            for item in test_details
        )
    ),

    "Performance benchmark completed": (
        benchmark["benchmark_status"] == "COMPLETED"
    ),

    "All benchmark sizes tested": (
        actual_sizes == expected_sizes
    ),

    "Maximum tested batch is 10000": (
        benchmark["maximum_tested_batch"] == 10000
    ),

    "Benchmark row counts reconciled": (
        all(
            item["successful_predictions"]
            + item["unsuccessful_predictions"]
            == item["batch_size"]
            for item in batch_results
        )
    ),

    "Benchmark throughput valid": (
        all(
            item["reviews_per_second"] > 0
            for item in batch_results
        )
    ),

    "Benchmark figures generated": (
        (
            REPORTS
            / "figures/system_testing/01_batch_processing_time.png"
        ).exists()
        and
        (
            REPORTS
            / "figures/system_testing/02_prediction_throughput.png"
        ).exists()
    )
}

checks = {
    name: bool(value)
    for name, value in checks.items()
}

print("=" * 70)
print("FINAL SYSTEM VERIFICATION")
print("=" * 70)

print("\nAUTOMATED TEST SUMMARY")
print("-" * 70)

print("Total tests:", total)
print("Passed:", passed)
print("Failed:", failures)
print("Errors:", errors)
print("Skipped:", skipped)

print(
    f"Test execution time: "
    f"{test_duration:.2f} seconds"
)

print("\nSYSTEM VERIFICATION CHECKS")
print("-" * 70)

for name, status in checks.items():

    print(
        f"{name}: "
        f"{'PASSED' if status else 'FAILED'}"
    )

checks_passed = sum(checks.values())

final_status = (
    "PASSED"
    if all(checks.values())
    else "FAILED"
)

summary = {
    "project": "Amazon Review Sentiment Analysis System",
    "model": evaluation["model"],
    "cleaned_reviews": application["dataset_reviews"],
    "test_accuracy": evaluation["test_metrics"]["accuracy"],
    "test_macro_f1": evaluation["test_metrics"]["macro_f1"],
    "automated_tests": {
        "total": total,
        "passed": passed,
        "failed": failures,
        "errors": errors,
        "skipped": skipped,
        "duration_seconds": test_duration
    },
    "performance": {
        "single_prediction_mean_ms": (
            benchmark["single_prediction_mean_ms"]
        ),
        "maximum_tested_batch": (
            benchmark["maximum_tested_batch"]
        ),
        "batch_results": batch_results
    },
    "system_checks_passed": checks_passed,
    "total_system_checks": len(checks),
    "verification_status": final_status,
    "checks": checks
}

with open(
    REPORTS / "final_system_verification.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(summary, file, indent=4)

print("\n" + "=" * 70)
print("FINAL PROJECT SYSTEM STATUS")
print("=" * 70)

print("Model:", evaluation["model"])

print(
    f"Automated tests passed: {passed}/{total}"
)

print(
    f"System checks passed: "
    f"{checks_passed}/{len(checks)}"
)

print("FINAL STATUS:", final_status)

if final_status != "PASSED":
    raise SystemExit(1)
