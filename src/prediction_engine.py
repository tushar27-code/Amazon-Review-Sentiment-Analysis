
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR / "src"))

from text_preprocessing import prepare_review


class SentimentPredictor:

    LABELS = {
        0: "Negative",
        1: "Neutral",
        2: "Positive"
    }

    def __init__(self):

        self.model = joblib.load(
            BASE_DIR / "models/best_sentiment_model.joblib"
        )

        self.vectorizer = joblib.load(
            BASE_DIR / "models/tfidf_vectorizer.joblib"
        )

        if self.model.n_features_in_ != len(
            self.vectorizer.vocabulary_
        ):
            raise ValueError("Model and vectorizer mismatch.")

        if set(self.model.classes_) != {0, 1, 2}:
            raise ValueError("Unexpected model classes.")

    @staticmethod
    def normalize_input(value):

        if value is None or pd.isna(value):
            return ""

        return str(value).strip()

    def predict_single(
        self,
        review_text,
        review_title=""
    ):

        review_text = self.normalize_input(review_text)

        review_title = self.normalize_input(review_title)

        if not review_text:
            raise ValueError("Review text cannot be empty.")

        processed_text = prepare_review(
            review_title,
            review_text
        )

        features = self.vectorizer.transform(
            [processed_text]
        )

        if features.nnz == 0:
            raise ValueError(
                "No recognized sentiment features found."
            )

        label = int(
            self.model.predict(features)[0]
        )

        probabilities = self.model.predict_proba(
            features
        )[0]

        probability_mapping = {
            self.LABELS[int(cls)]: float(prob)
            for cls, prob in zip(
                self.model.classes_,
                probabilities
            )
        }

        confidence = max(
            probability_mapping.values()
        )

        return {
            "sentiment": self.LABELS[label],
            "confidence": confidence,
            "probabilities": probability_mapping,
            "processed_text": processed_text,
            "recognized_features": int(features.nnz),
            "manual_review_required": confidence < 0.70
        }

    def predict_batch(
        self,
        dataframe,
        text_column,
        title_column=None,
        threshold=0.70,
        batch_size=1000
    ):

        if text_column not in dataframe.columns:
            raise ValueError("Review text column not found.")

        if title_column and title_column not in dataframe.columns:
            raise ValueError("Review title column not found.")

        if not 0 <= threshold <= 1:
            raise ValueError("Invalid confidence threshold.")

        result = dataframe.copy().reset_index(drop=True)

        output_columns = [
            "predicted_sentiment",
            "prediction_confidence",
            "negative_probability",
            "neutral_probability",
            "positive_probability",
            "manual_review_required",
            "prediction_status"
        ]

        predictions = []

        for start in range(0, len(result), batch_size):

            batch = result.iloc[
                start:start + batch_size
            ]

            processed = []
            valid_positions = []

            records = [
                {
                    "predicted_sentiment": None,
                    "prediction_confidence": np.nan,
                    "negative_probability": np.nan,
                    "neutral_probability": np.nan,
                    "positive_probability": np.nan,
                    "manual_review_required": True,
                    "prediction_status": "Empty review"
                }
                for _ in range(len(batch))
            ]

            for position, (_, row) in enumerate(
                batch.iterrows()
            ):

                text = self.normalize_input(
                    row[text_column]
                )

                title = (
                    self.normalize_input(row[title_column])
                    if title_column else ""
                )

                if not text:
                    continue

                processed.append(
                    prepare_review(title, text)
                )

                valid_positions.append(position)

            if processed:

                features = self.vectorizer.transform(
                    processed
                )

                labels = self.model.predict(features)

                probabilities = self.model.predict_proba(
                    features
                )

                nonzero_counts = features.getnnz(axis=1)

                for i, position in enumerate(
                    valid_positions
                ):

                    if nonzero_counts[i] == 0:

                        records[position][
                            "prediction_status"
                        ] = "No recognized features"

                        continue

                    mapping = {
                        self.LABELS[int(cls)]: float(prob)
                        for cls, prob in zip(
                            self.model.classes_,
                            probabilities[i]
                        )
                    }

                    confidence = max(mapping.values())

                    records[position] = {
                        "predicted_sentiment": (
                            self.LABELS[int(labels[i])]
                        ),
                        "prediction_confidence": confidence,
                        "negative_probability": mapping["Negative"],
                        "neutral_probability": mapping["Neutral"],
                        "positive_probability": mapping["Positive"],
                        "manual_review_required": (
                            confidence < threshold
                        ),
                        "prediction_status": "Success"
                    }

            predictions.extend(records)

        prediction_df = pd.DataFrame(
            predictions,
            columns=output_columns
        )

        for column in output_columns:
            result[column] = prediction_df[column]

        return result


if __name__ == "__main__":

    predictor = SentimentPredictor()

    examples = [
        ("Excellent", "Amazing quality and great value."),
        ("Disappointed", "Stopped working after two days."),
        ("Average", "It works but could be better.")
    ]

    print("=" * 60)
    print("SENTIMENT PREDICTION ENGINE TEST")
    print("=" * 60)

    for title, review in examples:

        result = predictor.predict_single(
            review,
            title
        )

        print("\nReview:", review)

        print("Sentiment:", result["sentiment"])

        print(
            "Confidence:",
            f"{result['confidence']:.2%}"
        )

        print(
            "Probabilities:",
            result["probabilities"]
        )

    print("\nPREDICTION ENGINE WORKING")
