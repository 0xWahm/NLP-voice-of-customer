import json
from pathlib import Path

import joblib
from sklearn.naive_bayes import MultinomialNB

from evaluate import train_and_evaluate
from preprocessing import load_processed


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, classes = load_processed()
    model = MultinomialNB()
    result = train_and_evaluate(
        model, "naive_bayes", X_train, y_train, X_test, y_test, classes
    )

    output_dir = Path(__file__).resolve().parent / "models"
    output_dir.mkdir(exist_ok=True)
    joblib.dump(model, output_dir / "naive_bayes.joblib")
    with (output_dir / "naive_bayes_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved model and metrics to: {output_dir}")
