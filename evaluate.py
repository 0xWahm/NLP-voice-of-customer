import json
import time
import joblib
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

RESULTS = Path("results")
MODELS = Path("models")
LINE = "=" * 50


def save_results(name, y_test, pred, train_time, classes):
    acc = float(accuracy_score(y_test, pred))
    p, r, f1, _ = precision_recall_fscore_support(y_test, pred, average="macro", zero_division=0)

    print(LINE)
    print("CLASSIFICATION REPORT")
    print(LINE)
    print(classification_report(y_test, pred, target_names=classes, digits=4))

    print(LINE)
    print("MODEL PERFORMANCE METRICS")
    print(LINE)
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {p:.4f}")
    print(f"Recall:    {r:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"Training time: {train_time:.2f} sec")
    print()

    result = {
        "model": name,
        "accuracy": acc,
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "train_time_sec": round(train_time, 2),
        "classes": classes,
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    }

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(result, indent=2))

    print(LINE)
    print("SAVING ARTIFACTS")
    print(LINE)
    print(f"Saved: results/{name}.json")
    return result


def train_and_evaluate(model, name, X_train, y_train, X_test, y_test, classes):
    start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start
    pred = model.predict(X_test)

    result = save_results(name, y_test, pred, train_time, classes)

    MODELS.mkdir(exist_ok=True)
    joblib.dump(model, MODELS / f"{name}.joblib")
    print(f"Saved: models/{name}.joblib")
    return result
