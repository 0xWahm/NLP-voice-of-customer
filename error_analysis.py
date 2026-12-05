import joblib
import pandas as pd

from preprocessing import load_processed

X_train, X_test, y_train, y_test, classes = load_processed()

# Predict with the saved SVM
model = joblib.load("models/svm.joblib")
pred = model.predict(X_test)

# Same row order as test.csv, so we can show the original complaint text
test = pd.read_csv("test.csv")
test["true"] = [classes[i] for i in y_test]
test["predicted"] = [classes[i] for i in pred]
assert (test["label"] == test["true"]).all(), "test.csv does not match processed/ - rerun preprocessing.py"

errors = test[test["true"] != test["predicted"]]

print("Total errors:", len(errors), "out of", len(test))

print()
print("Most common mistakes (true -> predicted):")
print(errors.groupby(["true", "predicted"]).size().sort_values(ascending=False))

print()
print("CFPB issues that appear most in the mistakes:")
print(errors["Issue"].value_counts().head(8))

print()
print("20 random misclassified complaints:")
for _, row in errors.sample(20, random_state=42).iterrows():
    print("-" * 60)
    print("TRUE:", row["true"], "| PREDICTED:", row["predicted"], "| ISSUE:", row["Issue"])
    print(str(row["text"])[:300])

errors.to_csv("errors.csv", index=False)
print()
print("All errors saved to errors.csv")
