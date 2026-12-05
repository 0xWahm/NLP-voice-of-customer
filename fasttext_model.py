import pandas as pd
import fasttext
import re
import time
from evaluate import save_results

# 1. Load datasets
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

# 2. Prepare text for FastText
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def prepare_fasttext_file(df, filename):
    with open(filename, "w", encoding="utf-8") as file:
        for _, row in df.iterrows():
            label = str(row["label"]).strip().replace(" ", "_")
            text = clean_text(row["text"])

            if label and text and text != "nan":
                file.write(f"__label__{label} {text}\n")

# 3. Convert CSV files to FastText format
prepare_fasttext_file(train_df, "train_fasttext.txt")
prepare_fasttext_file(test_df, "test_fasttext.txt")

print("Datasets converted successfully!")

# 4. Train FastText model
start = time.time()
model = fasttext.train_supervised(
    input="train_fasttext.txt",
    epoch=25,
    lr=0.5,
    wordNgrams=2,
    dim=100,
    loss="softmax"
)
train_time = time.time() - start

# 5. Save model
model.save_model("fasttext_model.bin")

print("Model trained and saved successfully!")

# 6. Evaluate model
true_labels = []
predicted_labels = []

for _, row in test_df.iterrows():
    text = clean_text(row["text"])
    true_label = str(row["label"]).strip().replace(" ", "_")

    prediction = model.predict(text)
    predicted_label = prediction[0][0].replace("__label__", "").lstrip("_")
    true_labels.append(true_label)
    predicted_labels.append(predicted_label)

# report through evaluate.py (same format and results file as the other models)
classes = sorted(train_df["label"].astype(str).str.strip().unique())
index = {c.replace(" ", "_"): i for i, c in enumerate(classes)}
y_test = [index[t] for t in true_labels]
pred = [index[p] for p in predicted_labels]
save_results("fasttext", y_test, pred, train_time, classes)

# 7. Test with a new complaint
print("\n--- Test Your Own Complaint ---")

while True:
    complaint = input("\nEnter a complaint (or type 'exit' to stop): ")

    if complaint.lower() == "exit":
        break

    complaint = clean_text(complaint)

    prediction = model.predict(complaint)

    predicted_label = prediction[0][0].replace("label", "").lstrip("_")
    confidence = prediction[1][0] * 100

    print("Predicted Category:", predicted_label)
    print("Confidence:", round(confidence, 2), "%")
    