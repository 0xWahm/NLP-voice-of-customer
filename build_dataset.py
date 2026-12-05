# Builds train.csv and test.csv from the CFPB narratives archive zip.
# Usage: python build_dataset.py CCDB_Export_5_September_2023_through_March_2024.zip
import sys
import pandas as pd
from sklearn.model_selection import train_test_split

ZIP = sys.argv[1] if len(sys.argv) > 1 else "CCDB_Export_5_September_2023_through_March_2024.zip"

LABELS = {
    "Credit reporting or other personal consumer reports": "Credit Reporting",
    "Credit reporting, credit repair services, or other personal consumer reports": "Credit Reporting",
    "Debt collection": "Debt Collection",
    "Credit card": "Credit Card",
    "Credit card or prepaid card": "Credit Card",
    "Checking or savings account": "Bank Account",
    "Bank account or service": "Bank Account",
}


def norm(c):
    return c.strip().lower().replace(" ", "_").replace("-", "_")


parts = []
for chunk in pd.read_csv(ZIP, chunksize=100000, dtype=str):
    chunk.columns = [norm(c) for c in chunk.columns]
    text_col = next(c for c in chunk.columns if "narrative" in c)
    chunk = chunk[chunk[text_col].notna()]
    chunk["label"] = chunk["product"].map(LABELS)
    chunk = chunk[chunk["label"].notna()]
    parts.append(chunk[[text_col, "label"]].rename(columns={text_col: "text"}))

df = pd.concat(parts, ignore_index=True)
print(df["label"].value_counts())

# Credit Reporting is huge: keep 10% first, then balance every class
is_cr = df["label"] == "Credit Reporting"
df = pd.concat([df[is_cr].sample(frac=0.1, random_state=42), df[~is_cr]])
df = df.groupby("label").sample(n=12000, random_state=42)

train, test = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)
train.to_csv("train.csv", index=False)
test.to_csv("test.csv", index=False)
print(len(train), "train rows,", len(test), "test rows")
