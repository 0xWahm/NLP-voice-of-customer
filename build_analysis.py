import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import normalize

from preprocessing import load_processed

OUT = Path("analysis")
OUT.mkdir(exist_ok=True)

N_CLUSTERS = 8

# Complaints with a narrative in the source zip, before balancing (counted earlier from the CFPB file)
SOURCE_COUNTS = {
    "Credit Reporting": 226564,
    "Debt Collection": 26896,
    "Credit Card": 21409,
    "Bank Account": 15319,
}

X_train, X_test, y_train, y_test, classes = load_processed()
terms = np.array(joblib.load("processed/vectorizer.joblib").get_feature_names_out())

# Leftover redaction pieces (like "xxxx") are not real words, so they are removed
# from the word lists and before clustering
keep = np.array([not re.search(r"x{2,}", t) for t in terms])
terms = terms[keep]
X_words = normalize(X_train[:, keep])


def readable(text):
    # Remove the CFPB redaction marks (XXXX, XX/XX/XXXX) so the examples are easier to read
    text = re.sub(r"(?i)\b(?:x{2,}[\s/,.\-]*)+", " ", str(text))
    return re.sub(r"\s+", " ", text).strip()

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
assert (train["label"] == [classes[i] for i in y_train]).all(), "train.csv does not match processed/ - rerun preprocessing.py"

data = pd.concat([train, test], ignore_index=True)
data["text"] = data["text"].astype(str)
data["words"] = data["text"].str.split().str.len()

# ---------- Statistics for the Categories and Dashboard pages ----------
by_issue = pd.crosstab(data["Issue"], data["label"])

top_issues = []
for issue in data["Issue"].value_counts().head(10).index:
    row = by_issue.loc[issue]
    top_issues.append({
        "issue": issue,
        "count": int(row.sum()),
        "by_class": {c: int(row.get(c, 0)) for c in classes},
    })

issues_by_class = {}
for c in classes:
    counts = data[data["label"] == c]["Issue"].value_counts().head(5)
    issues_by_class[c] = [{"issue": i, "count": int(n)} for i, n in counts.items()]

top_terms = {}
for i, c in enumerate(classes):
    mean = np.asarray(X_words[y_train == i].mean(axis=0)).ravel()
    top_terms[c] = terms[mean.argsort()[::-1][:10]].tolist()

stats = {
    "total": int(len(data)),
    "train": int(len(train)),
    "test": int(len(test)),
    "classes": classes,
    "class_counts": {c: int((data["label"] == c).sum()) for c in classes},
    "avg_words": {c: round(float(data[data["label"] == c]["words"].mean()), 1) for c in classes},
    "top_issues": top_issues,
    "issues_by_class": issues_by_class,
    "top_terms": top_terms,
    "source_counts": SOURCE_COUNTS,
}

(OUT / "stats.json").write_text(json.dumps(stats, indent=2))
print("Saved analysis/stats.json")

# ---------- Clustering (K-Means on the training TF-IDF vectors, labels are not used) ----------
km = MiniBatchKMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=3, batch_size=2048)
assigned = km.fit_predict(X_words)
distances = km.transform(X_words)

clusters = []
for k in range(N_CLUSTERS):
    members = np.where(assigned == k)[0]
    if len(members) == 0:
        continue

    top = terms[km.cluster_centers_[k].argsort()[::-1][:8]].tolist()
    class_counts = train["label"].iloc[members].value_counts()
    # The two complaints closest to the group centre that are long enough to read
    examples = []
    for i in members[distances[members, k].argsort()]:
        text = readable(train["text"].iloc[i])
        if len(text) >= 80:
            examples.append(text[:220])
        if len(examples) == 2:
            break

    clusters.append({
        "size": int(len(members)),
        "percent": float(len(members) / len(train) * 100),
        "label": " · ".join(top[:3]),
        "terms": top,
        "class_counts": {c: int(n) for c, n in class_counts.items()},
        "examples": examples,
    })

clusters.sort(key=lambda c: c["size"], reverse=True)

(OUT / "clusters.json").write_text(json.dumps(clusters, indent=2))
print("Saved analysis/clusters.json")
for c in clusters:
    print(c["size"], c["label"], c["class_counts"])