import re
import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pathlib import Path
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.preprocessing import LabelEncoder

OUT = Path("processed")
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"x{2,}", " ", text)  # CFPB redactions (XXXX, XX/XX/XXXX), also inside things like XXXX1234
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    words = [
        lemmatizer.lemmatize(w)
        for w in text.split()
        if w not in ENGLISH_STOP_WORDS and len(w) > 2
    ]
    return " ".join(words)


def build():
    import nltk
    nltk.download("wordnet", quiet=True)
    OUT.mkdir(exist_ok=True)

    train = pd.read_csv("train.csv")
    test = pd.read_csv("test.csv")
    train["clean"] = train["text"].map(clean_text)
    test["clean"] = test["text"].map(clean_text)

    vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=5, sublinear_tf=True)
    X_train = vec.fit_transform(train["clean"])
    X_test = vec.transform(test["clean"])

    le = LabelEncoder()
    y_train = le.fit_transform(train["label"])
    y_test = le.transform(test["label"])

    train[["clean"]].assign(label=y_train).to_csv(OUT / "train_text.csv", index=False)
    test[["clean"]].assign(label=y_test).to_csv(OUT / "test_text.csv", index=False)

    sp.save_npz(OUT / "X_train.npz", X_train)
    sp.save_npz(OUT / "X_test.npz", X_test)
    np.save(OUT / "y_train.npy", y_train)
    np.save(OUT / "y_test.npy", y_test)
    joblib.dump(vec, OUT / "vectorizer.joblib")
    joblib.dump(le, OUT / "label_encoder.joblib")
    print(X_train.shape, X_test.shape, list(le.classes_))


def load_processed():
    X_train = sp.load_npz(OUT / "X_train.npz")
    X_test = sp.load_npz(OUT / "X_test.npz")
    y_train = np.load(OUT / "y_train.npy")
    y_test = np.load(OUT / "y_test.npy")
    classes = list(joblib.load(OUT / "label_encoder.joblib").classes_)
    return X_train, X_test, y_train, y_test, classes


def load_text():
    train = pd.read_csv(OUT / "train_text.csv").fillna("")
    test = pd.read_csv(OUT / "test_text.csv").fillna("")
    classes = list(joblib.load(OUT / "label_encoder.joblib").classes_)
    return train["clean"].tolist(), train["label"].to_numpy(), test["clean"].tolist(), test["label"].to_numpy(), classes


if __name__ == "__main__":
    build()
