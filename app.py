import json
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from flask import Flask, jsonify, request, send_from_directory
from torch.nn.utils.rnn import pack_padded_sequence

from preprocessing import clean_text

app = Flask(__name__)

# Shared files created by preprocessing.py
classes = list(joblib.load("processed/label_encoder.joblib").classes_)
vectorizer = joblib.load("processed/vectorizer.joblib")

# Each model is a function: cleaned text -> list of scores (one per class, adding up to 1)
models = {}


def softmax(scores):
    e = np.exp(scores - np.max(scores))
    return e / e.sum()


# ---------- SVM ----------
if Path("models/svm.joblib").exists():
    svm = joblib.load("models/svm.joblib")

    def predict_svm(text):
        # The SVM gives scores, not probabilities, so this is only a relative confidence
        scores = svm.decision_function(vectorizer.transform([text]))[0]
        return softmax(scores)

    models["svm"] = predict_svm


# ---------- Naive Bayes and Logistic Regression (they give real probabilities) ----------
def make_predictor(sk_model):
    return lambda text: sk_model.predict_proba(vectorizer.transform([text]))[0]


for key in ["naive_bayes", "logistic_regression"]:
    if Path(f"models/{key}.joblib").exists():
        models[key] = make_predictor(joblib.load(f"models/{key}.joblib"))


# ---------- LSTM (same structure as model_lstm.py) ----------
class LSTMModel(nn.Module):
    def __init__(self, vocab_size, n_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 100, padding_idx=0)
        self.lstm = nn.LSTM(100, 128, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(256, n_classes)

    def forward(self, x, lengths):
        x = self.embedding(x)
        x = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(x)
        hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
        return self.fc(self.dropout(hidden))


if Path("models/lstm.pt").exists():
    checkpoint = torch.load("models/lstm.pt")
    vocab = checkpoint["vocab"]
    max_len = checkpoint["max_len"]

    lstm = LSTMModel(len(vocab) + 2, len(classes))
    lstm.load_state_dict(checkpoint["state_dict"])
    lstm.eval()

    def predict_lstm(text):
        ids = [vocab.get(w, 1) for w in text.split()[:max_len]]
        length = max(len(ids), 1)
        ids = ids + [0] * (max_len - len(ids))
        with torch.no_grad():
            output = lstm(torch.tensor([ids]), torch.tensor([length]))
        return torch.softmax(output[0], dim=0).numpy()

    models["lstm"] = predict_lstm


# ---------- FastText (the real fasttext library, saved by fasttext_model.py) ----------
# It was trained on lowercase text without the other cleaning steps, so it gets the raw text
RAW_TEXT = {"fasttext"}

if Path("fasttext_model.bin").exists():
    import fasttext

    ft = fasttext.load_model("fasttext_model.bin")
    ft_index = {c.replace(" ", "_"): i for i, c in enumerate(classes)}

    def predict_fasttext(text):
        text = " ".join(text.lower().split())
        labels, probs = ft.predict(text, k=len(classes))
        scores = np.zeros(len(classes))
        for label, p in zip(labels, probs):
            scores[ft_index[label.replace("__label__", "").lstrip("_")]] = p
        return scores

    models["fasttext"] = predict_fasttext


# ---------- Pages ----------
PAGES = ["analyzer", "categories", "dashboard", "comparison", "methodology"]


@app.route("/")
def home():
    return send_from_directory("static", "index.html")


@app.route("/<page>")
def page(page):
    if page in PAGES:
        return send_from_directory("static", page + ".html")
    return "Page not found", 404


# ---------- API ----------
@app.route("/api/models")
def list_models():
    return jsonify(list(models))


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    name = data.get("model", "svm")

    if not text:
        return jsonify({"error": "text is required"}), 400
    if name not in models:
        return jsonify({"error": f"model '{name}' is not available", "available": list(models)}), 400

    probs = models[name](text if name in RAW_TEXT else clean_text(text))
    order = np.argsort(probs)[::-1]

    return jsonify({
        "model": name,
        "category": classes[order[0]],
        "confidence": round(float(probs[order[0]]), 4),
        "scores": {classes[i]: round(float(probs[i]), 4) for i in order},
    })


@app.route("/api/results")
def results():
    files = sorted(Path("results").glob("*.json"))
    return jsonify([json.loads(f.read_text()) for f in files])


def analysis_file(name):
    path = Path("analysis") / name
    if not path.exists():
        return jsonify({"error": "Run python build_analysis.py first"}), 404
    return jsonify(json.loads(path.read_text()))


@app.route("/api/stats")
def stats():
    return analysis_file("stats.json")


@app.route("/api/clusters")
def clusters():
    return analysis_file("clusters.json")


if __name__ == "__main__":
    print("Loaded models:", list(models))
    app.run(debug=False)
