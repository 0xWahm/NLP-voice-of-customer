# Voice of the Customer

A website that classifies customer complaints into product categories, compares several machine learning models, and groups similar complaints with clustering.

## What it does
- **Complaint Analyzer**: paste a complaint, pick a model, get the predicted category with confidence scores
- **Categories**: the 4 classes, plus groups of similar complaints found with K-Means
- **Analytics Dashboard**: dataset statistics and most common issues
- **Model Comparison**: accuracy, precision, recall, F1, training time and confusion matrices for every model
- **Dataset & Methodology**: how the data was built and processed

## Data
[CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/) (narratives archive, September 2023 to March 2024).
Only complaints with a written narrative are used, in four classes: **Bank Account, Credit Card, Credit Reporting, Debt Collection**.
Balanced to 12,000 per class (48,000 total) and split 80/20 (38,400 train / 9,600 test, stratified).

## Models
Naive Bayes, Logistic Regression, SVM (LinearSVC), FastText, bidirectional LSTM (PyTorch).
All are evaluated on the same untouched test set with the same metrics (`evaluate.py`). Tuning uses cross-validation or a validation split on the training data only.

## Results
Fill from the Model Comparison page.

| Model | Accuracy | Macro F1 |
|---|---|---|
| Naive Bayes | | |
| Logistic Regression | | |
| SVM | | |
| FastText | | |
| LSTM | | |

All models stop at about 89%. Most errors are between Credit Reporting and Debt Collection, because many complaints mention both, so the limit comes from overlapping labels rather than the model.

## Run it
```
pip install pandas scikit-learn joblib nltk flask torch fasttext "numpy<2"

python build_dataset.py CCDB_Export_5_September_2023_through_March_2024.zip
python preprocessing.py
python naive_bayes.py
python logistic_regression.py
python model_svm.py
python model_lstm.py
python fasttext_model.py
python build_analysis.py
python app.py
```
Then open http://127.0.0.1:5000

## Files
| File | Purpose |
|---|---|
| `build_dataset.py` | builds `train.csv` and `test.csv` from the CFPB zip |
| `preprocessing.py` | text cleaning, TF-IDF, label encoding |
| `evaluate.py` | shared metrics, report and results file |
| `naive_bayes.py`, `logistic_regression.py`, `model_svm.py`, `model_lstm.py`, `fasttext_model.py` | one script per model |
| `build_analysis.py` | statistics and clustering for the Categories and Dashboard pages |
| `error_analysis.py` | looks at the SVM's mistakes |
| `app.py` and `static/` | Flask backend and the 6-page website |
