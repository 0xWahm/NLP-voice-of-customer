from preprocessing import load_processed
from evaluate import save_results
from sklearn.linear_model import LogisticRegression
import time
import joblib
from pathlib import Path


X_train, X_test, y_train, y_test, classes = load_processed()


model = LogisticRegression(
max_iter=1000,
C=1.0,
random_state=42
)



start = time.time()

model.fit(X_train, y_train)

train_time = time.time() - start


y_pred = model.predict(X_test)



result = save_results(

"logistic_regression",
y_test,
y_pred,
train_time,
classes

)



Path("models").mkdir(exist_ok=True)
joblib.dump(
model,
"models/logistic_regression.joblib"

)


print("\nLogistic Regression Results:")
print(result)