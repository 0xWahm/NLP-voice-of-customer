from sklearn.svm import LinearSVC
from sklearn.model_selection import GridSearchCV

from evaluate import train_and_evaluate
from preprocessing import load_processed

X_train, X_test, y_train, y_test, classes = load_processed()

# pick C with cross-validation on the training data only
grid = GridSearchCV(LinearSVC(random_state=42), {"C": [0.1, 0.3, 1, 3]},
                    cv=3, scoring="f1_macro", n_jobs=-1)
grid.fit(X_train, y_train)

model = LinearSVC(C=grid.best_params_["C"], random_state=42)
train_and_evaluate(model, "svm", X_train, y_train, X_test, y_test, classes)
