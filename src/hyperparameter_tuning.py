import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

df = pd.read_csv("../data/processed/cleaned_training.csv")

print("\nDataset Loaded Successfully")
print("Dataset Shape:", df.shape)


X = df.drop("prognosis", axis=1)

y = df["prognosis"]

encoder = LabelEncoder()

y = encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

rf = RandomForestClassifier(
    random_state=42
)

param_grid = {

    "n_estimators": [100, 200],

    "max_depth": [10, 20, None],

    "min_samples_split": [2, 5, 10],

    "min_samples_leaf": [1, 2, 4]
}


grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
    verbose=2
)

print("\nHyperparameter Tuning Started...\n")

grid_search.fit(X_train, y_train)

print("\nBest Parameters:\n")

print(grid_search.best_params_)

print("\nBest Cross Validation Accuracy:\n")

print(grid_search.best_score_)


best_model = grid_search.best_estimator_

y_pred = best_model.predict(X_test)

test_accuracy = best_model.score(
    X_test,
    y_test
)

print("\nTesting Accuracy:\n")

print(test_accuracy)

print("\nClassification Report:\n")

print(classification_report(
    y_test,
    y_pred
))

cm = confusion_matrix(
    y_test,
    y_pred
)

plt.figure(figsize=(10,8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Tuned Random Forest Confusion Matrix")

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.tight_layout()

plt.show()

joblib.dump(
    best_model,
    "../models/tuned_random_forest.pkl"
)

print("\nTuned model saved successfully.")