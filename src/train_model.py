import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

from sklearn.metrics import (
    confusion_matrix,
    classification_report
)

# Create folders
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# Load dataset
df = pd.read_csv("data/processed/cleaned_training.csv")

print("\nDataset Shape:", df.shape)

# Features and target
X = df.drop("prognosis", axis=1)
y = df["prognosis"]

# Label encoding
encoder = LabelEncoder()
y = encoder.fit_transform(y)

# Save encoder
joblib.dump(encoder, "models/label_encoder.pkl")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Feature scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Save scaler
joblib.dump(scaler, "models/scaler.pkl")

# Models
models = {

    "Logistic Regression": LogisticRegression(
        max_iter=1000
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        random_state=42
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=5
    ),

    "Naive Bayes": GaussianNB(),

    "SVM": SVC(
        kernel="rbf"
    )
}

results = []

print("\n==============================")
print("MODEL TRAINING STARTED")
print("==============================\n")

# Train models
for name, model in models.items():

    # Train
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)

    # Accuracy
    train_accuracy = model.score(X_train, y_train)
    test_accuracy = model.score(X_test, y_test)

    # Cross validation
    cv_scores = cross_val_score(
        model,
        X,
        y,
        cv=5
    )

    cv_mean = cv_scores.mean()

    # Save results
    results.append([
        name,
        train_accuracy,
        test_accuracy,
        cv_mean
    ])

    print(f"MODEL: {name}")

    print(f"Training Accuracy: {train_accuracy:.4f}")

    print(f"Testing Accuracy: {test_accuracy:.4f}")

    print(f"Cross Validation Accuracy: {cv_mean:.4f}")

    print("\nClassification Report:\n")

    print(classification_report(
        y_test,
        y_pred
    ))

    print("-" * 60)

# Results dataframe
results_df = pd.DataFrame(
    results,
    columns=[
        "Model",
        "Training Accuracy",
        "Testing Accuracy",
        "Cross Validation Accuracy"
    ]
)

# Sort by testing accuracy
results_df = results_df.sort_values(
    by="Testing Accuracy",
    ascending=False
)

print("\n==============================")
print("MODEL COMPARISON")
print("==============================\n")

print(results_df)

# Save results
results_df.to_csv(
    "reports/model_results.csv",
    index=False
)

# Save best model
best_model_name = results_df.iloc[0]["Model"]

best_model = models[best_model_name]

joblib.dump(
    best_model,
    "models/best_model.pkl"
)

print(f"\nBest Model Saved: {best_model_name}")

# Plot comparison
x = np.arange(len(results_df["Model"]))

width = 0.25

plt.figure(figsize=(14,7))

plt.bar(
    x - width,
    results_df["Training Accuracy"],
    width,
    label="Training Accuracy"
)

plt.bar(
    x,
    results_df["Testing Accuracy"],
    width,
    label="Testing Accuracy"
)

plt.bar(
    x + width,
    results_df["Cross Validation Accuracy"],
    width,
    label="Cross Validation Accuracy"
)

plt.xticks(
    x,
    results_df["Model"],
    rotation=15
)

plt.ylabel("Accuracy")

plt.ylim(0, 1.1)

plt.title("Model Performance Comparison")

plt.legend()

plt.tight_layout()

plt.savefig(
    "reports/model_comparison.png"
)

plt.show()

# Confusion matrix
best_model.fit(X_train, y_train)

y_pred_best = best_model.predict(X_test)

cm = confusion_matrix(
    y_test,
    y_pred_best
)

plt.figure(figsize=(10,8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title(
    f"Confusion Matrix - {best_model_name}"
)

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.tight_layout()

plt.savefig(
    "reports/confusion_matrix.png"
)

plt.show()

print("\nAll reports generated successfully.")
