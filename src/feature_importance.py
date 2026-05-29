import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("../data/processed/cleaned_training.csv")

print("Dataset Loaded")

X = df.drop("prognosis", axis=1)
y = df["prognosis"]

encoder = LabelEncoder()
y = encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    random_state=42
)

model.fit(X_train, y_train)

print("Model Trained")

importance = model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 20 Important Features:\n")
print(feature_importance.head(20))

plt.figure(figsize=(12, 8))

plt.barh(
    feature_importance["Feature"][:20],
    feature_importance["Importance"][:20]
)

plt.xlabel("Importance Score")
plt.ylabel("Symptoms")
plt.title("Top 20 Important Symptoms")

plt.gca().invert_yaxis()

plt.tight_layout()
plt.show()