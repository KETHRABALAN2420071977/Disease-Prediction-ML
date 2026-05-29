import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("../data/processed/cleaned_training.csv")

X = df.drop("prognosis", axis=1)
y = df["prognosis"]

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

model = RandomForestClassifier()

model.fit(X, y_encoded)

print("Model Trained Successfully")

joblib.dump(model, "../models/disease_model.pkl")

joblib.dump(encoder, "../models/label_encoder.pkl")

print("Model + Encoder Saved Successfully")