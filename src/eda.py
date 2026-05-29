import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/processed/cleaned_training.csv")

import os
os.makedirs("reports", exist_ok=True)


plt.figure(figsize=(15,8))

sns.countplot(
    y=df["prognosis"],
    order=df["prognosis"].value_counts().index
)

plt.title("Disease Distribution")
plt.xlabel("Count")
plt.ylabel("Disease")

plt.tight_layout()

plt.savefig("reports/disease_distribution.png")

plt.show()


symptom_counts = df.drop("prognosis", axis=1).sum()

top_symptoms = symptom_counts.sort_values(ascending=False).head(20)

plt.figure(figsize=(12,8))

sns.barplot(
    x=top_symptoms.values,
    y=top_symptoms.index
)

plt.title("Top 20 Most Common Symptoms")

plt.tight_layout()

plt.savefig("reports/top_symptoms.png")

plt.show()

print("\nEDA completed successfully.")