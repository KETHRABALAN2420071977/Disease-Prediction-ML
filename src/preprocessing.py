import pandas as pd

train_df = pd.read_csv("data/Training.csv")

print("Before Cleaning:", train_df.shape)

train_df.drop(columns=["Unnamed: 133"], inplace=True)

print("\nMissing Values:\n")
print(train_df.isnull().sum())

print("\nAfter Cleaning:", train_df.shape)

print("\nDuplicate Rows:", train_df.duplicated().sum())

train_df.drop_duplicates(inplace=True)

print("\nShape After Removing Duplicates:", train_df.shape)

train_df.to_csv("data/processed/cleaned_training.csv", index=False)

print("\nCleaned dataset saved successfully.")