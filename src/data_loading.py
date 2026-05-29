import pandas as pd

train_df=pd.read_csv("data/Training.csv")
test_df=pd.read_csv("data/Testing.csv")

print("Training Shape:",train_df.shape)
print("Testing Shape:",test_df.shape)

print("\nColumns:\n")
print(train_df.columns)

print("\nFirst 5 Rows:\n")
print(train_df.head())