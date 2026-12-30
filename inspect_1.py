
import pandas as pd

data = pd.read_csv("data/email.csv")

print("Dataset shape:", data.shape)

print("\nLabel counts:")
print(data["label"].value_counts(dropna=False))

print("\nMissing values:")
print(data.isnull().sum())

print("\nSample spam email:")
print(data[data["label"] == "Spam"]["text"].iloc[0][:500])

print("\nSample ham email:")
print(data[data["label"] == "Ham"]["text"].iloc[0][:500])

print("\nSample unlabeled records:")
print(data[data["label"].isnull()].head(5))
