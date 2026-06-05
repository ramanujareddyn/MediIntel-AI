import pandas as pd

df = pd.read_csv("data/heart.csv")

print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nTarget Distribution:")
print(df["target"].value_counts())
print("\nCorrelation with Target:")
print(
    df.corr(numeric_only=True)["target"]
    .sort_values(ascending=False)
)