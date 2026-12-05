import pandas as pd

df = pd.read_csv("dataset/Resume/Resume.csv")

print("=" * 50)
print("Columns:")
print(df.columns)

print("\nShape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())