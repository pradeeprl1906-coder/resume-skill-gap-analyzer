import pandas as pd

df = pd.read_csv("dataset/clean_resume.csv")

print(df["Category"].value_counts())