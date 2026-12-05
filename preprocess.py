import pandas as pd
import re
from bs4 import BeautifulSoup
import nltk
from nltk.corpus import stopwords

# Download stopwords (first time only)
nltk.download("stopwords")

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("dataset/Resume/Resume.csv")

print("Dataset Loaded Successfully!")
print(df.shape)

# -----------------------------
# Keep only useful columns
# -----------------------------
df = df[["Resume_str", "Category"]]

# -----------------------------
# Text Cleaning Function
# -----------------------------
def clean_resume(text):

    # Convert to string
    text = str(text)

    # Remove HTML tags
    text = BeautifulSoup(text, "html.parser").get_text()

    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove punctuation & numbers
    text = re.sub(r"[^a-zA-Z ]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    # Remove stopwords
    stop_words = set(stopwords.words("english"))

    words = [
        word
        for word in text.split()
        if word not in stop_words
    ]

    return " ".join(words)

# -----------------------------
# Apply Cleaning
# -----------------------------
df["Clean_Resume"] = df["Resume_str"].apply(clean_resume)

# -----------------------------
# Save Dataset
# -----------------------------
df.to_csv("dataset/clean_resume.csv", index=False)

print("\nCleaning Completed Successfully!")

print(df.head())