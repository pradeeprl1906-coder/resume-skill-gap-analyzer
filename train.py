import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer

# -----------------------------
# Load Clean Dataset
# -----------------------------
df = pd.read_csv("dataset/clean_resume.csv")

print("Dataset Loaded Successfully!")

# -----------------------------
# Remove empty resumes
# -----------------------------
df = df.dropna(subset=["Clean_Resume"])

# -----------------------------
# TF-IDF Vectorizer
# -----------------------------
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

resume_vectors = vectorizer.fit_transform(df["Clean_Resume"])

print("TF-IDF Training Completed!")

print("Shape of Resume Vectors:")
print(resume_vectors.shape)

# -----------------------------
# Save Model
# -----------------------------
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

joblib.dump(resume_vectors, "models/resume_vectors.pkl")

joblib.dump(df, "models/resume_dataframe.pkl")

print("\nModels Saved Successfully!")