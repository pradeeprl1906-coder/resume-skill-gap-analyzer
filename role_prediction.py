import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.svm import LinearSVC

from sklearn.metrics import accuracy_score

# -----------------------------------
# Load Dataset
# -----------------------------------

df = pd.read_csv("dataset/clean_resume.csv")

# Remove rows where resume or category is missing
df = df.dropna(subset=["Clean_Resume", "Category"])

# Convert to string
df["Clean_Resume"] = df["Clean_Resume"].astype(str)

# -----------------------------------
# Features and Labels
# -----------------------------------
print(df.isnull().sum())
print("Dataset Shape:",df.shape)
X = df["Clean_Resume"].fillna("").astype(str)

y = df["Category"].fillna("Unknown")

# -----------------------------------
# Label Encoding
# -----------------------------------

encoder = LabelEncoder()

y = encoder.fit_transform(y)

# -----------------------------------
# TF-IDF
# -----------------------------------

vectorizer = TfidfVectorizer(
    max_features=10000,
    stop_words="english",
    ngram_range=(1, 2),
    sublinear_tf=True,
    min_df=2
)

X = vectorizer.fit_transform(X)

# -----------------------------------
# Train Test Split
# -----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -----------------------------------
# Train Model
# -----------------------------------

model = LinearSVC(random_state=42)

model.fit(X_train, y_train)

# -----------------------------------
# Accuracy
# -----------------------------------

prediction = model.predict(X_test)

accuracy = accuracy_score(y_test, prediction)

print()

print("Accuracy")

print(round(accuracy * 100,2), "%")

# -----------------------------------
# Save
# -----------------------------------

joblib.dump(model,"models/role_model.pkl")

joblib.dump(vectorizer,"models/role_vectorizer.pkl")

joblib.dump(encoder,"models/label_encoder.pkl")

print()

print("Model Saved Successfully!")