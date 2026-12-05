import joblib
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------
# Load Saved Model
# ----------------------------
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

# ----------------------------
# Sample Resume
# ----------------------------
resume = """
Python
SQL
Java
Git
HTML
CSS
Machine Learning
"""

# ----------------------------
# Sample Job Description
# ----------------------------
job_description = """
Looking for a Machine Learning Engineer.

Required Skills:
Python
Machine Learning
Deep Learning
SQL
Docker
AWS
Git
"""

# ----------------------------
# Convert Text to TF-IDF Vectors
# ----------------------------
resume_vector = vectorizer.transform([resume])
job_vector = vectorizer.transform([job_description])

# ----------------------------
# Calculate Similarity
# ----------------------------
similarity = cosine_similarity(resume_vector, job_vector)[0][0]

match_percentage = round(similarity * 100, 2)

print("=" * 50)
print("Resume Match Percentage:", match_percentage, "%")
print("=" * 50)

# ----------------------------
# Skill Extraction
# ----------------------------
skills = [
    "python",
    "java",
    "sql",
    "machine learning",
    "deep learning",
    "docker",
    "aws",
    "git",
    "html",
    "css",
    "javascript",
    "react",
    "nodejs",
    "mongodb",
    "flask",
    "django"
]

resume_lower = resume.lower()
job_lower = job_description.lower()

matched = []
missing = []

for skill in skills:
    if skill in job_lower:
        if skill in resume_lower:
            matched.append(skill)
        else:
            missing.append(skill)

print("\nMatched Skills")
for skill in matched:
    print("✔", skill)

print("\nMissing Skills")
for skill in missing:
    print("❌", skill)