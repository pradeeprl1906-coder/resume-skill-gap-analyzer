from ai_coach import generate_coach_feedback
import streamlit as st
import joblib
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# Load Model
# -----------------------------
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
role_model = joblib.load("models/role_model.pkl")
role_vectorizer = joblib.load("models/role_vectorizer.pkl")
label_encoder = joblib.load("models/label_encoder.pkl")
# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="AI Resume Skill Gap Analyzer",
    page_icon="📄",
    layout="wide"
)

st.title("📄 AI Resume Skill Gap Analyzer")
st.write("Compare a resume with a job description using Machine Learning.")
st.sidebar.title("👤 User Mode")

mode = st.sidebar.radio(
    "Select User",
    ["Job Seeker", "Recruiter"]
)


# -----------------------------
# Inputs
# -----------------------------
from utils import extract_pdf_text, extract_docx_text

uploaded_file = st.file_uploader(
    "Upload Resume",
    type=["pdf", "docx"]
)

resume = ""

if uploaded_file is not None:

    if uploaded_file.name.endswith(".pdf"):
        resume = extract_pdf_text(uploaded_file)

    elif uploaded_file.name.endswith(".docx"):
        resume = extract_docx_text(uploaded_file)

    st.success("Resume Uploaded Successfully!")

    with st.expander("Preview Resume"):
        st.write(resume[:1500])

job_description = st.text_area(
    "Paste Job Description",
    height=250
)

# -----------------------------
# Skills List
# -----------------------------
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
    "django",
    "tensorflow",
    "pytorch",
    "linux",
    "kubernetes"
]

# -----------------------------
# Analyze
# -----------------------------
if st.button("Analyze Resume"):

    if resume.strip() == "" or job_description.strip() == "":
        st.warning("Please enter both Resume and Job Description.")
    else:

        resume_vector = vectorizer.transform([resume])
        job_vector = vectorizer.transform([job_description])

        similarity = cosine_similarity(
            resume_vector,
            job_vector
        )[0][0]

        match = round(similarity * 100, 2)

        role_vector = role_vectorizer.transform([resume])

        predicted_role = role_model.predict(role_vector)

        predicted_role = label_encoder.inverse_transform(predicted_role)[0]

        st.subheader("🎯 Predicted Role")

        st.success(predicted_role)

        st.subheader("Resume Match")

        st.progress(min(int(match), 100))
        st.success(f"{match}% Match")
        ats_score = min(match + 10, 100)

        st.subheader("📊 ATS Score")

        st.progress(int(ats_score))

        st.success(f"{ats_score:.2f}%")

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

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("✅ Matched Skills")
            if matched:
                for skill in matched:
                    st.write("✔", skill)
            else:
                st.write("No matching skills found.")

        with col2:
            st.subheader("❌ Missing Skills")
            if missing:
                for skill in missing:
                    st.write("✖", skill)
            else:
                st.write("No missing skills.")
        strength = 0

# Resume length
        if len(resume.split()) > 250:
           strength += 30

# Matching skills
        strength += len(matched) * 8

# Resume Match
        strength += int(match * 0.3)

        strength = min(strength, 100)

        st.subheader("💪 Resume Strength")

        st.progress(strength)

        st.success(f"{strength}/100")

        st.subheader("💡 AI Career Recommendations")

# General recommendation
        if match >= 80:
           st.success("Excellent Resume Match! Your profile is well aligned with this role.")
        elif match >= 60:
           st.info("Good Resume. Improving a few missing skills will make your profile stronger.")
        else:
            st.warning("Customize your resume and improve the missing skills before applying.")

           

    # Role-based recommendations
        st.subheader("🎯 Recommendations Based on Predicted Role")

        if predicted_role.upper() == "HR":
          st.write("📚 Learn HR Analytics")
          st.write("📚 Learn Recruitment & Talent Acquisition")
          st.write("📚 Learn Excel and Power BI")

        elif predicted_role.upper() == "ENGINEERING":
           st.write("📚 Practice Data Structures & Algorithms")
           st.write("📚 Learn System Design")
           st.write("📚 Learn Cloud Computing")

        elif predicted_role.upper() == "DATA SCIENCE":
           st.write("📚 Advanced Machine Learning")
           st.write("📚 Deep Learning")
           st.write("📚 MLOps")
           st.write("📚 Statistics")

        elif predicted_role.upper() == "INFORMATION-TECHNOLOGY":
           st.write("📚 Computer Networks")
           st.write("📚 Linux")
           st.write("📚 AWS")
           st.write("📚 Docker")

        elif predicted_role.upper() == "WEB DESIGNING":
           st.write("📚 React")
           st.write("📚 Node.js")
           st.write("📚 MongoDB")
           st.write("📚 REST APIs")

        if missing:
           st.subheader("📌 Missing Skill Recommendations")

        for skill in missing:
            st.write(f"✅ Learn **{skill.title()}**")
        st.subheader("🤖 AI Resume Coach")

        coach_feedback = generate_coach_feedback(
              match,
              matched,
              missing,
              predicted_role
)

        for item in coach_feedback:
          st.write(item)
        