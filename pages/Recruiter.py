import streamlit as st
import joblib
import hashlib
import pandas as pd

from sklearn.metrics.pairwise import cosine_similarity
from utils import extract_pdf_text, extract_docx_text


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI Recruiter Dashboard",
    page_icon="🏢",
    layout="wide"
)


# =====================================================
# LOAD ML MODELS
# =====================================================

vectorizer = joblib.load(
    "models/tfidf_vectorizer.pkl"
)

role_model = joblib.load(
    "models/role_model.pkl"
)

role_vectorizer = joblib.load(
    "models/role_vectorizer.pkl"
)

label_encoder = joblib.load(
    "models/label_encoder.pkl"
)


# =====================================================
# TITLE
# =====================================================

st.title("🏢 AI Recruiter Dashboard")

st.write("""
Welcome to the AI Recruiter Dashboard.

This dashboard allows recruiters to:

- 📂 Upload multiple resumes
- 📄 Paste a job description
- 🤖 Analyze candidates using Machine Learning
- 📊 Rank candidates
- 🎯 Shortlist suitable applicants
- 🔍 Check resume quality
""")


# =====================================================
# REQUIRED SDE SKILLS
# =====================================================

required_skills = [
    "python",
    "java",
    "data structures",
    "algorithms",
    "problem solving",
    "object oriented programming",
    "sql",
    "dbms",
    "rest api",
    "backend development",
    "git",
    "github",
    "javascript",
    "react"
]


# =====================================================
# JOB DESCRIPTION
# =====================================================

job_description = st.text_area(
    "📄 Paste Job Description",
    height=250
)


# IMPORTANT:
# This is defined OUTSIDE the Analyze button.
job_lower = job_description.lower()


# =====================================================
# UPLOAD RESUMES
# =====================================================

uploaded_files = st.file_uploader(
    "📂 Upload Candidate Resumes",
    type=["pdf", "docx"],
    accept_multiple_files=True
)


# =====================================================
# ANALYZE BUTTON
# =====================================================

if st.button("🔍 Analyze Candidates"):

    # -------------------------------------------------
    # VALIDATION
    # -------------------------------------------------

    if not uploaded_files:

        st.warning(
            "Please upload at least one resume."
        )

        st.stop()


    if not job_description.strip():

        st.warning(
            "Please paste a job description."
        )

        st.stop()


    # -------------------------------------------------
    # CLEAR OLD RESULTS
    # -------------------------------------------------

    results = []

    st.session_state.pop(
        "results_df",
        None
    )


    # =================================================
    # REMOVE DUPLICATE FILES
    # =================================================

    unique_files = []

    seen_hashes = set()

    for file in uploaded_files:

        file_bytes = file.getvalue()

        file_hash = hashlib.md5(
            file_bytes
        ).hexdigest()

        if file_hash not in seen_hashes:

            seen_hashes.add(
                file_hash
            )

            unique_files.append(
                file
            )


    # =================================================
    # JOB VECTOR
    # =================================================

    job_vector = vectorizer.transform(
        [job_description]
    )


    # =================================================
    # PROCESS EACH RESUME
    # =================================================

    for file in unique_files:

        # -------------------------------------------------
        # EXTRACT RESUME TEXT
        # -------------------------------------------------

        if file.name.lower().endswith(".pdf"):

            resume = extract_pdf_text(
                file
            )

        else:

            resume = extract_docx_text(
                file
            )


        if resume is None:

            resume = ""


        resume = str(resume)

        resume_lower = resume.lower()


        # =================================================
        # TF-IDF SIMILARITY
        # =================================================

        resume_vector = vectorizer.transform(
            [resume]
        )

        similarity = cosine_similarity(
            resume_vector,
            job_vector
        )[0][0]

        base_match = similarity * 100


        # =================================================
        # SKILL MATCHING
        # =================================================

        matched = []

        missing = []


        for skill in required_skills:

            if skill in job_lower:

                if skill in resume_lower:

                    matched.append(
                        skill
                    )

                else:

                    missing.append(
                        skill
                    )


        # =================================================
        # SKILL SCORE
        # =================================================

        total_required_skills = (
            len(matched)
            +
            len(missing)
        )


        if total_required_skills > 0:

            skill_score = (
                len(matched)
                /
                total_required_skills
            ) * 100

        else:

            skill_score = 0


        # =================================================
        # FINAL MATCH SCORE
        # =================================================

        match = round(
            (0.30 * base_match)
            +
            (0.70 * skill_score),
            2
        )


        # =================================================
        # ROLE PREDICTION
        # =================================================

        role_vector = (
            role_vectorizer.transform(
                [resume]
            )
        )


        predicted_role = (
            role_model.predict(
                role_vector
            )
        )


        role = (
            label_encoder.inverse_transform(
                predicted_role
            )[0]
        )


        # =================================================
        # ATS SCORE
        # =================================================

        ats = 0


        # Resume length
        if len(resume.split()) >= 250:

            ats += 15


        # Skill alignment
        ats += skill_score * 0.50


        # Resume/JD similarity
        ats += match * 0.25


        # GitHub
        if "github" in resume_lower:

            ats += 5


        # LinkedIn
        if "linkedin" in resume_lower:

            ats += 5


        # Projects
        if "project" in resume_lower:

            ats += 5


        # Internship / Experience
        if (
            "internship" in resume_lower
            or
            "experience" in resume_lower
        ):

            ats += 5


        ats = min(
            round(ats, 2),
            100
        )


        # =================================================
        # HIRING RECOMMENDATION
        # =================================================

        if ats >= 65:

            recommendation = "🟢 Hire"

        elif ats >= 50:

            recommendation = "🟡 Interview"

        elif ats >= 35:

            recommendation = "🟠 Consider"

        else:

            recommendation = "🔴 Reject"


        # =================================================
        # SAVE CANDIDATE
        # =================================================

        results.append({

            "Candidate": file.name,

            "Match %": match,

            "Resume": resume,

            "ATS Score": ats,

            "Predicted Role": role,

            "Recommendation": recommendation

        })


    # =================================================
    # SORT ALL CANDIDATES
    # =================================================

    results = sorted(
        results,
        key=lambda x: x["Match %"],
        reverse=True
    )


    # =================================================
    # CREATE DATAFRAME
    # =================================================

    df = pd.DataFrame(
        results
    )


    # =================================================
    # SAVE DATAFRAME
    # =================================================

    st.session_state[
        "results_df"
    ] = df


    st.success(
        f"✅ Successfully analyzed "
        f"{len(df)} unique candidate(s)."
    )


# =====================================================
# DISPLAY RESULTS
# =====================================================

if "results_df" in st.session_state:

    df = st.session_state[
        "results_df"
    ]


    # =================================================
    # DASHBOARD SUMMARY
    # =================================================

    total_candidates = len(df)


    average_match = round(
        df["Match %"].mean(),
        2
    )


    average_ats = round(
        df["ATS Score"].mean(),
        2
    )


    col1, col2, col3 = st.columns(3)


    with col1:

        st.metric(
            "👥 Total Candidates",
            total_candidates
        )


    with col2:

        st.metric(
            "📈 Average Match",
            f"{average_match}%"
        )


    with col3:

        st.metric(
            "📊 Average ATS",
            f"{average_ats}%"
        )


    # =================================================
    # HIRING COUNTS
    # =================================================

    hire = len(
        df[
            df["Recommendation"]
            == "🟢 Hire"
        ]
    )


    interview = len(
        df[
            df["Recommendation"]
            == "🟡 Interview"
        ]
    )


    consider = len(
        df[
            df["Recommendation"]
            == "🟠 Consider"
        ]
    )


    reject = len(
        df[
            df["Recommendation"]
            == "🔴 Reject"
        ]
    )


    col1, col2, col3, col4 = st.columns(4)


    with col1:

        st.metric(
            "🟢 Hire",
            hire
        )


    with col2:

        st.metric(
            "🟡 Interview",
            interview
        )


    with col3:

        st.metric(
            "🟠 Consider",
            consider
        )


    with col4:

        st.metric(
            "🔴 Reject",
            reject
        )


    # =================================================
    # FILTER
    # =================================================

    filter_option = st.selectbox(
        "🔎 Filter Candidates",

        [
            "All",
            "🟢 Hire",
            "🟡 Interview",
            "🟠 Consider",
            "🔴 Reject"
        ]
    )


    if filter_option == "All":

        filtered_df = df

    else:

        filtered_df = df[
            df["Recommendation"]
            == filter_option
        ]


    # =================================================
    # CANDIDATE RANKING
    # =================================================

    st.subheader(
        "🏆 Candidate Ranking"
    )


    if filtered_df.empty:

        st.info(
            f"No candidates found for "
            f"{filter_option}."
        )

    else:

        st.dataframe(

            filtered_df[
                [
                    "Candidate",
                    "Match %",
                    "ATS Score",
                    "Predicted Role",
                    "Recommendation"
                ]
            ],

            use_container_width=True,

            hide_index=True

        )


    # =================================================
    # DOWNLOAD REPORT
    # =================================================

    csv = df.to_csv(
        index=False
    ).encode("utf-8")


    st.download_button(

        label="📥 Download Candidate Report",

        data=csv,

        file_name="candidate_ranking.csv",

        mime="text/csv"

    )


    # =================================================
    # CANDIDATE DETAILS
    # =================================================

    st.subheader(
        "📄 Candidate Details"
    )


    # Use filtered candidates here
    candidate_list = (
        filtered_df["Candidate"]
        .tolist()
    )


    if not candidate_list:

        st.info(
            "No candidate is available "
            "for this filter."
        )

    else:

        candidate = st.selectbox(
            "Select Candidate",
            candidate_list
        )


        selected = df[
            df["Candidate"]
            == candidate
        ].iloc[0]


        # =================================================
        # CANDIDATE INFORMATION
        # =================================================

        st.write(
            "### Candidate Information"
        )


        st.write(
            f"**Candidate:** "
            f"{selected['Candidate']}"
        )


        st.write(
            f"**Predicted Role:** "
            f"{selected['Predicted Role']}"
        )


        st.write(
            f"**Resume Match:** "
            f"{selected['Match %']}%"
        )


        st.write(
            f"**ATS Score:** "
            f"{selected['ATS Score']}%"
        )


        st.write(
            f"**Recommendation:** "
            f"{selected['Recommendation']}"
        )


        # =================================================
        # SKILL ANALYSIS
        # =================================================

        st.subheader(
            "🧠 Skill Analysis"
        )


        selected_resume = (
            selected["Resume"]
            .lower()
        )


        matched_skills = []

        missing_skills = []


        for skill in required_skills:

            if skill in job_lower:

                if skill in selected_resume:

                    matched_skills.append(
                        skill
                    )

                else:

                    missing_skills.append(
                        skill
                    )


        col1, col2 = st.columns(2)


        with col1:

            st.write(
                "### ✅ Matched Skills"
            )


            if matched_skills:

                for skill in matched_skills:

                    st.write(
                        f"✔ {skill.title()}"
                    )

            else:

                st.write(
                    "No required skills detected."
                )


        with col2:

            st.write(
                "### ❌ Missing Skills"
            )


            if missing_skills:

                for skill in missing_skills:

                    st.write(
                        f"✖ {skill.title()}"
                    )

            else:

                st.write(
                    "No major missing skills detected."
                )


        # =================================================
        # RESUME QUALITY CHECK
        # =================================================

        st.subheader(
            "🚩 Resume Quality Check"
        )


        resume_text = (
            selected["Resume"]
            .lower()
        )


        issues = []


        # Email
        if "@" not in resume_text:

            issues.append(
                "❌ Email address not found"
            )


        # Phone
        if not any(
            char.isdigit()
            for char in resume_text
        ):

            issues.append(
                "❌ Phone number not found"
            )


        # GitHub
        if "github" not in resume_text:

            issues.append(
                "⚠ GitHub profile missing"
            )


        # LinkedIn
        if "linkedin" not in resume_text:

            issues.append(
                "⚠ LinkedIn profile missing"
            )


        # Projects
        if "project" not in resume_text:

            issues.append(
                "⚠ Projects section missing"
            )


        # Certifications
        if (
            "certificate" not in resume_text
            and
            "certification" not in resume_text
        ):

            issues.append(
                "⚠ Certifications section missing"
            )


        # Resume length
        if len(
            resume_text.split()
        ) < 250:

            issues.append(
                "⚠ Resume is too short"
            )


        # Display quality issues
        if issues:

            for issue in issues:

                st.write(issue)

        else:

            st.success(
                "✅ Resume passed all quality checks."
            )