def generate_coach_feedback(match, matched, missing, predicted_role):

    feedback = []

    # Overall feedback
    if match >= 80:
        feedback.append(
            "🎉 Excellent! Your resume closely matches the job description."
        )

    elif match >= 60:
        feedback.append(
            "👍 Good resume. A few improvements can significantly increase your chances."
        )

    else:
        feedback.append(
            "⚠ Your resume needs improvement for this specific role."
        )

    # Strengths
    if len(matched) >= 5:
        feedback.append(
            "✅ Strong technical skill alignment with the job."
        )

    # Missing Skills
    if missing:
        feedback.append(
            f"📌 Focus on learning: {', '.join(missing)}."
        )

    # Role Advice
    feedback.append(
        f"🎯 Your profile is best suited for: {predicted_role}."
    )

    # Estimated future score
    future_score = min(match + len(missing) * 5, 95)

    feedback.append(
        f"🚀 After learning the missing skills, your estimated match could improve to approximately {future_score:.0f}%."
    )

    return feedback