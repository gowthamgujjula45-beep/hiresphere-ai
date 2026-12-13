
from .skill_extractor import extract_skills


# Skills required for different job roles
JOB_SKILLS = {
    "Python Developer": [
        "Python",
        "SQL",
        "GitHub",
        "Problem Solving",
        "Communication",
        "JavaScript",
        "HTML",
        "CSS"
    ],

    "Data Analyst": [
        "Python",
        "SQL",
        "Excel",
        "Power BI",
        "Tableau",
        "Data Analysis",
        "Communication"
    ],

    "Machine Learning Engineer": [
        "Python",
        "SQL",
        "Machine Learning",
        "Deep Learning",
        "Artificial Intelligence",
        "NumPy",
        "Pandas",
        "TensorFlow",
        "PyTorch"
    ],

    "Data Scientist": [
        "Python",
        "SQL",
        "Machine Learning",
        "Deep Learning",
        "Data Analysis",
        "Data Science",
        "NumPy",
        "Pandas",
        "Statistics"
    ],

    "Accountant": [
        "Accounting",
        "Financial Reporting",
        "Financial Analysis",
        "Excel",
        "Budgeting",
        "Auditing",
        "Taxation",
        "Bookkeeping"
    ]
}


def detect_skill_gap(resume_text, target_role):

    # Extract skills from resume
    extracted_skills = extract_skills(resume_text)

    # Convert extracted skills into a single list
    candidate_skills = []

    for category, skills in extracted_skills.items():
        candidate_skills.extend(skills)

    # Convert skills to lowercase for comparison
    candidate_skills = {
        skill.lower() for skill in candidate_skills
    }

    required_skills = JOB_SKILLS[target_role]

    matched_skills = []
    missing_skills = []

    for skill in required_skills:

        if skill.lower() in candidate_skills:
            matched_skills.append(skill)
        else:
            missing_skills.append(skill)

    total_required = len(required_skills)
    total_matched = len(matched_skills)

    match_percentage = (
        total_matched / total_required
    ) * 100

    return (
        matched_skills,
        missing_skills,
        match_percentage
    )


def display_results(
    target_role,
    matched_skills,
    missing_skills,
    match_percentage
):

    print("\n======================================")
    print("       HIRESPhERE AI")
    print("        SKILL GAP REPORT")
    print("======================================")

    print("\nTarget Job Role:", target_role)

    print("\n========== MATCHED SKILLS ==========")

    if matched_skills:
        for skill in matched_skills:
            print("  +", skill)
    else:
        print("No matching skills found.")

    print("\n========== MISSING SKILLS ==========")

    if missing_skills:
        for skill in missing_skills:
            print("  -", skill)
    else:
        print("No missing skills!")

    print("\n========== SKILL MATCH SCORE ==========")

    print("Skill Match:", round(match_percentage, 2), "%")

    print("\n========== RECOMMENDATIONS ==========")

    if missing_skills:
        print("Recommended skills to learn:")

        for skill in missing_skills:
            print("  ->", skill)
    else:
        print("You have all the listed required skills!")

    print("\nSkill gap analysis completed!")


if __name__ == "__main__":

    print("\nHIRESPhERE AI - SKILL GAP DETECTOR")

    print("\nAvailable Job Roles:")

    roles = list(JOB_SKILLS.keys())

    for index, role in enumerate(roles, start=1):
        print(f"{index}. {role}")

    try:

        choice = int(input("\nSelect your target job role: "))

        if choice < 1 or choice > len(roles):
            raise ValueError("Invalid job role selection.")

        target_role = roles[choice - 1]

        print("\nPaste your resume text below.")
        print("Type END on a new line when finished.\n")

        lines = []

        while True:
            line = input()

            if line.strip().upper() == "END":
                break

            lines.append(line)

        resume_text = "\n".join(lines)

        if not resume_text.strip():
            raise ValueError("Resume text cannot be empty.")

        matched, missing, percentage = detect_skill_gap(
            resume_text,
            target_role
        )

        display_results(
            target_role,
            matched,
            missing,
            percentage
        )

    except ValueError as error:
        print("\nError:", error)
