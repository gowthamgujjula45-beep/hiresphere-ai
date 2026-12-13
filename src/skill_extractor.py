
import re

SKILL_DATABASE = {
    "Programming": [
        "python", "java", "c++", "c", "javascript",
        "html", "css", "sql", "r programming",
        "php", "typescript"
    ],

    "AI and Data Science": [
        "machine learning", "deep learning",
        "artificial intelligence", "data analysis",
        "data science", "data visualization",
        "numpy", "pandas", "tensorflow",
        "pytorch", "scikit-learn", "nlp",
        "natural language processing"
    ],

    "Tools": [
        "excel", "ms excel", "microsoft excel",
        "power bi", "tableau", "github",
        "microsoft office", "visual studio code",
        "jupyter notebook", "git"
    ],

    "Accounting and Finance": [
        "accounting", "financial reporting",
        "financial analysis", "budgeting",
        "forecasting", "auditing",
        "accounts payable", "accounts receivable",
        "cost control", "reconciliation",
        "journal entries", "financial statements",
        "taxation", "bookkeeping", "payroll",
        "general ledger", "tally"
    ],

    "Business": [
        "project management", "business development",
        "communication", "customer service",
        "leadership", "team management",
        "negotiation", "problem solving",
        "vendor management", "sales",
        "marketing", "business analysis",
        "client relationship management"
    ],

    "Engineering": [
        "autocad", "solidworks", "matlab",
        "electrical engineering", "mechanical engineering",
        "quality control", "maintenance",
        "circuit design", "robotics"
    ],

    "Other Skills": [
        "data entry", "research",
        "time management", "critical thinking",
        "process improvement", "teamwork",
        "adaptability", "documentation"
    ]
}


def extract_skills(resume_text):

    found_skills = {}
    text = resume_text.lower()

    for category, skills in SKILL_DATABASE.items():

        matched = []

        for skill in skills:

            pattern = r"(?<!\w)" + re.escape(skill) + r"(?!\w)"

            if re.search(pattern, text):
                matched.append(skill.title())

        if matched:
            found_skills[category] = sorted(set(matched))

    return found_skills


def display_skills(found_skills):

    print("\n========== EXTRACTED RESUME SKILLS ==========")

    total = 0

    for category, skills in found_skills.items():

        print(f"\n{category}:")

        for skill in skills:
            print(" -", skill)
            total += 1

    print("\nTotal skills identified:", total)


if __name__ == "__main__":

    print("HIRESPhERE AI - SKILL EXTRACTOR")
    print("\nPaste your resume text below.")
    print("Type END on a new line when finished.\n")

    lines = []

    while True:
        line = input()

        if line.strip().upper() == "END":
            break

        lines.append(line)

    resume_text = "\n".join(lines)

    skills = extract_skills(resume_text)
    display_skills(skills)
