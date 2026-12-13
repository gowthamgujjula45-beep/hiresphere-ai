
from .skill_gap import JOB_SKILLS, detect_skill_gap


# Learning roadmap for different job roles
LEARNING_RESOURCES = {

    "Python": "Learn Python basics, functions, loops and OOP",
    "SQL": "Learn SQL queries, joins, grouping and subqueries",
    "GitHub": "Learn Git, GitHub repositories and version control",
    "Problem Solving": "Practice coding problems and logical thinking",
    "Communication": "Practice speaking, writing and explaining projects",
    "JavaScript": "Learn JavaScript fundamentals and DOM",
    "HTML": "Learn HTML structure and forms",
    "CSS": "Learn CSS, layouts and responsive design",

    "Excel": "Learn formulas, charts and pivot tables",
    "Power Bi": "Learn Power BI dashboards and data visualization",
    "Tableau": "Learn Tableau charts and dashboards",
    "Data Analysis": "Learn data cleaning and exploratory analysis",

    "Machine Learning": "Learn regression, classification and model evaluation",
    "Deep Learning": "Learn neural networks and deep learning concepts",
    "Artificial Intelligence": "Learn AI fundamentals and intelligent systems",
    "Numpy": "Learn NumPy arrays and numerical operations",
    "Pandas": "Learn data cleaning and data manipulation",
    "Tensorflow": "Learn TensorFlow model building",
    "Pytorch": "Learn PyTorch tensors and neural networks",
    "Data Science": "Learn statistics, analysis and data science projects",
    "Statistics": "Learn probability and statistical concepts",

    "Accounting": "Learn accounting principles and bookkeeping",
    "Financial Reporting": "Learn financial statements and reporting",
    "Financial Analysis": "Learn financial analysis techniques",
    "Budgeting": "Learn budgeting and financial planning",
    "Auditing": "Learn auditing principles",
    "Taxation": "Learn taxation fundamentals",
    "Bookkeeping": "Learn bookkeeping and ledger management"
}

def get_roadmap(target_role, missing_skills):

    roadmap = []

    for index, skill in enumerate(missing_skills, start=1):

        resource = LEARNING_RESOURCES.get(
            skill,
            f"Learn {skill} fundamentals and practice projects"
        )

        roadmap.append({
            "step": index,
            "skill": skill,
            "learning_goal": resource
        })

    return roadmap


    print("\n======================================")
    print("       HIRESPhERE AI")
    print("        CAREER ROADMAP")
    print("======================================")

    print("\nTarget Career:", target_role)

    if not missing_skills:

        print("\nYou have all listed required skills!")
        print("Focus on advanced projects and interview preparation.")
        return

    print("\n========== YOUR LEARNING ROADMAP ==========")

    for index, skill in enumerate(missing_skills, start=1):

        resource = LEARNING_RESOURCES.get(
            skill,
            f"Learn {skill} fundamentals and practice projects"
        )

        print(f"\nSTEP {index}: {skill}")
        print("Learning Goal:", resource)

    print("\n========== FINAL PREPARATION ==========")

    print("1. Build at least two practical projects.")
    print("2. Upload your projects to GitHub.")
    print("3. Practice technical interview questions.")
    print("4. Prepare your resume.")
    print("5. Apply for suitable entry-level positions.")

    print("\nCareer roadmap generated successfully!")


if __name__ == "__main__":

    print("\nHIRESPhERE AI - CAREER ROADMAP GENERATOR")

    roles = list(JOB_SKILLS.keys())

    print("\nAvailable Career Roles:")

    for index, role in enumerate(roles, start=1):
        print(f"{index}. {role}")

    try:

        choice = int(input("\nSelect your target career: "))

        if choice < 1 or choice > len(roles):
            raise ValueError("Invalid career selection.")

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

        print("\nCurrent Skill Match:", round(percentage, 2), "%")

        print("\nExisting Skills:")

        for skill in matched:
            print("-", skill)

        generate_roadmap(target_role, missing)

    except ValueError as error:
        print("\nError:", error)
