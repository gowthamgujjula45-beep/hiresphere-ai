
import pandas as pd
import re
from collections import Counter

df = pd.read_csv(
    "data/processed/cleaned_large_resumes.csv"
)

skills = [
    "python", "java", "sql", "excel",
    "machine learning", "deep learning",
    "data analysis", "power bi", "tableau",
    "tensorflow", "pytorch", "aws", "azure",
    "html", "css", "javascript", "react",
    "communication", "recruitment", "payroll",
    "accounting", "marketing", "sales",
    "autocad", "solidworks", "cad",
    "teaching", "nursing", "healthcare",
    "cooking", "finance", "banking"
]

category_skills = {}

for category in sorted(df["Category"].unique()):
    resumes = df[df["Category"] == category]["Resume_str"]

    counts = Counter()

    for resume in resumes:
        for skill in skills:
            if re.search(
                r"\b" + re.escape(skill) + r"\b",
                str(resume),
                re.IGNORECASE
            ):
                counts[skill] += 1

    category_skills[category] = counts

print("========== CATEGORY SKILL ANALYSIS ==========")

for category, counts in category_skills.items():
    print("\n", category)
    print(counts.most_common(8))
