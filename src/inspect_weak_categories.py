
import pandas as pd
import re
from collections import Counter

df = pd.read_csv(
    "data/processed/cleaned_large_resumes.csv"
)

skills = [
    "agriculture", "farming", "crop",
    "irrigation", "tractor", "soil",
    "automobile", "vehicle", "automotive",
    "mechanical", "engine", "maintenance",
    "bpo", "call center", "customer support",
    "voice process", "non voice", "telecalling",
    "sales", "communication", "excel",
    "python", "sql", "java"
]

for category in ["AGRICULTURE", "AUTOMOBILE", "BPO"]:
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

    print("\n==========", category, "==========")
    print("Total resumes:", len(resumes))
    print(counts.most_common())
