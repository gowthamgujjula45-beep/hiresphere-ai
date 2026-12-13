
import pandas as pd

df = pd.read_csv(
    "data/raw/UpdatedResumeDataSet.csv",
    encoding="latin1"
)

# Count categories assigned to each resume
category_counts = df.groupby("Resume")["Category"].nunique()

# Find resumes assigned to multiple categories
conflicts = category_counts[category_counts > 1]

print("Unique resumes:", df["Resume"].nunique())
print("Conflicting resumes:", len(conflicts))

if len(conflicts) > 0:
    print("\nConflicting resume examples:")
    print(df[df["Resume"].isin(conflicts.index)][["Category", "Resume"]].head(10))
else:
    print("\nNo conflicting categories found.")
