
import pandas as pd
import os

# Load resume dataset
resumes = pd.read_csv(
    "data/raw/UpdatedResumeDataSet.csv",
    encoding="latin1"
)

# Remove duplicate records
resumes = resumes.drop_duplicates()

# Fill missing values
resumes = resumes.fillna("")

# Save cleaned dataset
os.makedirs("data/processed", exist_ok=True)

resumes.to_csv(
    "data/processed/cleaned_resumes.csv",
    index=False
)

print("Resume dataset cleaning completed!")
print("Dataset shape:", resumes.shape)
print("Columns:", resumes.columns.tolist())
print("Saved to data/processed/cleaned_resumes.csv")
