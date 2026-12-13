
import pandas as pd
import os

# Load datasets
jobs = pd.read_csv(
    "data/raw/naukri_com-job_sample.csv",
    encoding="latin1"
)

# Remove duplicate records
jobs = jobs.drop_duplicates()

# Fill missing text values
text_columns = [
    "company",
    "education",
    "experience",
    "industry",
    "jobdescription",
    "joblocation_address",
    "jobtitle",
    "payrate",
    "postdate",
    "site_name",
    "skills"
]

for column in text_columns:
    if column in jobs.columns:
        jobs[column] = jobs[column].fillna("Not specified")

# Save cleaned dataset
os.makedirs("data/processed", exist_ok=True)

jobs.to_csv(
    "data/processed/cleaned_jobs.csv",
    index=False
)

print("Job dataset cleaning completed!")
print("Final dataset shape:", jobs.shape)
print("Saved to data/processed/cleaned_jobs.csv")
