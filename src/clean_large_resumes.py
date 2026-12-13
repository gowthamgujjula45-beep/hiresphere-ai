
import pandas as pd
import re

# Load the original dataset
input_path = "data/raw/Resume/Resume.csv"

df = pd.read_csv(input_path, encoding="latin1")

print("Original dataset:", df.shape)

# Keep only required columns
df = df[["Resume_str", "Category"]].copy()

# Clean resume text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df["Resume_str"] = df["Resume_str"].apply(clean_text)

# Remove empty resumes and duplicates
df = df.dropna()
df = df[df["Resume_str"] != ""]
df = df.drop_duplicates(subset=["Resume_str"])

# Save separately
output_path = "data/processed/cleaned_large_resumes.csv"
df.to_csv(output_path, index=False)

print("\nCleaning completed!")
print("Final dataset:", df.shape)
print("Categories:", df["Category"].nunique())
print("Saved to:", output_path)
