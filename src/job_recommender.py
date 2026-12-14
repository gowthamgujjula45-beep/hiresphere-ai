
import re
import math
from collections import Counter
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = PROJECT_ROOT / "career_insights_data.csv"


def clean_text(text):
    text = str(text).lower()
    words = re.findall(r"\b[a-z0-9+#.]+\b", text)
    return words


def calculate_tf(words):
    counts = Counter(words)
    total_words = len(words)

    if total_words == 0:
        return {}

    return {
        word: count / total_words
        for word, count in counts.items()
    }


def calculate_idf(documents):
    total_documents = len(documents)
    document_frequency = Counter()

    for document in documents:
        document_frequency.update(set(document))

    idf = {}

    for word, count in document_frequency.items():
        idf[word] = math.log(
            (1 + total_documents) / (1 + count)
        ) + 1

    return idf


def calculate_tfidf(words, idf):
    tf = calculate_tf(words)

    return {
        word: frequency * idf.get(word, 0)
        for word, frequency in tf.items()
    }


def cosine_similarity(vector1, vector2):
    common_words = set(vector1) & set(vector2)

    dot_product = sum(
        vector1[word] * vector2[word]
        for word in common_words
    )

    magnitude1 = math.sqrt(
        sum(value ** 2 for value in vector1.values())
    )

    magnitude2 = math.sqrt(
        sum(value ** 2 for value in vector2.values())
    )

    if magnitude1 == 0 or magnitude2 == 0:
        return 0

    return dot_product / (magnitude1 * magnitude2)


def recommend_jobs(resume_text, top_n=5):

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    jobs = pd.read_csv(DATASET_PATH, low_memory=False)

    jobs = jobs.astype(object).where(
        pd.notna(jobs), ""
    )

    # Add missing columns for the demo dataset
    required_columns = [
        "jobtitle",
        "skills",
        "jobdescription",
        "industry",
        "experience",
        "education",
        "company",
        "joblocation_address"
    ]

    for column in required_columns:
        if column not in jobs.columns:
            jobs[column] = ""

    # Add demo company names if company is missing
    if (jobs["company"] == "").all():
        jobs["company"] = "Demo Company"

    columns = [
        "jobtitle",
        "skills",
        "jobdescription",
        "industry",
        "experience",
        "education"
    ]

    jobs["combined_text"] = jobs[columns].astype(str).agg(
        " ".join, axis=1
    )

    documents = [
        clean_text(text)
        for text in jobs["combined_text"]
    ]

    resume_words = clean_text(resume_text)

    if not resume_words:
        raise ValueError("Resume text cannot be empty.")

    print("Calculating TF-IDF...")

    idf = calculate_idf(documents)

    resume_vector = calculate_tfidf(resume_words, idf)

    scores = []

    for document in documents:
        job_vector = calculate_tfidf(document, idf)

        score = cosine_similarity(
            resume_vector,
            job_vector
        )

        scores.append(score * 100)

    jobs["match_score"] = scores

    jobs = jobs.sort_values(
        by="match_score",
        ascending=False
    )

    result_columns = [
        "jobtitle",
        "company",
        "joblocation_address",
        "skills",
        "experience",
        "match_score"
    ]

    return jobs[result_columns].head(top_n).reset_index(drop=True)


if __name__ == "__main__":

    print("\n======================================")
    print("       HIRESPhERE AI")
    print("    JOB RECOMMENDATION ENGINE")
    print("======================================")

    print("\nPaste your resume text below.")
    print("Type END on a new line when finished.\n")

    lines = []

    while True:
        line = input()

        if line.strip().upper() == "END":
            break

        lines.append(line)

    resume_text = "\n".join(lines)

    try:
        results = recommend_jobs(resume_text)

        print("\n========== TOP JOB RECOMMENDATIONS ==========")

        for index, job in results.iterrows():
            print(f"\nRank: {index + 1}")
            print("Job:", job["jobtitle"])
            print("Company:", job["company"])
            print("Location:", job["joblocation_address"])
            print("Skills:", job["skills"])
            print("Experience:", job["experience"])
            print(
                "Similarity Score:",
                round(job["match_score"], 2),
                "%"
            )

        print("\nJob recommendation completed!")

    except Exception as error:
        print("Error:", error)
