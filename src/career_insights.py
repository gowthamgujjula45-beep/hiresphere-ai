
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT / "data" / "raw" / "naukri_com-job_sample.csv"
)


def load_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    jobs = pd.read_csv(DATASET_PATH, low_memory=False)
    jobs = jobs.astype(object).where(pd.notna(jobs), "")
    return jobs


def get_popular_jobs(jobs, top_n=10):
    return (
        jobs["jobtitle"]
        .astype(str)
        .str.strip()
        .replace("", pd.NA)
        .dropna()
        .value_counts()
        .head(top_n)
    )


def get_top_locations(jobs, top_n=10):
    return (
        jobs["joblocation_address"]
        .astype(str)
        .str.strip()
        .replace("", pd.NA)
        .dropna()
        .value_counts()
        .head(top_n)
    )


def get_top_skills(jobs, top_n=10):
    skill_counts = {}

    for skills in jobs["skills"]:
        if not skills:
            continue

        for word in str(skills).lower().replace(",", " ").split():
            word = word.strip()

            if len(word) > 1:
                skill_counts[word] = skill_counts.get(word, 0) + 1

    result = pd.Series(skill_counts, dtype="int64")
    return result.sort_values(ascending=False).head(top_n)


def get_experience_distribution(jobs):
    experience = (
        jobs["experience"]
        .astype(str)
        .str.strip()
        .replace("", "Not specified")
    )

    return experience.value_counts().head(10)


def create_bar_chart(data, title, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(10, 5))

    data.plot(kind="bar", ax=ax)

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    return fig


def main():
    jobs = load_dataset()

    print("\n========== CAREER INSIGHTS ==========")

    print("\nPopular Jobs:")
    print(get_popular_jobs(jobs, 10))

    print("\nTop Locations:")
    print(get_top_locations(jobs, 10))

    print("\nTop Skills:")
    print(get_top_skills(jobs, 10))

    print("\nExperience Distribution:")
    print(get_experience_distribution(jobs))


if __name__ == "__main__":
    main()
