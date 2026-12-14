
import re
import math
import json
import urllib.request
import urllib.error

from collections import Counter
import pandas as pd


# =====================================
# YOUTH4WORK PUBLIC JOB API
# =====================================

API_URL = (
    "https://mcp.youth4work.com/api/v1/public/tools/search_jobs"
)


STOP_WORDS = {
    "the", "and", "for", "with", "from", "this", "that",
    "have", "has", "had", "are", "was", "were", "will",
    "you", "your", "our", "their", "they", "them",
    "work", "working", "worked", "experience", "years",
    "year", "knowledge", "good", "strong", "ability",
    "skills", "skill", "responsible", "developer",
    "engineer", "team", "project", "projects"
}


# =====================================
# TEXT CLEANING
# =====================================

def clean_text(text):

    text = str(text).lower()

    words = re.findall(r"\b[a-z0-9+#.]+\b", text)

    return words


# =====================================
# EXTRACT RESUME KEYWORDS
# =====================================

def get_search_query(resume_text):

    words = clean_text(resume_text)

    useful_words = [
        word for word in words
        if len(word) > 1 and word not in STOP_WORDS
    ]

    counts = Counter(useful_words)

    keywords = [
        word for word, count in counts.most_common(5)
    ]

    if not keywords:

        raise ValueError(
            "Could not identify useful keywords from resume."
        )

    return keywords


# =====================================
# FETCH REAL JOBS
# =====================================

def fetch_real_jobs(keywords, page=1):

    all_jobs = []

    seen_jobs = set()

    for keyword in keywords:

        body = {
            "query": keyword,
            "type": "full-time",
            "page": page
        }

        request_data = json.dumps(body).encode("utf-8")

        request = urllib.request.Request(
            API_URL,
            data=request_data,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json"
            },
            method="POST"
        )

        try:

            with urllib.request.urlopen(
                request,
                timeout=30
            ) as response:

                response_data = json.loads(
                    response.read().decode("utf-8")
                )

            results = response_data.get("results", [])

            print(
                f"Keyword '{keyword}': {len(results)} jobs found"
            )

            for job in results:

                job_url = job.get("url", "")

                job_id = job.get("id", "")

                unique_key = (
                    str(job_id) if job_id
                    else job_url if job_url
                    else (
                        str(job.get("title", "")) +
                        str(job.get("company", "")) +
                        str(job.get("city", ""))
                    )
                )

                if unique_key in seen_jobs:
                    continue

                seen_jobs.add(unique_key)

                all_jobs.append({

                    "jobtitle": job.get(
                        "title", "Not specified"
                    ),

                    "company": job.get(
                        "company", "Not specified"
                    ),

                    "joblocation_address": job.get(
                        "city", "Location not specified"
                    ),

                    "skills": job.get(
                        "skills", "Not specified"
                    ),

                    "experience": job.get(
                        "experienceYears", "Not specified"
                    ),

                    "posted": job.get(
                        "posted", "Not specified"
                    ),

                    "url": job_url

                })

        except urllib.error.HTTPError as error:

            print(
                f"HTTP error for {keyword}: {error.code}"
            )

        except urllib.error.URLError as error:

            print(
                f"Connection error for {keyword}: {error.reason}"
            )

        except json.JSONDecodeError:

            print(
                f"Invalid API response for {keyword}"
            )

    print("\nTotal unique jobs collected:", len(all_jobs))

    return all_jobs


# =====================================
# TERM FREQUENCY
# =====================================

def calculate_tf(words):

    counts = Counter(words)

    total_words = len(words)

    if total_words == 0:
        return {}

    return {
        word: count / total_words
        for word, count in counts.items()
    }


# =====================================
# INVERSE DOCUMENT FREQUENCY
# =====================================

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


# =====================================
# TF-IDF
# =====================================

def calculate_tfidf(words, idf):

    tf = calculate_tf(words)

    return {
        word: frequency * idf.get(word, 0)
        for word, frequency in tf.items()
    }


# =====================================
# COSINE SIMILARITY
# =====================================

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


# =====================================
# MAIN JOB RECOMMENDATION ENGINE
# =====================================

def recommend_jobs(resume_text, top_n=5):

    if not resume_text or not resume_text.strip():

        raise ValueError(
            "Resume text cannot be empty."
        )

    # Extract keywords
    keywords = get_search_query(resume_text)

    print("\nSearching real jobs across India...")

    print("Resume keywords:", ", ".join(keywords))

    # Fetch individual keyword results
    jobs_list = fetch_real_jobs(keywords)

    if not jobs_list:

        raise ValueError(
            "No jobs found for these keywords. "
            "Try a resume with different skills."
        )

    jobs = pd.DataFrame(jobs_list)

    # Prepare job documents
    jobs["combined_text"] = (
        jobs["jobtitle"].astype(str) + " " +
        jobs["skills"].astype(str) + " " +
        jobs["experience"].astype(str)
    )

    documents = [
        clean_text(text)
        for text in jobs["combined_text"]
    ]

    resume_words = clean_text(resume_text)

    print("\nCalculating TF-IDF...")

    idf = calculate_idf(documents)

    resume_vector = calculate_tfidf(
        resume_words,
        idf
    )

    scores = []

    for document in documents:

        job_vector = calculate_tfidf(
            document,
            idf
        )

        score = cosine_similarity(
            resume_vector,
            job_vector
        )

        scores.append(score * 100)

    jobs["match_score"] = scores

    # Sort by match score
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
        "posted",
        "url",
        "match_score"
    ]

    return jobs[result_columns].head(
        top_n
    ).reset_index(drop=True)


# =====================================
# DIRECT TESTING
# =====================================

if __name__ == "__main__":

    print("\n====================================")
    print("          HIRESPhERE AI")
    print("       REAL JOB MATCHING")
    print("====================================")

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

        results = recommend_jobs(
            resume_text,
            top_n=5
        )

        print("\n========== TOP JOB MATCHES ==========")

        for index, job in results.iterrows():

            print(f"\nRank: {index + 1}")

            print("Job:", job["jobtitle"])

            print("Company:", job["company"])

            print("Location:", job["joblocation_address"])

            print("Skills:", job["skills"])

            print("Experience:", job["experience"])

            print("Posted:", job["posted"])

            print(
                "Resume Match:",
                round(job["match_score"], 2),
                "%"
            )

            print("Apply:", job["url"])

        print("\nJob matching completed!")

    except Exception as error:

        print("\nError:", error)
