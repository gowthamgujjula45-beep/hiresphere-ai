
import pickle
import re
import numpy as np
import os

from resume_parser import extract_resume_text
from skill_extractor import extract_skills, display_skills


# Load trained ML model
MODEL_PATH = "models/logistic_bigram_50000_model.pkl"

with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)

vocabulary = model["vocabulary"]
classes = model["classes"]
weights = model["weights"]
bias = model["bias"]

vocabulary_index = {
    word: index for index, word in enumerate(vocabulary)
}


def predict_resume(resume_text):

    tokens = re.findall(r"[a-zA-Z]+", resume_text.lower())

    features = tokens.copy()

    for i in range(len(tokens) - 1):
        features.append(tokens[i] + "_" + tokens[i + 1])

    X = np.zeros(len(vocabulary))

    for feature in set(features):
        if feature in vocabulary_index:
            X[vocabulary_index[feature]] = 1

    if np.sum(X) == 0:
        print("\nNo matching vocabulary found.")
        return

    scores = X @ weights + bias

    exp_scores = np.exp(scores - np.max(scores))
    probabilities = exp_scores / np.sum(exp_scores)

    top_indices = np.argsort(probabilities)[::-1][:3]

    print("\n========== RESUME CATEGORY ==========")

    for rank, index in enumerate(top_indices, start=1):
        print(
            f"{rank}. {classes[index]} "
            f"| Model score: {probabilities[index] * 100:.2f}%"
        )

    print("\nPredicted Category:", classes[top_indices[0]])


def main():

    print("\n======================================")
    print("       HIRESPhERE AI")
    print("       RESUME ANALYZER")
    print("======================================")

    file_path = input("\nEnter PDF or DOCX resume path: ").strip().strip('"')

    if not os.path.isfile(file_path):
        print("\nError: Resume file not found.")
        return

    try:
        print("\nExtracting resume text...")

        resume_text = extract_resume_text(file_path)

        if not resume_text.strip():
            print("\nNo resume text found.")
            return

        print("Resume extracted successfully!")

        # Category prediction
        print("\nAnalyzing resume category...")
        predict_resume(resume_text)

        # Skill extraction
        print("\nExtracting resume skills...")
        found_skills = extract_skills(resume_text)
        display_skills(found_skills)

        print("\n========== ANALYSIS COMPLETED ==========")

    except Exception as error:
        print("\nError:", error)


if __name__ == "__main__":
    main()
