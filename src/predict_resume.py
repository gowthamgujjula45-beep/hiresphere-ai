
import pickle
import re
import numpy as np

# Load trained model
MODEL_PATH = "models/logistic_bigram_50000_model.pkl"

with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)

vocabulary = model["vocabulary"]
classes = model["classes"]
weights = model["weights"]
bias = model["bias"]

# Convert vocabulary list into word-to-index dictionary
vocabulary_index = {
    word: index for index, word in enumerate(vocabulary)
}

print("\n========== HIRESPhERE AI ==========")
print("Resume Category Prediction System")
print("Model loaded successfully!")


def preprocess_resume(text):

    tokens = re.findall(r"[a-zA-Z]+", text.lower())

    features = tokens.copy()

    for i in range(len(tokens) - 1):
        bigram = tokens[i] + "_" + tokens[i + 1]
        features.append(bigram)

    return features


def predict_resume(resume_text):

    features = preprocess_resume(resume_text)

    # Create feature vector
    X = np.zeros(len(vocabulary))

    for feature in set(features):
        if feature in vocabulary_index:
            X[vocabulary_index[feature]] = 1

    if np.sum(X) == 0:
        print("\nNo matching vocabulary found.")
        print("Please enter more relevant resume information.")
        return

    # Calculate prediction scores
    scores = X @ weights + bias

    # Calculate softmax scores
    exp_scores = np.exp(scores - np.max(scores))
    probabilities = exp_scores / np.sum(exp_scores)

    # Get top 3 predictions
    top_indices = np.argsort(probabilities)[::-1][:3]

    print("\n========== PREDICTION RESULTS ==========")

    for rank, index in enumerate(top_indices, start=1):
        print(
            f"{rank}. {classes[index]} "
            f"| Model score: {probabilities[index] * 100:.2f}%"
        )

    print("\nPredicted Resume Category:", classes[top_indices[0]])


# Get resume text
print("\nPaste your resume text below.")

resume_text = input("\nResume: ")

if resume_text.strip():
    predict_resume(resume_text)
else:
    print("Please enter valid resume text.")
