
import pandas as pd
import numpy as np
import re
import pickle
import os
from collections import Counter

# --------------------------------
# 1. Load resume dataset
# --------------------------------

df = pd.read_csv(
    "data/processed/cleaned_resumes.csv",
    encoding="latin1"
)

texts = df["Resume"].astype(str).tolist()
labels = df["Category"].astype(str).tolist()

# --------------------------------
# 2. Convert text into TF-IDF
# --------------------------------

def tokenize(text):
    return re.findall(r"[a-zA-Z]+", text.lower())


tokenized = [tokenize(text) for text in texts]

word_counts = Counter(
    word for document in tokenized for word in set(document)
)

vocabulary = {
    word: index
    for index, (word, count) in enumerate(
        word_counts.most_common(5000)
    )
}

document_count = len(tokenized)
X = np.zeros((document_count, len(vocabulary)))

for i, words in enumerate(tokenized):
    counts = Counter(words)

    for word, count in counts.items():
        if word in vocabulary:
            X[i, vocabulary[word]] = count

# Calculate IDF
document_frequency = np.count_nonzero(X, axis=0)

idf = np.log(
    (1 + document_count) / (1 + document_frequency)
) + 1

# Calculate TF-IDF
X = X * idf

# Normalize each resume vector
norms = np.linalg.norm(X, axis=1, keepdims=True)
X = X / np.maximum(norms, 1e-10)

# --------------------------------
# 3. Encode categories
# --------------------------------

categories = sorted(set(labels))

category_to_id = {
    category: i
    for i, category in enumerate(categories)
}

y = np.array([category_to_id[label] for label in labels])

# --------------------------------
# 4. Logistic Regression
# --------------------------------

number_of_classes = len(categories)
number_of_features = X.shape[1]

W = np.zeros((number_of_features, number_of_classes))
b = np.zeros(number_of_classes)

learning_rate = 0.5
epochs = 1000
regularization = 0.01

Y = np.eye(number_of_classes)[y]

for epoch in range(epochs):

    scores = X @ W + b

    scores = scores - np.max(scores, axis=1, keepdims=True)

    probabilities = np.exp(scores)
    probabilities /= np.sum(
        probabilities, axis=1, keepdims=True
    )

    error = probabilities - Y

    dW = (X.T @ error) / len(X) + regularization * W
    db = np.mean(error, axis=0)

    W -= learning_rate * dW
    b -= learning_rate * db

# --------------------------------
# 5. Check training accuracy
# --------------------------------

predictions = np.argmax(X @ W + b, axis=1)

accuracy = np.mean(predictions == y) * 100

print("========== TRAINING RESULTS ==========")
print("Number of resumes:", len(texts))
print("Number of categories:", number_of_classes)
print("Number of features:", number_of_features)
print("Training accuracy:", round(accuracy, 2), "%")

# --------------------------------
# 6. Save model
# --------------------------------

os.makedirs("models", exist_ok=True)

model_data = {
    "weights": W,
    "bias": b,
    "vocabulary": vocabulary,
    "idf": idf,
    "categories": categories
}

with open("models/numpy_resume_model.pkl", "wb") as file:
    pickle.dump(model_data, file)

print("\nModel training completed!")
print("Saved: models/numpy_resume_model.pkl")
