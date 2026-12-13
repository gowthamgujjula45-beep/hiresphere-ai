
import pandas as pd
import numpy as np
import re
import pickle
import random
from collections import Counter
from pathlib import Path

# 1. Load cleaned dataset
df = pd.read_csv("data/processed/cleaned_large_resumes.csv")

texts = df["Resume_str"].astype(str).tolist()
labels = df["Category"].astype(str).tolist()

# 2. Split each category into training and testing data
random.seed(42)

category_indices = {}
for i, label in enumerate(labels):
    category_indices.setdefault(label, []).append(i)

train_indices = []
test_indices = []

for label, indices in category_indices.items():
    random.shuffle(indices)
    test_count = max(1, round(len(indices) * 0.20))
    test_indices.extend(indices[:test_count])
    train_indices.extend(indices[test_count:])

print("Training resumes:", len(train_indices))
print("Testing resumes:", len(test_indices))

# 3. Build vocabulary using training data only
def tokenize(text):
    return re.findall(r"[a-zA-Z]+", text.lower())

document_frequency = Counter()
word_frequency = Counter()

for i in train_indices:
    words = tokenize(texts[i])
    word_frequency.update(words)
    document_frequency.update(set(words))

vocabulary_words = [
    word for word, count in word_frequency.most_common(2500)
]

vocabulary = {
    word: index for index, word in enumerate(vocabulary_words)
}

# 4. Calculate IDF
total_documents = len(train_indices)

idf = np.zeros(len(vocabulary), dtype=np.float32)

for word, index in vocabulary.items():
    idf[index] = np.log(
        (1 + total_documents) /
        (1 + document_frequency[word])
    ) + 1

# 5. Convert resume text into TF-IDF vectors
def transform(text_list):
    matrix = np.zeros(
        (len(text_list), len(vocabulary)),
        dtype=np.float32
    )

    for row, text in enumerate(text_list):
        counts = Counter(tokenize(text))

        for word, count in counts.items():
            if word in vocabulary:
                col = vocabulary[word]
                matrix[row, col] = count * idf[col]

        norm = np.linalg.norm(matrix[row])

        if norm > 0:
            matrix[row] /= norm

    return matrix

X_train = transform([texts[i] for i in train_indices])
X_test = transform([texts[i] for i in test_indices])

# 6. Encode categories
categories = sorted(set(labels))
category_to_id = {
    category: i for i, category in enumerate(categories)
}

y_train = np.array(
    [category_to_id[labels[i]] for i in train_indices]
)

y_test = np.array(
    [category_to_id[labels[i]] for i in test_indices]
)

# 7. Train multiclass logistic regression using NumPy
number_of_features = X_train.shape[1]
number_of_classes = len(categories)

rng = np.random.default_rng(42)

weights = rng.normal(
    0, 0.01,
    (number_of_features, number_of_classes)
).astype(np.float32)

bias = np.zeros(number_of_classes, dtype=np.float32)

learning_rate = 0.15
regularization = 0.001
epochs = 50
batch_size = 256

for epoch in range(epochs):
    order = rng.permutation(len(X_train))

    for start in range(0, len(order), batch_size):
        batch = order[start:start + batch_size]

        xb = X_train[batch]
        yb = y_train[batch]

        scores = xb @ weights + bias
        scores -= scores.max(axis=1, keepdims=True)

        probabilities = np.exp(scores)
        probabilities /= probabilities.sum(
            axis=1, keepdims=True
        )

        probabilities[
            np.arange(len(batch)), yb
        ] -= 1

        probabilities /= len(batch)

        gradient_weights = (
            xb.T @ probabilities
            + regularization * weights
        )

        gradient_bias = probabilities.sum(axis=0)

        weights -= learning_rate * gradient_weights
        bias -= learning_rate * gradient_bias

    if (epoch + 1) % 10 == 0:
        print("Completed epoch:", epoch + 1)

# 8. Evaluate on unseen test resumes
test_scores = X_test @ weights + bias
predictions = np.argmax(test_scores, axis=1)

accuracy = np.mean(predictions == y_test) * 100

print("\n========== MODEL EVALUATION ==========")
print("Test accuracy:", round(accuracy, 2), "%")

# Per-category test accuracy
print("\nCategory-wise results:")

for category, category_id in category_to_id.items():
    mask = y_test == category_id

    if mask.sum() > 0:
        category_accuracy = np.mean(
            predictions[mask] == y_test[mask]
        ) * 100

        print(
            category,
            ":", round(category_accuracy, 2), "%"
        )

# 9. Save model
Path("models").mkdir(exist_ok=True)

model = {
    "vocabulary": vocabulary,
    "idf": idf,
    "categories": categories,
    "weights": weights,
    "bias": bias
}

with open("models/large_resume_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("\nModel saved successfully!")
print("Location: models/large_resume_model.pkl")
