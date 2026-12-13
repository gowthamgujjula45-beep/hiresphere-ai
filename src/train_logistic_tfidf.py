
import pandas as pd
import numpy as np
import re
import pickle
from collections import Counter
from math import log

print("Loading dataset...")

# 1. Load dataset
df = pd.read_csv("data/processed/cleaned_large_resumes.csv")
df = df.dropna(subset=["Resume_str", "Category"])

texts = df["Resume_str"].astype(str).tolist()
labels = df["Category"].astype(str).tolist()

# 2. Train-test split
np.random.seed(42)

indices = np.random.permutation(len(texts))
split = int(len(indices) * 0.8)

train_idx = indices[:split]
test_idx = indices[split:]

train_texts = [texts[i] for i in train_idx]
test_texts = [texts[i] for i in test_idx]

y_train_labels = [labels[i] for i in train_idx]
y_test_labels = [labels[i] for i in test_idx]

# 3. Tokenization
def tokenize(text):
    return re.findall(r"\b[a-zA-Z]+\b", text.lower())

print("Building vocabulary...")

# 4. Build vocabulary from training data
word_counts = Counter()

for text in train_texts:
    word_counts.update(set(tokenize(text)))

vocabulary = [
    word for word, count in word_counts.most_common(3000)
]

word_index = {word: i for i, word in enumerate(vocabulary)}

# 5. Calculate IDF
document_frequency = np.zeros(len(vocabulary))

for text in train_texts:
    for word in set(tokenize(text)):
        if word in word_index:
            document_frequency[word_index[word]] += 1

idf = np.log(
    (1 + len(train_texts)) / (1 + document_frequency)
) + 1

# 6. TF-IDF vectorization
def vectorize(text):
    tokens = tokenize(text)
    counts = Counter(tokens)

    vector = np.zeros(len(vocabulary), dtype=np.float32)

    for word, count in counts.items():
        if word in word_index:
            idx = word_index[word]
            vector[idx] = (1 + np.log(count)) * idf[idx]

    # Normalize vector
    norm = np.linalg.norm(vector)

    if norm > 0:
        vector /= norm

    return vector

print("Converting resumes into TF-IDF features...")

X_train = np.array([vectorize(text) for text in train_texts])
X_test = np.array([vectorize(text) for text in test_texts])

# 7. Encode categories
classes = sorted(set(labels))
class_index = {c: i for i, c in enumerate(classes)}

y_train = np.array([class_index[x] for x in y_train_labels])
y_test = np.array([class_index[x] for x in y_test_labels])

Y = np.eye(len(classes))[y_train]

# 8. Logistic Regression
print("Training Logistic Regression...")

np.random.seed(42)

weights = np.zeros((X_train.shape[1], len(classes)))
bias = np.zeros(len(classes))

learning_rate = 0.1
epochs = 300
batch_size = 64
regularization = 0.001

for epoch in range(epochs):

    order = np.random.permutation(len(X_train))

    for start in range(0, len(X_train), batch_size):

        batch = order[start:start + batch_size]

        X_batch = X_train[batch]
        Y_batch = Y[batch]

        scores = X_batch @ weights + bias
        scores -= np.max(scores, axis=1, keepdims=True)

        probabilities = np.exp(scores)
        probabilities /= probabilities.sum(axis=1, keepdims=True)

        error = probabilities - Y_batch

        grad_w = (
            X_batch.T @ error / len(batch)
            + regularization * weights
        )

        grad_b = np.mean(error, axis=0)

        weights -= learning_rate * grad_w
        bias -= learning_rate * grad_b

    if (epoch + 1) % 50 == 0:
        print("Completed epoch:", epoch + 1)

# 9. Prediction
scores = X_test @ weights + bias
predictions = np.argmax(scores, axis=1)

accuracy = np.mean(predictions == y_test) * 100

# 10. Results
print("\n========== TF-IDF LOGISTIC REGRESSION RESULTS ==========")
print("Training resumes:", len(X_train))
print("Testing resumes:", len(X_test))
print("Vocabulary size:", len(vocabulary))
print("Categories:", len(classes))
print("Testing accuracy:", round(accuracy, 2), "%")

# 11. Save model
with open("models/logistic_tfidf_model.pkl", "wb") as f:
    pickle.dump({
        "vocabulary": vocabulary,
        "classes": classes,
        "idf": idf,
        "weights": weights,
        "bias": bias
    }, f)

print("\nTF-IDF Logistic Regression model saved successfully!")
