
import pandas as pd
import numpy as np
import re
import pickle
from collections import Counter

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

# 4. Generate unigram + bigram features
def generate_features(text):
    words = tokenize(text)
    features = words.copy()

    for i in range(len(words) - 1):
        features.append(words[i] + "_" + words[i + 1])

    return features

print("Building 50000-feature vocabulary...")

word_counts = Counter()

for text in train_texts:
    word_counts.update(set(generate_features(text)))

vocabulary = [
    word for word, count in word_counts.most_common(50000)
]

word_index = {word: i for i, word in enumerate(vocabulary)}

print("Vocabulary created:", len(vocabulary))

# 5. Vectorization
def vectorize(text):
    vector = np.zeros(len(vocabulary), dtype=np.float32)

    for feature in set(generate_features(text)):
        if feature in word_index:
            vector[word_index[feature]] = 1.0

    return vector

print("Converting resumes into features...")

X_train = np.array([vectorize(text) for text in train_texts])
X_test = np.array([vectorize(text) for text in test_texts])

# 6. Encode categories
classes = sorted(set(labels))
class_index = {c: i for i, c in enumerate(classes)}

y_train = np.array([class_index[x] for x in y_train_labels])
y_test = np.array([class_index[x] for x in y_test_labels])

Y = np.eye(len(classes))[y_train]

# 7. Logistic Regression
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

# 8. Prediction
scores = X_test @ weights + bias
predictions = np.argmax(scores, axis=1)

accuracy = np.mean(predictions == y_test) * 100

# 9. Results
print("\n========== BIGRAM 50000 RESULTS ==========")
print("Training resumes:", len(X_train))
print("Testing resumes:", len(X_test))
print("Vocabulary size:", len(vocabulary))
print("Categories:", len(classes))
print("Testing accuracy:", round(accuracy, 2), "%")

# 10. Save model
with open("models/logistic_bigram_50000_model.pkl", "wb") as f:
    pickle.dump({
        "vocabulary": vocabulary,
        "classes": classes,
        "weights": weights,
        "bias": bias
    }, f)

print("\nBigram 50000 model saved successfully!")
