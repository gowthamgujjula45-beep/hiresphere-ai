
import pandas as pd
import numpy as np
import re
import pickle
from collections import Counter

# 1. Load dataset
df = pd.read_csv("data/processed/cleaned_large_resumes.csv")
df = df.dropna(subset=["Resume_str", "Category"])

texts = df["Resume_str"].astype(str).tolist()
labels = df["Category"].astype(str).tolist()

# 2. Same train/test split as Naive Bayes
np.random.seed(42)
indices = np.random.permutation(len(texts))
split = int(len(indices) * 0.8)

train_idx = indices[:split]
test_idx = indices[split:]

# 3. Tokenization
def tokenize(text):
    return re.findall(r"\b[a-zA-Z]+\b", text.lower())

# 4. Build vocabulary from training data
word_counts = Counter()
for i in train_idx:
    word_counts.update(set(tokenize(texts[i])))

vocabulary = [
    word for word, count in word_counts.most_common(3000)
]
word_index = {word: i for i, word in enumerate(vocabulary)}

# 5. Convert text into numerical features
def vectorize(text):
    vector = np.zeros(len(vocabulary), dtype=np.float32)

    for word in set(tokenize(text)):
        if word in word_index:
            vector[word_index[word]] = 1.0

    return vector

X_train = np.array([vectorize(texts[i]) for i in train_idx])
X_test = np.array([vectorize(texts[i]) for i in test_idx])

classes = sorted(set(labels))
class_index = {c: i for i, c in enumerate(classes)}

y_train = np.array([class_index[labels[i]] for i in train_idx])
y_test = np.array([class_index[labels[i]] for i in test_idx])

# 6. One-hot encoding
Y = np.eye(len(classes))[y_train]

# 7. Logistic Regression using Softmax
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

print("\n========== LOGISTIC REGRESSION RESULTS ==========")
print("Training resumes:", len(X_train))
print("Testing resumes:", len(X_test))
print("Vocabulary size:", len(vocabulary))
print("Categories:", len(classes))
print("Testing accuracy:", round(accuracy, 2), "%")

# 9. Save model
with open("models/logistic_regression_model.pkl", "wb") as f:
    pickle.dump({
        "vocabulary": vocabulary,
        "classes": classes,
        "weights": weights,
        "bias": bias
    }, f)

print("\nModel saved successfully!")
