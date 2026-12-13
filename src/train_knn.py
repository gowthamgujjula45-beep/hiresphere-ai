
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

# 2. Same train/test split
np.random.seed(42)
indices = np.random.permutation(len(texts))
split = int(len(indices) * 0.8)

train_idx = indices[:split]
test_idx = indices[split:]

# 3. Tokenization
def tokenize(text):
    return re.findall(r"\b[a-zA-Z]+\b", text.lower())

# 4. Build vocabulary
word_counts = Counter()

for i in train_idx:
    word_counts.update(set(tokenize(texts[i])))

vocabulary = [
    word for word, count in word_counts.most_common(3000)
]

word_index = {word: i for i, word in enumerate(vocabulary)}

# 5. Convert text into vectors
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

# 6. Normalize vectors
def normalize(X):
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norms, 1e-10)

X_train = normalize(X_train)
X_test = normalize(X_test)

# 7. KNN prediction
def predict_knn(X_test, X_train, y_train, k=5):
    predictions = []

    for i, test_vector in enumerate(X_test):
        similarities = X_train @ test_vector

        nearest_indices = np.argsort(similarities)[-k:]
        nearest_labels = y_train[nearest_indices]

        counts = Counter(nearest_labels)
        prediction = counts.most_common(1)[0][0]

        predictions.append(prediction)

        if (i + 1) % 50 == 0:
            print("Predicted:", i + 1, "/", len(X_test))

    return np.array(predictions)

# 8. Train and evaluate KNN
k = 5

predictions = predict_knn(
    X_test, X_train, y_train, k
)

accuracy = np.mean(predictions == y_test) * 100

print("\n========== KNN RESULTS ==========")
print("Training resumes:", len(X_train))
print("Testing resumes:", len(X_test))
print("Vocabulary size:", len(vocabulary))
print("Categories:", len(classes))
print("K value:", k)
print("Testing accuracy:", round(accuracy, 2), "%")

# 9. Save model data
with open("models/knn_model.pkl", "wb") as f:
    pickle.dump({
        "vocabulary": vocabulary,
        "classes": classes,
        "X_train": X_train,
        "y_train": y_train,
        "k": k
    }, f)

print("\nKNN model saved successfully!")
