
import pandas as pd
import numpy as np
import re
import pickle
from collections import Counter

# Load dataset
df = pd.read_csv("data/processed/cleaned_large_resumes.csv")
df = df.dropna(subset=["Resume_str", "Category"])

texts = df["Resume_str"].astype(str).tolist()
labels = df["Category"].astype(str).tolist()

# Same train/test split
np.random.seed(42)
indices = np.random.permutation(len(texts))
split = int(len(indices) * 0.8)

train_idx = indices[:split]
test_idx = indices[split:]

# Tokenization
def tokenize(text):
    return re.findall(r"\b[a-zA-Z]+\b", text.lower())

# Build vocabulary
word_counts = Counter()

for i in train_idx:
    word_counts.update(set(tokenize(texts[i])))

vocabulary = [
    word for word, count in word_counts.most_common(500)
]
word_index = {word: i for i, word in enumerate(vocabulary)}

# Vectorization
def vectorize(text):
    vector = np.zeros(len(vocabulary), dtype=np.float32)

    for word in set(tokenize(text)):
        if word in word_index:
            vector[word_index[word]] = 1

    return vector

X_train = np.array([vectorize(texts[i]) for i in train_idx])
X_test = np.array([vectorize(texts[i]) for i in test_idx])

classes = sorted(set(labels))
class_index = {c: i for i, c in enumerate(classes)}

y_train = np.array([class_index[labels[i]] for i in train_idx])
y_test = np.array([class_index[labels[i]] for i in test_idx])

# Gini impurity
def gini(y):
    counts = np.bincount(y, minlength=len(classes))
    probabilities = counts / len(y)
    return 1 - np.sum(probabilities ** 2)

# Find best feature
def best_split(X, y):
    parent = gini(y)
    best_gain = 0
    best_feature = None

    for feature in range(X.shape[1]):
        left = X[:, feature] == 0
        right = ~left

        if not left.any() or not right.any():
            continue

        weighted = (
            len(y[left]) * gini(y[left])
            + len(y[right]) * gini(y[right])
        ) / len(y)

        gain = parent - weighted

        if gain > best_gain:
            best_gain = gain
            best_feature = feature

    return best_feature

# Build decision tree
def build_tree(X, y, depth=0, max_depth=6, min_samples=10):
    majority = Counter(y).most_common(1)[0][0]

    if depth >= max_depth or len(y) < min_samples or len(set(y)) == 1:
        return ("leaf", majority)

    feature = best_split(X, y)

    if feature is None:
        return ("leaf", majority)

    left = X[:, feature] == 0
    right = ~left

    left_tree = build_tree(
        X[left], y[left], depth + 1, max_depth, min_samples
    )

    right_tree = build_tree(
        X[right], y[right], depth + 1, max_depth, min_samples
    )

    return ("node", feature, left_tree, right_tree)

# Prediction
def predict_tree(tree, sample):
    if tree[0] == "leaf":
        return tree[1]

    _, feature, left, right = tree

    if sample[feature] == 0:
        return predict_tree(left, sample)

    return predict_tree(right, sample)

# Train
tree = build_tree(X_train, y_train)

print("Decision Tree training completed!")

# Evaluate
predictions = np.array([
    predict_tree(tree, sample) for sample in X_test
])

accuracy = np.mean(predictions == y_test) * 100

print("\n========== DECISION TREE RESULTS ==========")
print("Training resumes:", len(X_train))
print("Testing resumes:", len(X_test))
print("Vocabulary size:", len(vocabulary))
print("Categories:", len(classes))
print("Testing accuracy:", round(accuracy, 2), "%")

# Save model
with open("models/decision_tree_model.pkl", "wb") as f:
    pickle.dump({
        "vocabulary": vocabulary,
        "classes": classes,
        "tree": tree
    }, f)

print("\nDecision Tree model saved successfully!")
