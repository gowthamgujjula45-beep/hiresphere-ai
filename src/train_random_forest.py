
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
    word for word, count in word_counts.most_common(500)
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

# 6. Decision Tree using Gini impurity
def gini(y):
    if len(y) == 0:
        return 0

    counts = np.bincount(y)
    probabilities = counts / len(y)

    return 1 - np.sum(probabilities ** 2)


def best_split(X, y, feature_indices):
    best_gain = 0
    best_feature = None
    best_threshold = None

    parent_gini = gini(y)

    for feature in feature_indices:
        values = X[:, feature]

        left_mask = values <= 0
        right_mask = values > 0

        if not left_mask.any() or not right_mask.any():
            continue

        left_y = y[left_mask]
        right_y = y[right_mask]

        weighted_gini = (
            len(left_y) * gini(left_y)
            + len(right_y) * gini(right_y)
        ) / len(y)

        gain = parent_gini - weighted_gini

        if gain > best_gain:
            best_gain = gain
            best_feature = feature
            best_threshold = 0

    return best_feature, best_threshold


# 7. Build one decision tree
def build_tree(X, y, depth=0, max_depth=8, min_samples=5):
    majority_class = Counter(y).most_common(1)[0][0]

    if (
        depth >= max_depth
        or len(y) < min_samples
        or len(set(y)) == 1
    ):
        return ("leaf", majority_class)

    feature_count = max(1, int(np.sqrt(X.shape[1])))

    features = np.random.choice(
        X.shape[1],
        feature_count,
        replace=False
    )

    feature, threshold = best_split(X, y, features)

    if feature is None:
        return ("leaf", majority_class)

    left_mask = X[:, feature] <= threshold
    right_mask = ~left_mask

    left_tree = build_tree(
        X[left_mask], y[left_mask],
        depth + 1, max_depth, min_samples
    )

    right_tree = build_tree(
        X[right_mask], y[right_mask],
        depth + 1, max_depth, min_samples
    )

    return (
        "node",
        feature,
        threshold,
        left_tree,
        right_tree
    )


# 8. Predict using one tree
def predict_tree(tree, sample):
    if tree[0] == "leaf":
        return tree[1]

    _, feature, threshold, left, right = tree

    if sample[feature] <= threshold:
        return predict_tree(left, sample)

    return predict_tree(right, sample)


# 9. Train Random Forest
np.random.seed(42)

number_of_trees = 30
forest = []

for i in range(number_of_trees):
    sample_indices = np.random.choice(
        len(X_train),
        len(X_train),
        replace=True
    )

    tree = build_tree(
        X_train[sample_indices],
        y_train[sample_indices]
    )

    forest.append(tree)

    print("Completed tree:", i + 1)


# 10. Predict using majority voting
def predict_forest(forest, X):
    predictions = []

    for i, sample in enumerate(X):
        votes = [
            predict_tree(tree, sample)
            for tree in forest
        ]

        predictions.append(
            Counter(votes).most_common(1)[0][0]
        )

    return np.array(predictions)


# 11. Evaluate
predictions = predict_forest(forest, X_test)

accuracy = np.mean(predictions == y_test) * 100

print("\n========== RANDOM FOREST RESULTS ==========")
print("Training resumes:", len(X_train))
print("Testing resumes:", len(X_test))
print("Vocabulary size:", len(vocabulary))
print("Categories:", len(classes))
print("Number of trees:", number_of_trees)
print("Testing accuracy:", round(accuracy, 2), "%")


# 12. Save model
with open("models/random_forest_model.pkl", "wb") as f:
    pickle.dump({
        "vocabulary": vocabulary,
        "classes": classes,
        "forest": forest
    }, f)

print("\nRandom Forest model saved successfully!")
