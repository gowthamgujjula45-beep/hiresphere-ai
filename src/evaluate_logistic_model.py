
import pandas as pd
import numpy as np
import re
import pickle

print("Loading trained Logistic Regression model...")

# 1. Load saved model
with open("models/logistic_bigram_50000_model.pkl", "rb") as f:
    model = pickle.load(f)

vocabulary = model["vocabulary"]
classes = model["classes"]
weights = model["weights"]
bias = model["bias"]

word_index = {word: i for i, word in enumerate(vocabulary)}

# 2. Load dataset
df = pd.read_csv("data/processed/cleaned_large_resumes.csv")
df = df.dropna(subset=["Resume_str", "Category"])

texts = df["Resume_str"].astype(str).tolist()
labels = df["Category"].astype(str).tolist()

# 3. Recreate the same train-test split
np.random.seed(42)
indices = np.random.permutation(len(texts))
split = int(len(indices) * 0.8)

test_idx = indices[split:]

test_texts = [texts[i] for i in test_idx]
test_labels = [labels[i] for i in test_idx]

# 4. Tokenization
def tokenize(text):
    return re.findall(r"\b[a-zA-Z]+\b", text.lower())

# 5. Generate unigram + bigram features
def generate_features(text):
    words = tokenize(text)
    features = words.copy()

    for i in range(len(words) - 1):
        features.append(words[i] + "_" + words[i + 1])

    return features

# 6. Convert resumes into numerical features
def vectorize(text):
    vector = np.zeros(len(vocabulary), dtype=np.float32)

    for feature in set(generate_features(text)):
        if feature in word_index:
            vector[word_index[feature]] = 1.0

    return vector

print("Preparing test data...")

X_test = np.array([vectorize(text) for text in test_texts])

class_index = {c: i for i, c in enumerate(classes)}
y_test = np.array([class_index[label] for label in test_labels])

# 7. Predict categories
print("Predicting resume categories...")

scores = X_test @ weights + bias
predictions = np.argmax(scores, axis=1)

# 8. Calculate confusion matrix
num_classes = len(classes)
confusion = np.zeros((num_classes, num_classes), dtype=int)

for actual, predicted in zip(y_test, predictions):
    confusion[actual, predicted] += 1

# 9. Calculate precision, recall and F1-score
precision_values = []
recall_values = []
f1_values = []

for i in range(num_classes):

    tp = confusion[i, i]
    fp = confusion[:, i].sum() - tp
    fn = confusion[i, :].sum() - tp

    precision = tp / (tp + fp) if tp + fp > 0 else 0
    recall = tp / (tp + fn) if tp + fn > 0 else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    precision_values.append(precision)
    recall_values.append(recall)
    f1_values.append(f1)

# 10. Final metrics
accuracy = np.mean(predictions == y_test) * 100

macro_precision = np.mean(precision_values) * 100
macro_recall = np.mean(recall_values) * 100
macro_f1 = np.mean(f1_values) * 100

print("\n========== MODEL EVALUATION RESULTS ==========")

print("Testing resumes:", len(y_test))
print("Categories:", num_classes)
print("Accuracy:", round(accuracy, 2), "%")
print("Macro Precision:", round(macro_precision, 2), "%")
print("Macro Recall:", round(macro_recall, 2), "%")
print("Macro F1-score:", round(macro_f1, 2), "%")

# 11. Per-category results
print("\n========== CATEGORY-WISE RESULTS ==========")

for i, category in enumerate(classes):
    print(
        category,
        "| Precision:", round(precision_values[i] * 100, 2),
        "| Recall:", round(recall_values[i] * 100, 2),
        "| F1:", round(f1_values[i] * 100, 2)
    )

# 12. Confusion matrix
print("\n========== CONFUSION MATRIX ==========")
print(confusion)

print("\nModel evaluation completed successfully!")
