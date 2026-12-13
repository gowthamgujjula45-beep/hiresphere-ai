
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

# 2. Split dataset
np.random.seed(42)

indices = np.random.permutation(len(texts))
split = int(len(indices) * 0.8)

train_indices = indices[:split]
test_indices = indices[split:]

# 3. Tokenize text
def tokenize(text):
    return re.findall(r"\b[a-zA-Z]+\b", text.lower())

# 4. Build vocabulary
word_counts = Counter()

for i in train_indices:
    word_counts.update(tokenize(texts[i]))

vocabulary = set(word_counts.keys())
vocab_size = len(vocabulary)

# 5. Calculate class statistics
classes = sorted(set(labels))
class_counts = Counter()
word_class_counts = {}

for category in classes:
    word_class_counts[category] = Counter()

for i in train_indices:
    category = labels[i]
    words = tokenize(texts[i])

    class_counts[category] += 1
    word_class_counts[category].update(words)

# 6. Train Naive Bayes
total_documents = len(train_indices)
model = {}

for category in classes:
    total_words = sum(word_class_counts[category].values())

    model[category] = {
        "prior": class_counts[category] / total_documents,
        "total_words": total_words,
        "word_counts": word_class_counts[category]
    }

# 7. Prediction function
def predict(text):
    words = tokenize(text)
    scores = {}

    for category in classes:
        prior = model[category]["prior"]
        total_words = model[category]["total_words"]
        counts = model[category]["word_counts"]

        score = np.log(prior)

        for word in words:
            count = counts.get(word, 0)

            probability = (
                count + 1
            ) / (
                total_words + vocab_size
            )

            score += np.log(probability)

        scores[category] = score

    return max(scores, key=scores.get)

# 8. Evaluate model
correct = 0

for i in test_indices:
    prediction = predict(texts[i])

    if prediction == labels[i]:
        correct += 1

accuracy = correct / len(test_indices) * 100

print("\n========== NAIVE BAYES RESULTS ==========")
print("Training resumes:", len(train_indices))
print("Testing resumes:", len(test_indices))
print("Vocabulary size:", vocab_size)
print("Categories:", len(classes))
print("Testing accuracy:", round(accuracy, 2), "%")

# 9. Save model
with open("models/naive_bayes_model.pkl", "wb") as file:
    pickle.dump({
        "classes": classes,
        "model": model,
        "vocabulary_size": vocab_size
    }, file)

print("\nModel saved successfully!")
