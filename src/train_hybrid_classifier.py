
import os
import pickle
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score
)

# 1. Load dataset
df = pd.read_csv("data/processed/cleaned_large_resumes.csv")

df = df.dropna(subset=["Category"])
df["Resume_str"] = df["Resume_str"].fillna("").astype(str)
df["Category"] = df["Category"].astype(str)

df = df[df["Resume_str"].str.strip() != ""]

X = df["Resume_str"]
y = df["Category"]

print("Total resumes:", len(df))
print("Total categories:", y.nunique())

# 2. Check category counts
print("\nCategory distribution:")
print(y.value_counts())

rare = y.value_counts()[y.value_counts() < 2]

if len(rare) > 0:
    print("\nCategories with fewer than 2 resumes:")
    print(rare)
    raise ValueError(
        "Add more samples for these categories before stratified splitting."
    )

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 4. Define algorithms
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced"
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    ),

    "Linear SVM": LinearSVC(
        class_weight="balanced",
        random_state=42
    )
}

results = []
best_model = None
best_accuracy = -1
best_name = ""

# 5. Train and evaluate
for name, classifier in models.items():

    print("\nTraining:", name)

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=12000,
            min_df=2,
            max_df=0.95,
            sublinear_tf=True
        )),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions) * 100
    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    print("Testing accuracy:", round(accuracy, 2), "%")
    print("Macro F1-score:", round(macro_f1, 4))

    results.append({
        "Algorithm": name,
        "Accuracy": round(accuracy, 2),
        "Macro F1": round(macro_f1, 4)
    })

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = pipeline
        best_name = name

# 6. Compare results
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

# 7. Detailed report for best model
print("\nBEST MODEL:", best_name)

best_predictions = best_model.predict(X_test)

print("\n========== CLASSIFICATION REPORT ==========")
print(classification_report(
    y_test,
    best_predictions,
    zero_division=0
))

# 8. Save best model
os.makedirs("models", exist_ok=True)

with open("models/best_resume_model.pkl", "wb") as file:
    pickle.dump(best_model, file)

results_df.to_csv(
    "models/model_comparison.csv",
    index=False
)

print("\nBest model saved: models/best_resume_model.pkl")
print("Comparison saved: models/model_comparison.csv")
