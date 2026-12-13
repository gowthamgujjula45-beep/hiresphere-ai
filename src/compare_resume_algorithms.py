
import os
import pickle
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score, classification_report

# 1. Load dataset
DATA_PATH = "data/processed/cleaned_large_resumes.csv"

df = pd.read_csv(DATA_PATH)
df = df.dropna(subset=["Category"])
df["Resume_str"] = df["Resume_str"].fillna("").astype(str)
df["Category"] = df["Category"].astype(str)
df = df[df["Resume_str"].str.strip() != ""]

X = df["Resume_str"]
y = df["Category"]

print("Total resumes:", len(df))
print("Total categories:", y.nunique())

print("\nCategory distribution:")
print(y.value_counts())

# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 3. Define algorithms
algorithms = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced"
    ),

    "Linear SVM": LinearSVC(
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=200,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "Naive Bayes": MultinomialNB(alpha=0.5)
}

results = []
best_model = None
best_accuracy = -1
best_f1 = -1
best_name = None

# 4. Train and compare
for name, algorithm in algorithms.items():

    print("\nTraining:", name)

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=8000,
            min_df=2,
            max_df=0.95,
            sublinear_tf=True
        )),
        ("classifier", algorithm)
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions) * 100
    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    print("Accuracy:", round(accuracy, 2), "%")
    print("Macro F1:", round(macro_f1, 4))

    results.append({
        "Algorithm": name,
        "Accuracy": round(accuracy, 2),
        "Macro_F1": round(macro_f1, 4)
    })

    if (accuracy, macro_f1) > (best_accuracy, best_f1):
        best_accuracy = accuracy
        best_f1 = macro_f1
        best_model = model
        best_name = name

# 5. Display comparison
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)

print("\n========== ALGORITHM COMPARISON ==========")
print(results_df.to_string(index=False))

# 6. Best model report
print("\nBEST MODEL:", best_name)

best_predictions = best_model.predict(X_test)

print("\n========== CLASSIFICATION REPORT ==========")
print(classification_report(
    y_test,
    best_predictions,
    zero_division=0
))

# 7. Save model
os.makedirs("models", exist_ok=True)

with open("models/best_resume_model.pkl", "wb") as file:
    pickle.dump(best_model, file)

results_df.to_csv("models/model_comparison.csv", index=False)

print("\nBest model saved successfully!")
print("Model:", best_name)
