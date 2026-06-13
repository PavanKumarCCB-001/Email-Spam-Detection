import os
import joblib
import pandas as pd

from preprocessor.preprocess import TextPreprocessor

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

# ==========================================================
# Create models directory
# ==========================================================

os.makedirs("models", exist_ok=True)

# ==========================================================
# Load Dataset
# ==========================================================

preprocessor = TextPreprocessor()

df = preprocessor.load_dataset("data/raw/spam.csv")

X = df["clean_message"]
y = df["label"]

# ==========================================================
# TF-IDF Vectorization
# ==========================================================

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=10000,
    ngram_range=(1, 2),
)

X_vectorized = vectorizer.fit_transform(X)

# ==========================================================
# Train-Test Split
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

# ==========================================================
# Models to Compare
# ==========================================================

models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42,
    ),
    "Linear SVM": CalibratedClassifierCV(
    estimator=LinearSVC(
        random_state=42,
    ),
    cv=5,
),
}

results = []

best_model = None
best_name = None
best_f1 = -1

# ==========================================================
# Training Loop
# ==========================================================

for name, model in models.items():

    print("\n" + "=" * 60)
    print(f"Training: {name}")
    print("=" * 60)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)

    print(f"\nAccuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

    print("\nClassification Report:\n")
    print(classification_report(y_test, predictions))

    results.append(
        {
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
        }
    )

    if f1 > best_f1:
        best_f1 = f1
        best_model = model
        best_name = name

# ==========================================================
# Comparison Table
# ==========================================================

results_df = pd.DataFrame(results)

print("\n")
print("=" * 70)
print("MODEL COMPARISON")
print("=" * 70)

print(results_df)

print("=" * 70)

# ==========================================================
# Save Best Model
# ==========================================================

joblib.dump(
    best_model,
    "models/spam_classifier.pkl",
)

joblib.dump(
    vectorizer,
    "models/tfidf_vectorizer.pkl",
)

print("\n✅ Best Model Saved Successfully!")

print(f"\nBest Model : {best_name}")

print(f"Best F1 Score : {best_f1:.4f}")

print("\nSaved Files:")

print("models/spam_classifier.pkl")

print("models/tfidf_vectorizer.pkl")