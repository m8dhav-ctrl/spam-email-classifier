import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

# Path configuration
DATA_PATH = Path("data/spam.csv")
MODEL_DIR = Path("model")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# The dataset is tab-separated and has no header row. When loading with the default comma
# separator, pandas fails because message text contains commas.
# We explicitly set the separator and column names so we can access the columns reliably.

if not DATA_PATH.exists():
    print(f"ERROR: Dataset not found at {DATA_PATH}.", file=sys.stderr)
    print("Download or place the dataset at data/spam.csv before running this script.", file=sys.stderr)
    sys.exit(1)

df = pd.read_csv(
    DATA_PATH,
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="latin-1",
)

# Convert text labels to numeric labels: ham=0, spam=1
# This is useful for ML models that require numeric target values.
df["label_num"] = df["label"].map({"ham": 0, "spam": 1})

print(df.head())
print(df["label"].value_counts())
print(df["label_num"].value_counts())

# Split the data into training and testing sets.
# Use stratify=y (label_num) to keep the same class balance in both sets.
X = df["message"]
y = df["label_num"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

print("\nTrain / test shapes:")
print("X_train:", X_train.shape)
print("X_test :", X_test.shape)
print("y_train:", y_train.shape)
print("y_test :", y_test.shape)

# Convert text messages to numeric feature vectors using TF-IDF.
# Fit on training data only, then transform both train and test sets.
vectorizer = TfidfVectorizer(stop_words="english", max_df=0.95, min_df=2)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print("\nVectorized shapes:")
print("X_train_vec:", X_train_vec.shape)
print("X_test_vec :", X_test_vec.shape)

# Train a simple classifier on the vectorized training data.
# LogisticRegression is a good baseline for text classification.
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_vec, y_train)

# Evaluate on the held-out test set.
y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, model.predict_proba(X_test_vec)[:, 1])
conf_mat = confusion_matrix(y_test, y_pred)

print("\nTest accuracy:", accuracy)
print("ROC AUC:", roc_auc)
print("\nConfusion matrix (rows=true, cols=pred):")
print(conf_mat)

print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=["ham", "spam"]))

# Save the trained model and the vectorizer so they can be used later without retraining.
joblib.dump(model, MODEL_DIR / "spam_classifier_model.joblib")
joblib.dump(vectorizer, MODEL_DIR / "tfidf_vectorizer.joblib")
print(f"\nSaved model to {MODEL_DIR / 'spam_classifier_model.joblib'}")
print(f"Saved vectorizer to {MODEL_DIR / 'tfidf_vectorizer.joblib'}")
