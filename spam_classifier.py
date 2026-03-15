import argparse
from pathlib import Path

import joblib


def load_model(model_path: str = "model/spam_classifier_model.joblib", vectorizer_path: str = "model/tfidf_vectorizer.joblib"):
    """Load a saved classifier + vectorizer."""
    model_path = Path(model_path)
    vectorizer_path = Path(vectorizer_path)

    if not model_path.exists() or not vectorizer_path.exists():
        missing = []
        if not model_path.exists():
            missing.append(str(model_path))
        if not vectorizer_path.exists():
            missing.append(str(vectorizer_path))
        raise FileNotFoundError(
            f"Missing required files: {', '.join(missing)}.\n"
            "Run `python train_model.py` to generate them."
        )

    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer


def predict_label(text: str, model, vectorizer) -> str:
    """Return 'spam' or 'Not spam' for a single message."""
    X = vectorizer.transform([text])
    pred = model.predict(X)[0]
    return "spam" if pred == 1 else "Not spam"


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify a message as spam or Not spam using a saved model.")
    parser.add_argument("text", nargs="?", help="The email text to classify. If omitted, the script will prompt for input.")
    parser.add_argument("--model", default="model/spam_classifier_model.joblib", help="Path to the saved model file.")
    parser.add_argument("--vectorizer", default="model/tfidf_vectorizer.joblib", help="Path to the saved vectorizer file.")

    args = parser.parse_args()

    if not args.text:
        args.text = input("Enter the email text to classify: ")

    model, vectorizer = load_model(args.model, args.vectorizer)
    label = predict_label(args.text, model, vectorizer)

    print(f"Predicted label: {label}")


if __name__ == "__main__":
    main()
