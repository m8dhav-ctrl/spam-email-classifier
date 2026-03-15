# Spam Email Classifier

A simple spam/ham classifier using scikit-learn.

## ✅ Quick Start

1) Install dependencies:

```bash
pip install -r requirements.txt
```

2) Train the model (creates `model/` artifacts):

```bash
python train_model.py
```

3) Classify a message:

```bash
python spam_classifier.py "This is my test message"
```

### If you run without text

```bash
python spam_classifier.py
```

You will be prompted to type a message.

## 🧪 Run the tests

This repo includes a small smoke test that verifies the saved model can load and classify a message.

```bash
pytest
```

## 📁 Project Layout

- `data/spam.csv` — training dataset
- `train_model.py` — loads data, trains a model, evaluates it, and saves
- `spam_classifier.py` — loads the saved model/vectorizer and predicts `spam` or `ham`
- `model/` — output folder for `*.joblib` artifacts

## Notes

- If you see a `FileNotFoundError`, run `python train_model.py` to generate the model files.
- The dataset file must exist at `data/spam.csv`.
