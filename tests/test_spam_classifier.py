import os

import pytest

from spam_classifier import load_model, predict_label


@pytest.mark.skipif(
    not os.path.exists("model/spam_classifier_model.joblib") or not os.path.exists("model/tfidf_vectorizer.joblib"),
    reason="Model artifacts not found. Run `python train_model.py` first.",
)
def test_predict_label_returns_expected_values():
    model, vectorizer = load_model()
    # smoke-test the pipeline; output must be either "spam" or "Not spam"
    result = predict_label("This is a test message.", model, vectorizer)
    assert result in {"spam", "Not spam"}
