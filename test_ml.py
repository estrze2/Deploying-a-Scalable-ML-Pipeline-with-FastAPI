import pytest
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from ml.model import train_model, inference, compute_model_metrics


def test_train_model():
    """Verify that training returns a fitted Random Forest model."""
    X_train = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
    y_train = np.array([0, 0, 1, 1])

    model = train_model(X_train, y_train)

    assert isinstance(model, RandomForestClassifier)
    assert hasattr(model, "classes_")


def test_inference():
    """Verify that inference returns the expected number of predictions."""
    X_train = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
    y_train = np.array([0, 0, 1, 1])

    model = train_model(X_train, y_train)

    X_test = np.array([[2, 3], [6, 7]])
    preds = inference(model, X_test)

    assert len(preds) == len(X_test)
    assert np.all(np.isin(preds, [0, 1]))


def test_compute_model_metrics():
    """Verify that model performance metrics are calculated correctly."""
    y = np.array([0, 1, 1, 0])
    preds = np.array([0, 1, 0, 0])

    precision, recall, fbeta = compute_model_metrics(y, preds)

    assert precision == pytest.approx(1.0)
    assert recall == pytest.approx(0.5)
    assert fbeta == pytest.approx(2 / 3)
