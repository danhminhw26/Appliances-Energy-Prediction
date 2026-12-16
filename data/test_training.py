import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from gradient_descent import GradientDescent
from linear_regression import LinearRegression


def test_linear_regression_learns_simple_relationship():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([[1.0], [3.0], [5.0], [7.0]])

    model = LinearRegression(n_features=1)
    optimizer = GradientDescent(learning_rate=0.1, epochs=1000)
    model = optimizer.train(model, X, y)

    predictions = model.predict(X)
    assert predictions.shape == (4, 1)
    assert float(np.mean((predictions - y) ** 2)) < 1e-6


def test_linear_regression_rejects_feature_mismatch():
    model = LinearRegression(n_features=2)
    try:
        model.predict(np.zeros((3, 1)))
    except ValueError as exc:
        assert "Expected 2 features" in str(exc)
    else:
        raise AssertionError("Expected feature mismatch to raise ValueError")


def test_gradient_descent_rejects_invalid_learning_rate():
    try:
        GradientDescent(learning_rate=0, epochs=100)
    except ValueError as exc:
        assert "learning_rate" in str(exc)
    else:
        raise AssertionError("Expected invalid learning_rate to raise ValueError")


if __name__ == "__main__":
    test_linear_regression_learns_simple_relationship()
    test_linear_regression_rejects_feature_mismatch()
    test_gradient_descent_rejects_invalid_learning_rate()
    print("3 training tests passed")
