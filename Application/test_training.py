import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from gradient_descent import GradientDescent
from linear_regression import LinearRegression
from data_preprocessing import load_and_preprocess_data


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


def test_optimized_gradient_descent_matches_batch_updates():
    X = np.array([[1.0, -1.0], [0.5, 2.0], [-2.0, 0.25]])
    y = np.array([[0.5], [2.0], [-1.0]])
    learning_rate = 0.03
    expected_weights = np.zeros((2, 1))
    expected_bias = 0.0
    expected_losses = []

    for _ in range(5):
        error = X @ expected_weights + expected_bias - y
        expected_weights -= learning_rate * (2 / len(X)) * (X.T @ error)
        expected_bias -= learning_rate * (2 / len(X)) * error.sum()
        predictions = X @ expected_weights + expected_bias
        expected_losses.append(np.mean((predictions - y) ** 2))

    model = GradientDescent(learning_rate=learning_rate, epochs=5).train(
        LinearRegression(n_features=2), X, y
    )

    np.testing.assert_allclose(model.weights, expected_weights, rtol=1e-12)
    np.testing.assert_allclose(model.bias, expected_bias, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        model.compute_loss(y, model.predict(X)), expected_losses[-1], rtol=1e-12
    )


def test_preprocessing_splits_chronologically_and_fits_scaler_on_train_only():
    with TemporaryDirectory() as temp_dir:
        data_path = Path(temp_dir) / "energy.csv"
        dates = pd.date_range("2024-01-01", periods=10, freq="h")
        pd.DataFrame(
            {
                "date": dates[::-1],
                "Appliances": np.arange(10)[::-1],
                "sensor": np.arange(10)[::-1],
            }
        ).to_csv(data_path, index=False)

        (
            X_train,
            X_validation,
            X_test,
            y_train,
            y_validation,
            y_test,
            scaler_X,
            scaler_y,
            _,
        ) = load_and_preprocess_data(data_path)

        assert (len(X_train), len(X_validation), len(X_test)) == (7, 1, 2)
        np.testing.assert_allclose(
            scaler_y.inverse_transform(y_train).ravel(), np.arange(7)
        )
        np.testing.assert_allclose(
            scaler_y.inverse_transform(y_validation).ravel(), [7]
        )
        np.testing.assert_allclose(
            scaler_y.inverse_transform(y_test).ravel(), [8, 9]
        )
        assert scaler_y.mean_[0] == 3
        assert scaler_X.named_steps["standard_scaler"].mean_[0] == 3


if __name__ == "__main__":
    test_linear_regression_learns_simple_relationship()
    test_linear_regression_rejects_feature_mismatch()
    test_gradient_descent_rejects_invalid_learning_rate()
    test_optimized_gradient_descent_matches_batch_updates()
    test_preprocessing_splits_chronologically_and_fits_scaler_on_train_only()
    print("5 training tests passed")
