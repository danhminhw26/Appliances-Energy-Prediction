
import numpy as np


class LinearRegression:

    def __init__(self, n_features):
        if not isinstance(n_features, int) or n_features <= 0:
            raise ValueError("n_features must be a positive integer")
        # Khởi tạo trọng số
        self.weights = np.zeros((n_features, 1))

        # Khởi tạo bias
        self.bias = 0.0

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError("X must be a 2-dimensional array")
        if X.shape[1] != self.weights.shape[0]:
            raise ValueError(
                f"Expected {self.weights.shape[0]} features, received {X.shape[1]}"
            )
        if not np.isfinite(X).all():
            raise ValueError("X contains NaN or infinite values")

        y_pred = np.dot(X, self.weights) + self.bias
        if not np.isfinite(y_pred).all():
            raise ValueError("Prediction contains NaN or infinite values")

        return y_pred

    def compute_loss(self, y_true, y_pred):
        y_true = np.asarray(y_true, dtype=np.float64)
        y_pred = np.asarray(y_pred, dtype=np.float64)
        if y_true.shape != y_pred.shape:
            raise ValueError("y_true and y_pred must have the same shape")
        if y_true.size == 0:
            raise ValueError("Cannot compute loss on an empty dataset")

        loss = np.mean((y_pred - y_true) ** 2)
        if not np.isfinite(loss):
            raise ValueError("Loss is not finite")

        return loss
