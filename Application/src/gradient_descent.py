
import numpy as np


class GradientDescent:

    def __init__(self, learning_rate=0.01, epochs=1000):
        if not isinstance(learning_rate, (int, float)) or learning_rate <= 0:
            raise ValueError("learning_rate must be greater than 0")
        if not isinstance(epochs, int) or epochs <= 0:
            raise ValueError("epochs must be a positive integer")
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.loss_history = []

    def train(self, model, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if X.ndim != 2 or y.ndim != 2 or y.shape[1] != 1:
            raise ValueError("X must be 2D and y must have shape (n_samples, 1)")
        if X.shape[0] != y.shape[0] or X.shape[0] == 0:
            raise ValueError("X and y must contain the same non-zero number of samples")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("Training data contains NaN or infinite values")

        m = X.shape[0]
        model.predict(X)

        # Precompute the quadratic loss terms so each epoch operates on the
        # feature covariance matrix instead of rescanning every training row.
        feature_mean = np.mean(X, axis=0)
        gram = np.empty((X.shape[1] + 1, X.shape[1] + 1), dtype=np.float64)
        gram[:-1, :-1] = (X.T @ X) / m
        gram[:-1, -1] = feature_mean
        gram[-1, :-1] = feature_mean
        gram[-1, -1] = 1.0
        cross = np.empty((X.shape[1] + 1, 1), dtype=np.float64)
        cross[:-1] = (X.T @ y) / m
        cross[-1, 0] = np.mean(y)
        target_square_mean = float(np.mean(y ** 2))
        params = np.vstack((model.weights, [[model.bias]]))

        self.loss_history = []

        for epoch in range(self.epochs):
            gradient = 2 * (gram @ params - cross)
            if not np.isfinite(gradient).all():
                raise FloatingPointError(
                    "Gradient became non-finite: use a smaller learning_rate"
                )

            params -= self.learning_rate * gradient
            model.weights = params[:-1]
            model.bias = float(params[-1, 0])
            if not np.isfinite(model.weights).all() or not np.isfinite(model.bias):
                raise FloatingPointError(
                    "Gradient Descent diverged: use a smaller learning_rate"
                )

            loss = (
                params.T @ gram @ params
                - 2 * params.T @ cross
                + target_square_mean
            ).item()
            if not np.isfinite(loss):
                raise FloatingPointError("Loss became non-finite")
            loss = max(loss, 0.0)

            self.loss_history.append(loss)

            # 8. In loss theo chu kỳ
            if (epoch + 1) % 500 == 0:
                print(
                    f"Epoch {epoch + 1}/{self.epochs} "
                    f"- Loss: {loss:.6f}"
                )

        return model
