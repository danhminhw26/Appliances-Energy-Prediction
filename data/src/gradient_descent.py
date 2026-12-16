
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
        self.loss_history = []

        for epoch in range(self.epochs):
            # 1. Tính giá trị dự đoán
            y_pred = model.predict(X)

            # 2. Tính sai số
            error = y_pred - y

            # 3. Tính gradient của weights
            dw = (2 / m) * np.dot(X.T, error)

            # 4. Tính gradient của bias
            db = (2 / m) * np.sum(error)
            if not np.isfinite(dw).all() or not np.isfinite(db):
                raise FloatingPointError(
                    "Gradient became non-finite: use a smaller learning_rate"
                )

            # 5. Cập nhật weights
            model.weights -= self.learning_rate * dw

            # 6. Cập nhật bias
            model.bias -= self.learning_rate * db
            if not np.isfinite(model.weights).all() or not np.isfinite(model.bias):
                raise FloatingPointError(
                    "Gradient Descent diverged: use a smaller learning_rate"
                )

            # 7. Tính loss sau khi cập nhật
            y_pred_new = model.predict(X)

            loss = model.compute_loss(y, y_pred_new)

            self.loss_history.append(loss)

            # 8. In loss theo chu kỳ
            if (epoch + 1) % 500 == 0:
                print(
                    f"Epoch {epoch + 1}/{self.epochs} "
                    f"- Loss: {loss:.6f}"
                )

        return model
