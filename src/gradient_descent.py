
import numpy as np


class GradientDescent:

    def __init__(self, learning_rate=0.01, epochs=1000):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.loss_history = []

    def train(self, model, X, y):

        m = X.shape[0]

        for epoch in range(self.epochs):

            # 1. Tính giá trị dự đoán
            y_pred = model.predict(X)

            # 2. Tính sai số
            error = y_pred - y

            # 3. Tính gradient của weights
            dw = (2 / m) * np.dot(X.T, error)

            # 4. Tính gradient của bias
            db = (2 / m) * np.sum(error)

            # 5. Cập nhật weights
            model.weights -= self.learning_rate * dw

            # 6. Cập nhật bias
            model.bias -= self.learning_rate * db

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
