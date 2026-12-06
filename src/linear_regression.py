
import numpy as np


class LinearRegression:

    def __init__(self, n_features):
        # Khởi tạo trọng số
        self.weights = np.zeros((n_features, 1))

        # Khởi tạo bias
        self.bias = 0.0

    def predict(self, X):
        # Tính giá trị dự đoán
        y_pred = np.dot(X, self.weights) + self.bias

        return y_pred

    def compute_loss(self, y_true, y_pred):
        # Tính Mean Squared Error
        m = len(y_true)

        loss = np.sum((y_pred - y_true) ** 2) / m

        return loss
