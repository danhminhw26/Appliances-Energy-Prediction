
from pathlib import Path

from data_preprocessing import load_and_preprocess_data
from linear_regression import LinearRegression
from gradient_descent import GradientDescent


# 1. Xác định đường dẫn dataset
PROJECT_ROOT = Path(__file__).resolve().parent.parent

data_path = PROJECT_ROOT / "data" /'raw'/ "energydata_complete.csv"


# 2. Tiền xử lý dữ liệu
(
    X_train,
    X_validation,
    X_test,
    y_train,
    y_validation,
    y_test,
    scaler_X,
    scaler_y,
    feature_names
) = load_and_preprocess_data(data_path)


# 3. Khởi tạo mô hình
n_features = X_train.shape[1]

model = LinearRegression(n_features=n_features)


# 4. Khởi tạo Gradient Descent
optimizer = GradientDescent(
    learning_rate=0.01,
    epochs=1000
)


# 5. Huấn luyện mô hình
print("\nBat dau huan luyen mo hinh...\n")

model = optimizer.train(
    model,
    X_train,
    y_train
)


# 6. In kết quả
print("\nHuan luyen hoan tat!")

print("Số trọng số:", model.weights.shape[0])
print("Bias:", model.bias)

print("Loss cuoi cung:")
print(optimizer.loss_history[-1])


# 7. Đánh giá mô hình trên tập Test

import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Dự đoán trên tập Test (đang ở thang đo chuẩn hóa)
y_pred_test_scaled = model.predict(X_test)

# Đưa giá trị dự đoán và giá trị thực về thang đo ban đầu
y_pred_test = scaler_y.inverse_transform(y_pred_test_scaled)
y_test_original = scaler_y.inverse_transform(y_test)
y_pred_validation = scaler_y.inverse_transform(model.predict(X_validation))
y_validation_original = scaler_y.inverse_transform(y_validation)

# Tính các chỉ số đánh giá
mae = mean_absolute_error(
    y_test_original,
    y_pred_test
)

mse = mean_squared_error(
    y_test_original,
    y_pred_test
)

rmse = np.sqrt(mse)

r2 = r2_score(
    y_test_original,
    y_pred_test
)

# Hiển thị kết quả
print("\n========== KET QUA DANH GIA MO HINH ==========")

print(f"MAE  : {mae:.4f}")
print(f"MSE  : {mse:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R2   : {r2:.4f}")
print(
    f"MAE Validation: "
    f"{mean_absolute_error(y_validation_original, y_pred_validation):.4f}"
)
print(
    f"R2 Validation : "
    f"{r2_score(y_validation_original, y_pred_validation):.4f}"
)


# import matplotlib.pyplot as plt

# plt.figure(figsize=(10, 5))

# plt.plot(
#     optimizer.loss_history,
#     label="Training Loss"
# )

# plt.title("Batch Gradient Descent - Loss Curve")
# plt.xlabel("Epoch")
# plt.ylabel("Mean Squared Error")

# plt.legend()
# plt.grid(True)

# plt.savefig(
#     PROJECT_ROOT / "results" / "loss_curve.png",
#     dpi=300,
#     bbox_inches="tight"
# )



# 8. Phân tích khả năng học của mô hình

# Dự đoán trên tập Train
y_pred_train_scaled = model.predict(X_train)

# Chuyển về đơn vị Wh
y_pred_train = scaler_y.inverse_transform(
    y_pred_train_scaled
)

y_train_original = scaler_y.inverse_transform(
    y_train
)

# Tính R2 trên Train
r2_train = r2_score(
    y_train_original,
    y_pred_train
)

# Baseline: dự đoán bằng trung bình tập Train
y_train_mean = np.mean(y_train_original)

y_pred_baseline = np.full(
    shape=y_test_original.shape,
    fill_value=y_train_mean
)

r2_baseline = r2_score(
    y_test_original,
    y_pred_baseline
)

print("\n========== PHAN TICH MO HINH ==========")

print(f"R2 Train    : {r2_train:.4f}")
print(f"R2 Test     : {r2:.4f}")
print(f"R2 Baseline : {r2_baseline:.4f}")
print(
    f"MAE Baseline: "
    f"{mean_absolute_error(y_test_original, y_pred_baseline):.4f}"
)

print(f"Mean Train Appliances: {np.mean(y_train_original):.4f}")
print(f"Mean Test Appliances : {np.mean(y_test_original):.4f}")
print(f"Std Train Appliances : {np.std(y_train_original):.4f}")
print(f"Std Test Appliances  : {np.std(y_test_original):.4f}")

