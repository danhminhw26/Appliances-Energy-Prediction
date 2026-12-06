
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.stdout.reconfigure(encoding="utf-8")

from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline

def load_and_preprocess_data(data_path):
    # 1. Đọc dữ liệu
    df = pd.read_csv(data_path)

    print("Kích thước dữ liệu:", df.shape)

    # 2. Loại bỏ các cột không sử dụng
    df = df.drop(columns=["rv1", "rv2"])

    
    # 3. Chuyển đổi cột date
    df["date"] = pd.to_datetime(df["date"])

    # 4. Tạo đặc trưng thời gian
    hour = df["date"].dt.hour
    day_of_week = df["date"].dt.dayofweek
    month = df["date"].dt.month

    # Đặc trưng giờ trong ngày (chu kỳ 24 giờ)
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    # Đặc trưng ngày trong tuần (chu kỳ 7 ngày)
    df["day_sin"] = np.sin(2 * np.pi * day_of_week / 7)
    df["day_cos"] = np.cos(2 * np.pi * day_of_week / 7)

    # Đặc trưng tháng trong năm (chu kỳ 12 tháng)
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)

    # 5. Tách biến mục tiêu và đặc trưng
    X = df.drop(columns=["date", "Appliances"])
    y = df["Appliances"].to_numpy().reshape(-1, 1)

    feature_names = X.columns.tolist()


    # 4. Chia dữ liệu theo thứ tự thời gian
    split_index = int(len(X) * 0.8)

    X_train = X.iloc[:split_index].to_numpy()
    X_test = X.iloc[split_index:].to_numpy()

    y_train = y[:split_index]
    y_test = y[split_index:]

    # 5. Chuẩn hóa dữ liệu đầu vào
    
    # 5. Chuẩn hóa và mở rộng đặc trưng Polynomial bậc 2

    scaler_X = Pipeline([
        ("standard_scaler", StandardScaler()),

        ("polynomial", PolynomialFeatures(
            degree=2,
            include_bias=False
        )),

        ("polynomial_scaler", StandardScaler())
    ])

    # Fit trên tập Train
    X_train_scaled = scaler_X.fit_transform(X_train)

    # Transform trên tập Test
    X_test_scaled = scaler_X.transform(X_test)

    print("So dac trung sau Polynomial:", X_train_scaled.shape[1])


    # 6. Chuẩn hóa biến mục tiêu
    scaler_y = StandardScaler()

    y_train_scaled = scaler_y.fit_transform(y_train)
    y_test_scaled = scaler_y.transform(y_test)

    print("Số lượng đặc trưng:", X_train_scaled.shape[1])
    print("Số mẫu Train:", len(X_train_scaled))
    print("Số mẫu Test:", len(X_test_scaled))

    return (
        X_train_scaled,
        X_test_scaled,
        y_train_scaled,
        y_test_scaled,
        scaler_X,
        scaler_y,
        feature_names
    )


if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    data_path = PROJECT_ROOT / "data" / "raw" / "energydata_complete.csv"

    (
        X_train,
        X_test,
        y_train,
        y_test,
        scaler_X,
        scaler_y,
        feature_names
    ) = load_and_preprocess_data(data_path)

    print("\nTiền xử lý dữ liệu thành công!")
