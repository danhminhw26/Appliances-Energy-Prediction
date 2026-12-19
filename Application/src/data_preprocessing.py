
import pandas as pd
import numpy as np
from pathlib import Path
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline

def load_and_preprocess_data(data_path, validation_size=0.1, test_size=0.2):
    # 1. Đọc dữ liệu
    df = pd.read_csv(data_path)
    required_columns = {"date", "Appliances"}
    missing_columns = sorted(required_columns - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    if df.empty:
        raise ValueError("The dataset is empty")

    print("Kích thước dữ liệu:", df.shape)

    # 2. Làm sạch thời gian và giữ đúng thứ tự quan sát.
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "Appliances"])
    if df.empty:
        raise ValueError("No valid rows remain after date validation")
    df = df.sort_values("date", kind="stable").reset_index(drop=True)

    # rv1/rv2 là biến ngẫu nhiên được thêm vào bộ dữ liệu, không có ý nghĩa dự báo.
    df = df.drop(columns=["rv1", "rv2"], errors="ignore")

    # 4. Tạo đặc trưng thời gian
    hour = df["date"].dt.hour
    day_of_week = df["date"].dt.day_of_week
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
    X = X.apply(pd.to_numeric, errors="coerce")
    if X.isna().any().any():
        invalid_columns = X.columns[X.isna().any()].tolist()
        raise ValueError(f"Invalid numeric values in columns: {invalid_columns}")
    if not np.isfinite(X.to_numpy(dtype=np.float64)).all():
        raise ValueError("Feature matrix contains infinite values")
    y = pd.to_numeric(df["Appliances"], errors="coerce").to_numpy(
        dtype=np.float64
    ).reshape(-1, 1)
    if not np.isfinite(y).all():
        raise ValueError("Target column contains non-numeric or infinite values")

    feature_names = X.columns.tolist()

    if not 0 < validation_size < 1 or not 0 < test_size < 1:
        raise ValueError("validation_size and test_size must be between 0 and 1")
    if validation_size + test_size >= 1:
        raise ValueError("validation_size + test_size must be less than 1")

    # Train -> validation -> test theo thời gian, để test mô phỏng giai đoạn sau.
    n_samples = len(X)
    train_end = int(n_samples * (1 - validation_size - test_size))
    validation_end = int(n_samples * (1 - test_size))
    if (
        train_end == 0
        or validation_end <= train_end
        or validation_end >= n_samples
    ):
        raise ValueError("Not enough rows for chronological train/validation/test splits")

    X_values = X.to_numpy(dtype=np.float64)
    X_train, X_validation, X_test = (
        X_values[:train_end],
        X_values[train_end:validation_end],
        X_values[validation_end:],
    )
    y_train, y_validation, y_test = (
        y[:train_end],
        y[train_end:validation_end],
        y[validation_end:],
    )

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

    # Transform validation/test; không fit scaler trên các tập này.
    X_validation_scaled = scaler_X.transform(X_validation)
    X_test_scaled = scaler_X.transform(X_test)

    print("So dac trung sau Polynomial:", X_train_scaled.shape[1])


    # 6. Chuẩn hóa biến mục tiêu
    scaler_y = StandardScaler()

    y_train_scaled = scaler_y.fit_transform(y_train)
    y_validation_scaled = scaler_y.transform(y_validation)
    y_test_scaled = scaler_y.transform(y_test)

    print("Số lượng đặc trưng:", X_train_scaled.shape[1])
    print("Số mẫu Train:", len(X_train_scaled))
    print("Số mẫu Validation:", len(X_validation_scaled))
    print("Số mẫu Test:", len(X_test_scaled))

    return (
        X_train_scaled,
        X_validation_scaled,
        X_test_scaled,
        y_train_scaled,
        y_validation_scaled,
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
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test,
        scaler_X,
        scaler_y,
        feature_names
    ) = load_and_preprocess_data(data_path)

    print("\nTiền xử lý dữ liệu thành công!")
