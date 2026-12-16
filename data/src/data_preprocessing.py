
import pandas as pd
import numpy as np
from pathlib import Path
import sys
from sklearn.model_selection import train_test_split

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline

def load_and_preprocess_data(data_path):
    # 1. Đọc dữ liệu
    df = pd.read_csv(data_path)
    required_columns = {"date", "Appliances"}
    missing_columns = sorted(required_columns - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    if df.empty:
        raise ValueError("The dataset is empty")

    print("Kích thước dữ liệu:", df.shape)

    # 2. Loại bỏ các cột không sử dụng
    df = df.drop(columns=["rv1", "rv2"])

    
    # 3. Chuyển đổi cột date
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "Appliances"])
    if df.empty:
        raise ValueError("No valid rows remain after date validation")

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
    y = df["Appliances"].to_numpy().reshape(-1, 1)
    y = y.astype(np.float64)
    if not np.isfinite(y).all():
        raise ValueError("Target column contains infinite values")

    feature_names = X.columns.tolist()


    # Chia ngẫu nhiên có seed để các mẫu có phân phối tương đương.
    # random_state giúp kết quả có thể tái lập giữa các lần chạy.
    X_train, X_test, y_train, y_test = train_test_split(
        X.to_numpy(),
        y,
        test_size=0.2,
        random_state=42,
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
