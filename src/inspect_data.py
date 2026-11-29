
import pandas as pd
import os

# Đường dẫn dữ liệu
DATA_PATH = "data/raw/energydata_complete.csv"


def inspect_dataset():
    # Kiểm tra file
    if not os.path.exists(DATA_PATH):
        print("Khong tim thay file du lieu!")
        print("Hay dat energydata_complete.csv vao data/raw/")
        return

    # Đọc dữ liệu
    df = pd.read_csv(DATA_PATH)

    print("\n========== THONG TIN DATASET ==========")

    # Kích thước dữ liệu
    print("\n1. Kich thuoc du lieu:")
    print(df.shape)

    # Tên các cột
    print("\n2. Danh sach cac cot:")
    print(df.columns.tolist())

    # 5 dòng đầu tiên
    print("\n3. Nam dong du lieu dau tien:")
    print(df.head())

    # Kiểu dữ liệu
    print("\n4. Kieu du lieu:")
    print(df.dtypes)

    # Thống kê dữ liệu
    print("\n5. Thong ke mo ta:")
    print(df.describe().T)

    # Kiểm tra dữ liệu thiếu
    print("\n6. So luong gia tri thieu:")
    print(df.isnull().sum())

    # Kiểm tra dữ liệu trùng lặp
    print("\n7. So dong trung lap:")
    print(df.duplicated().sum())

    # Thống kê biến mục tiêu
    print("\n8. Thong ke Appliances:")
    print(df["Appliances"].describe())


if __name__ == "__main__":
    inspect_dataset()
