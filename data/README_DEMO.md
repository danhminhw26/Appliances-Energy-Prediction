# Appliances Energy Prediction – Streamlit Demo

## Chạy ứng dụng trên Windows

Mở Terminal/PowerShell tại thư mục gốc của project:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Nếu máy đã có môi trường `venv` cho project thì kích hoạt môi trường hiện có và chạy:

```powershell
streamlit run app.py
```

Streamlit sẽ hiển thị địa chỉ local (thường là http://localhost:8501).

## Lưu ý
- `app.py` sử dụng lại `src/data_preprocessing.py`, `src/linear_regression.py` và `src/gradient_descent.py` hiện có.
- Lần đầu mở ứng dụng, mô hình được huấn luyện 1000 epoch; lần sau trong cùng phiên cache sẽ giúp tránh huấn luyện lại.
- Các trường đầu vào và thứ tự đặc trưng được lấy theo pipeline preprocessing.
- Dự án không lưu một mô hình pickle riêng; app huấn luyện từ dataset khi khởi chạy lần đầu.
