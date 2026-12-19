from pathlib import Path
import sys
from datetime import date, time
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Đưa thư mục src vào đường dẫn import để dùng đúng các thuật toán của dự án.
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_preprocessing import load_and_preprocess_data
from linear_regression import LinearRegression
from gradient_descent import GradientDescent

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "energydata_complete.csv"

st.set_page_config(
    page_title="Appliances Energy Prediction",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Đồng bộ style biểu đồ Matplotlib theo giao diện sáng có độ tương phản cao.
plt.rcParams.update(
    {
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#f8fafc",
        "axes.edgecolor": "#cbd5e1",
        "axes.labelcolor": "#1e293b",
        "axes.titlecolor": "#0f172a",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#1e293b",
        "font.size": 10,
    }
)

# Khóa màu chữ và màu nền cho mọi trạng thái (bình thường, hover, focus, active)
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #eef4f8 0%, #f4f7fa 45%, #eef2f6 100%);
        color: #0f172a;
    }

    /* Văn bản & tiêu đề */
    .stApp .stMarkdown,
    .stApp .stMarkdown p,
    .stApp .stMarkdown li,
    .stApp label,
    .stApp [data-testid="stWidgetLabel"],
    .stApp [data-testid="stWidgetLabel"] * {
        color: #1e293b !important;
    }

    .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
        color: #0f172a !important;
        font-weight: 700;
    }

    .stApp [data-testid="stCaptionContainer"],
    .stApp [data-testid="stCaptionContainer"] * {
        color: #475569 !important;
    }

    /* Inline code */
    .stApp code {
        background-color: #e2e8f0 !important;
        color: #0f172a !important;
        -webkit-text-fill-color: #0f172a !important;
        padding: 2px 6px !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #ffffff !important;
        border-right: 1px solid #dce5ef !important;
    }
    [data-testid="stSidebar"] * {
        color: #1e293b;
    }

    /* Tabs */
    button[data-baseweb="tab"] {
        color: #475569 !important;
        -webkit-text-fill-color: #475569 !important;
        font-weight: 600 !important;
        background-color: transparent !important;
    }
    button[data-baseweb="tab"]:hover,
    button[data-baseweb="tab"]:focus-visible {
        color: #0f766e !important;
        -webkit-text-fill-color: #0f766e !important;
        background-color: #f0fdfa !important;
        border-radius: 8px 8px 0 0;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #0f766e !important;
        -webkit-text-fill-color: #0f766e !important;
        border-bottom-color: #0f766e !important;
    }

    /* Input fields: Number input, Date input, Time input (kể cả hover/focus/active) */
    [data-testid="stNumberInput"] input,
    [data-testid="stDateInput"] input,
    [data-testid="stTimeInput"] input,
    div[data-baseweb="input"] input,
    div[data-baseweb="input"],
    div[data-baseweb="input"]:hover,
    div[data-baseweb="input"]:focus-within {
        background-color: #ffffff !important;
        color: #0f172a !important;
        -webkit-text-fill-color: #0f172a !important;
        border-color: #94a3b8 !important;
    }
    [data-testid="stNumberInput"] input:hover,
    [data-testid="stDateInput"] input:hover,
    [data-testid="stTimeInput"] input:hover,
    [data-testid="stNumberInput"] input:focus,
    [data-testid="stDateInput"] input:focus,
    [data-testid="stTimeInput"] input:focus {
        background-color: #ffffff !important;
        color: #0f172a !important;
        -webkit-text-fill-color: #0f172a !important;
    }

    /* Nút +/- trong Number Input */
    [data-testid="stNumberInput"] button,
    div[data-baseweb="input"] button {
        background-color: #f8fafc !important;
        color: #0f172a !important;
        -webkit-text-fill-color: #0f172a !important;
        border-color: #cbd5e1 !important;
    }
    [data-testid="stNumberInput"] button:hover,
    div[data-baseweb="input"] button:hover,
    [data-testid="stNumberInput"] button:active,
    div[data-baseweb="input"] button:active {
        background-color: #e2e8f0 !important;
        color: #0f172a !important;
        -webkit-text-fill-color: #0f172a !important;
    }

    /* Nút bấm thường & nút preset (bình thường, hover, focus, active) */
    .stApp button:not([kind="primary"]):not([data-baseweb="tab"]),
    .stApp [data-testid="stBaseButton-secondary"] {
        background-color: #ffffff !important;
        color: #0f172a !important;
        -webkit-text-fill-color: #0f172a !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        transition: all 0.15s ease;
    }
    .stApp button:not([kind="primary"]):not([data-baseweb="tab"]) *,
    .stApp [data-testid="stBaseButton-secondary"] * {
        color: #0f172a !important;
        -webkit-text-fill-color: #0f172a !important;
    }
    .stApp button:not([kind="primary"]):not([data-baseweb="tab"]):hover,
    .stApp [data-testid="stBaseButton-secondary"]:hover,
    .stApp button:not([kind="primary"]):not([data-baseweb="tab"]):focus,
    .stApp [data-testid="stBaseButton-secondary"]:focus,
    .stApp button:not([kind="primary"]):not([data-baseweb="tab"]):focus-visible,
    .stApp [data-testid="stBaseButton-secondary"]:focus-visible {
        background-color: #f0fdfa !important;
        color: #0f766e !important;
        -webkit-text-fill-color: #0f766e !important;
        border-color: #0f766e !important;
    }
    .stApp button:not([kind="primary"]):not([data-baseweb="tab"]):hover *,
    .stApp [data-testid="stBaseButton-secondary"]:hover *,
    .stApp button:not([kind="primary"]):not([data-baseweb="tab"]):focus *,
    .stApp [data-testid="stBaseButton-secondary"]:focus * {
        color: #0f766e !important;
        -webkit-text-fill-color: #0f766e !important;
    }
    .stApp button:not([kind="primary"]):not([data-baseweb="tab"]):active,
    .stApp [data-testid="stBaseButton-secondary"]:active {
        background-color: #ccfbf1 !important;
        color: #0f766e !important;
        -webkit-text-fill-color: #0f766e !important;
    }

    /* Nút chính (Primary button) */
    .stApp button[kind="primary"],
    .stApp [data-testid="stBaseButton-primary"] {
        background-color: #0f766e !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        border: 1px solid #0f766e !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
    }
    .stApp button[kind="primary"] *,
    .stApp [data-testid="stBaseButton-primary"] * {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }
    .stApp button[kind="primary"]:hover,
    .stApp [data-testid="stBaseButton-primary"]:hover,
    .stApp button[kind="primary"]:focus,
    .stApp [data-testid="stBaseButton-primary"]:focus {
        background-color: #115e59 !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        border-color: #115e59 !important;
    }

    /* Hero banner */
    .hero {
        padding: 24px 28px;
        border-radius: 16px;
        background: linear-gradient(120deg, #0f2942 0%, #115e59 65%, #0e7490 100%);
        margin-bottom: 1.1rem;
        box-shadow: 0 10px 24px rgba(15, 41, 66, 0.14);
    }
    .hero-tag {
        display: inline-block;
        padding: 4px 11px;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.16);
        color: #f0fdfa !important;
        -webkit-text-fill-color: #f0fdfa !important;
        font-size: 0.76rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        margin-bottom: 10px;
    }
    .hero h1 {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        font-size: 1.85rem;
        margin: 0 0 6px 0;
        line-height: 1.25;
    }
    .hero p {
        color: #e2f1f8 !important;
        -webkit-text-fill-color: #e2f1f8 !important;
        margin: 0;
        font-size: 0.96rem;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background-color: #ffffff;
        padding: 16px 18px;
        border-radius: 14px;
        border: 1px solid #dbe4ee;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] * {
        color: #475569 !important;
        -webkit-text-fill-color: #475569 !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
    }
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] * {
        color: #0f172a !important;
        -webkit-text-fill-color: #0f172a !important;
        font-weight: 700 !important;
    }

    /* Prediction result card */
    .pred-card {
        background: #ffffff;
        border: 1px solid #99f6e4;
        border-left: 5px solid #0f766e;
        border-radius: 14px;
        padding: 20px 24px;
        margin-top: 14px;
        box-shadow: 0 4px 14px rgba(15, 118, 110, 0.08);
    }
    .pred-label {
        color: #475569 !important;
        -webkit-text-fill-color: #475569 !important;
        font-size: 0.92rem;
        font-weight: 600;
        margin-bottom: 4px;
    }
    .pred-value {
        color: #0f172a !important;
        -webkit-text-fill-color: #0f172a !important;
        font-size: 2.05rem;
        font-weight: 800;
        line-height: 1.2;
    }
    .pred-badge {
        display: inline-block;
        margin-top: 8px;
        padding: 4px 10px;
        border-radius: 8px;
        background: #f0fdfa;
        color: #0f766e !important;
        -webkit-text-fill-color: #0f766e !important;
        font-size: 0.86rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

LABELS = {
    "lights": "Lights – Đèn chiếu sáng (Wh)",
    "T1": "T1 – Nhiệt độ phòng khách (°C)",
    "RH_1": "RH_1 – Độ ẩm phòng khách (%)",
    "T2": "T2 – Nhiệt độ phòng bếp/ăn (°C)",
    "RH_2": "RH_2 – Độ ẩm phòng bếp/ăn (%)",
    "T3": "T3 – Nhiệt độ phòng giặt/giặt sấy (°C)",
    "RH_3": "RH_3 – Độ ẩm phòng giặt (%)",
    "T4": "T4 – Nhiệt độ phòng làm việc (°C)",
    "RH_4": "RH_4 – Độ ẩm phòng làm việc (%)",
    "T5": "T5 – Nhiệt độ phòng tắm (°C)",
    "RH_5": "RH_5 – Độ ẩm phòng tắm (%)",
    "T6": "T6 – Nhiệt độ ngoài trời khu vực (°C)",
    "RH_6": "RH_6 – Độ ẩm ngoài trời khu vực (%)",
    "T7": "T7 – Nhiệt độ phòng ủi đồ (°C)",
    "RH_7": "RH_7 – Độ ẩm phòng ủi đồ (%)",
    "T8": "T8 – Nhiệt độ phòng phụ/gác (°C)",
    "RH_8": "RH_8 – Độ ẩm phòng phụ (%)",
    "T9": "T9 – Nhiệt độ phòng cha mẹ (°C)",
    "RH_9": "RH_9 – Độ ẩm phòng cha mẹ (%)",
    "T_out": "T_out – Nhiệt độ trạm khí tượng (°C)",
    "Press_mm_hg": "Press_mm_hg – Áp suất khí quyển (mmHg)",
    "RH_out": "RH_out – Độ ẩm trạm khí tượng (%)",
    "Windspeed": "Windspeed – Tốc độ gió (m/s)",
    "Visibility": "Visibility – Tầm nhìn (km)",
    "Tdewpoint": "Tdewpoint – Điểm sương (°C)",
}

OUTDOOR_FEATURES = {
    "T6",
    "RH_6",
    "T_out",
    "Press_mm_hg",
    "RH_out",
    "Windspeed",
    "Visibility",
    "Tdewpoint",
}


@st.cache_data(show_spinner="Đang tải dữ liệu gốc...")
def load_raw_data(path: Path, modified_at: int, file_size: int) -> pd.DataFrame:
    data = pd.read_csv(path)
    if "date" in data.columns:
        data["date"] = pd.to_datetime(data["date"], errors="coerce")
        data["Appliances"] = pd.to_numeric(data["Appliances"], errors="coerce")
        data = data.dropna(subset=["date", "Appliances"]).sort_values(
            "date", kind="stable"
        )
    return data.reset_index(drop=True)


@st.cache_resource(
    show_spinner="Đang huấn luyện mô hình Batch Gradient Descent...",
    max_entries=20,
)
def train_model(
    path: Path,
    modified_at: int,
    file_size: int,
    learning_rate: float,
    epochs: int,
):
    if learning_rate <= 0:
        raise ValueError("Learning Rate phải lớn hơn 0.")
    if epochs <= 0:
        raise ValueError("Epoch phải lớn hơn 0.")

    (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test,
        scaler_X,
        scaler_y,
        feature_names,
    ) = load_and_preprocess_data(path)

    model = LinearRegression(n_features=X_train.shape[1])
    optimizer = GradientDescent(learning_rate=learning_rate, epochs=epochs)
    model = optimizer.train(model, X_train, y_train)

    pred_test_scaled = model.predict(X_test)
    pred_test = scaler_y.inverse_transform(pred_test_scaled).ravel()
    y_test_original = scaler_y.inverse_transform(y_test).ravel()

    pred_validation_scaled = model.predict(X_validation)
    pred_validation = scaler_y.inverse_transform(pred_validation_scaled).ravel()
    y_validation_original = scaler_y.inverse_transform(y_validation).ravel()

    pred_train_scaled = model.predict(X_train)
    pred_train = scaler_y.inverse_transform(pred_train_scaled).ravel()
    y_train_original = scaler_y.inverse_transform(y_train).ravel()

    baseline_value = float(y_train_original.mean())
    baseline_test = np.full_like(y_test_original, baseline_value)
    mse_test = mean_squared_error(y_test_original, pred_test)
    baseline_mse = mean_squared_error(y_test_original, baseline_test)

    metrics = {
        "MAE": mean_absolute_error(y_test_original, pred_test),
        "MSE": mse_test,
        "RMSE": float(np.sqrt(mse_test)),
        "R² Test": r2_score(y_test_original, pred_test),
        "R² Validation": r2_score(y_validation_original, pred_validation),
        "MAE Validation": mean_absolute_error(
            y_validation_original, pred_validation
        ),
        "R² Train": r2_score(y_train_original, pred_train),
        "R² Baseline": r2_score(y_test_original, baseline_test),
        "MAE Baseline": mean_absolute_error(y_test_original, baseline_test),
        "RMSE Baseline": float(np.sqrt(baseline_mse)),
    }

    return (
        model,
        optimizer,
        scaler_X,
        scaler_y,
        feature_names,
        metrics,
        pred_test,
        y_test_original,
        len(X_train),
        len(X_validation),
        len(X_test),
    )


def classify_consumption(wh: float, df: pd.DataFrame) -> str:
    q33 = float(df["Appliances"].quantile(0.33))
    q66 = float(df["Appliances"].quantile(0.66))
    if wh <= q33:
        return f"Thấp (≤ {q33:.0f} Wh)"
    if wh <= q66:
        return f"Trung bình ({q33:.0f} – {q66:.0f} Wh)"
    return f"Cao (> {q66:.0f} Wh)"


def add_time_features(values: dict, dt: date, tm: time) -> pd.Timestamp:
    timestamp = pd.Timestamp.combine(dt, tm)
    hour = timestamp.hour
    day_of_week = timestamp.day_of_week
    month = timestamp.month

    values["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    values["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    values["day_sin"] = np.sin(2 * np.pi * day_of_week / 7)
    values["day_cos"] = np.cos(2 * np.pi * day_of_week / 7)
    values["month_sin"] = np.sin(2 * np.pi * month / 12)
    values["month_cos"] = np.cos(2 * np.pi * month / 12)
    return timestamp


if not DATA_PATH.exists():
    st.error(f"Không tìm thấy tệp dữ liệu tại: `{DATA_PATH}`.")
    st.stop()

# --- Sidebar ---
with st.sidebar:
    st.markdown("### ⚙️ Cấu hình huấn luyện")
    st.caption(
        "Dùng R² validation để thử siêu tham số. Tập test là giai đoạn cuối "
        "và chỉ nên dùng để đánh giá sau cùng."
    )

    if "lr" not in st.session_state:
        st.session_state.lr = 0.01
    if "epochs" not in st.session_state:
        st.session_state.epochs = 1000

    lr_input = st.number_input(
        "Learning Rate (α)",
        min_value=0.0001,
        max_value=0.5,
        value=float(st.session_state.lr),
        step=0.001,
        format="%.4f",
        key="lr_input",
    )
    epochs_input = st.slider(
        "Số Epoch",
        min_value=100,
        max_value=5000,
        value=int(st.session_state.epochs),
        step=100,
        key="epochs_input",
    )

    def reset_training_defaults():
        st.session_state.lr = 0.01
        st.session_state.epochs = 1000
        st.session_state.lr_input = 0.01
        st.session_state.epochs_input = 1000

    if st.button(
        "Đặt lại mặc định (0.01, 1000)",
        icon=":material/restart_alt:",
        on_click=reset_training_defaults,
        width="stretch",
        key="reset_training",
    ):
        pass

    st.session_state.lr = lr_input
    st.session_state.epochs = epochs_input

    st.divider()
    st.markdown(
        """
        **Kiến trúc mô hình**
        - Thuật toán: `LinearRegression` tự cài đặt
        - Tối ưu hóa: `Batch Gradient Descent`
        - Mục tiêu: `Appliances` (Wh)
        """
    )

data_stat = DATA_PATH.stat()
raw_df = load_raw_data(DATA_PATH, data_stat.st_mtime_ns, data_stat.st_size)
try:
    (
        model,
        optimizer,
        scaler_X,
        scaler_y,
        feature_names,
        metrics,
        pred_test,
        y_test_original,
        n_train,
        n_validation,
        n_test,
    ) = train_model(
        DATA_PATH,
        data_stat.st_mtime_ns,
        data_stat.st_size,
        st.session_state.lr,
        st.session_state.epochs,
    )
except (FloatingPointError, ValueError) as exc:
    st.error(f"Huấn luyện mô hình thất bại: {exc}")
    st.stop()

# --- Hero ---
st.markdown(
    """
    <div class="hero">
        <div class="hero-tag">LINEAR REGRESSION • BATCH GRADIENT DESCENT</div>
        <h1>⚡ Appliances Energy Prediction</h1>
        <p>Dự đoán mức tiêu thụ điện năng thiết bị gia đình (Wh) từ cảm biến môi trường, thời tiết và đặc trưng chu kỳ thời gian</p>
    </div>
    """,
    unsafe_allow_html=True,
)

overview_tab, prediction_tab, evaluation_tab = st.tabs(
    [
        "Tổng quan & hội tụ",
        "Dự đoán tương tác",
        "Đánh giá & phân tích",
    ],
    on_change="rerun",
)

# ==============================================================================
# TAB 1: TỔNG QUAN
# ==============================================================================
with overview_tab:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Tổng số bản ghi", f"{len(raw_df):,}", border=True)
    k2.metric("Đặc trưng đầu vào", len(feature_names), border=True)
    k3.metric(
        "Train / Validation / Test",
        f"{n_train:,} / {n_validation:,} / {n_test:,}",
        border=True,
    )
    k4.metric("R² trên tập Test", f"{metrics['R² Test']:.4f}", border=True)
    st.caption(
        "Chia theo thời gian: "
        f"train đến {raw_df['date'].iloc[n_train - 1]:%d/%m/%Y}, "
        f"validation đến {raw_df['date'].iloc[n_train + n_validation - 1]:%d/%m/%Y}, "
        f"test từ {raw_df['date'].iloc[n_train + n_validation]:%d/%m/%Y}. "
        "Chỉ dùng validation để chọn siêu tham số; giữ test làm đánh giá cuối."
    )
    st.caption(
        f"Pipeline mở rộng {len(feature_names)} biến đầu vào thành "
        f"{model.weights.shape[0]} đặc trưng bậc hai. "
        "Các bộ chuẩn hóa chỉ được fit trên tập train."
    )

    st.markdown("<br>", unsafe_allow_html=True)

    col_left, col_right = st.columns([1.15, 1])
    with col_left:
        st.markdown("### Mẫu dữ liệu gốc")
        st.caption("10 dòng đầu tiên của bộ dữ liệu `energydata_complete.csv`.")
        st.dataframe(
            raw_df.head(10),
            height=345,
            alt="Mười dòng đầu tiên của dữ liệu tiêu thụ điện gia đình",
        )

        with st.expander("Thống kê mô tả các biến tiêu biểu"):
            st.dataframe(
                raw_df[["Appliances", "lights", "T1", "RH_1", "T_out", "RH_out"]]
                .describe()
                .T.round(2),
                alt="Thống kê mô tả các biến tiêu thụ và môi trường tiêu biểu",
            )

    with col_right:
        st.markdown("### Phân bố biến mục tiêu (`Appliances`)")
        st.caption("Phân bố lệch phải với đa số quan sát tập trung ở mức tiêu thụ thấp và trung bình.")
        fig, ax = plt.subplots(figsize=(6, 4.1))
        ax.hist(raw_df["Appliances"], bins=35, color="#0f766e", edgecolor="#ffffff", alpha=0.92)
        median_val = float(raw_df["Appliances"].median())
        mean_val = float(raw_df["Appliances"].mean())
        ax.axvline(median_val, color="#d97706", linestyle="--", linewidth=2, label=f"Trung vị: {median_val:.0f} Wh")
        ax.axvline(mean_val, color="#be123c", linestyle=":", linewidth=2, label=f"Trung bình: {mean_val:.0f} Wh")
        ax.set_xlabel("Mức tiêu thụ điện năng (Wh)")
        ax.set_ylabel("Số bản ghi")
        ax.set_title("Histogram biến mục tiêu Appliances")
        ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")
        ax.grid(True, axis="y", color="#cbd5e1", alpha=0.45)
        plt.tight_layout()
        st.pyplot(
            fig,
            alt="Phân bố mức tiêu thụ Appliances, kèm trung vị và trung bình",
        )
        plt.close(fig)

    st.markdown("### Đường hội tụ Loss của Batch Gradient Descent")
    loss_history = getattr(optimizer, "loss_history", [])
    if len(loss_history) > 0:
        init_loss = float(loss_history[0])
        final_loss = float(loss_history[-1])
        is_diverging = final_loss > init_loss or not np.isfinite(final_loss)

        if is_diverging:
            st.warning(
                f"Loss cuối cùng ({final_loss:.5f}) đang cao hơn hoặc bằng Loss ban đầu ({init_loss:.5f}). "
                f"Hãy thử giảm `Learning Rate` ở thanh bên trái (ví dụ `0.005` hoặc `0.001`) để quá trình tối ưu ổn định hơn."
            )

        c_loss, c_info = st.columns([2.2, 1])
        with c_loss:
            fig, ax = plt.subplots(figsize=(9, 3.4))
            ax.plot(
                range(1, len(loss_history) + 1),
                loss_history,
                color="#0369a1",
                linewidth=2.2,
                label="Train Loss (MSE chuẩn hóa)",
            )
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss")
            ax.set_title(f"Biến thiên Loss qua {len(loss_history):,} Epoch (α = {st.session_state.lr})")
            ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")
            ax.grid(True, color="#cbd5e1", alpha=0.45)
            plt.tight_layout()
            st.pyplot(
                fig,
                alt="Đường hội tụ Loss theo Epoch của Batch Gradient Descent",
            )
            plt.close(fig)

        with c_info:
            reduction_pct = ((init_loss - final_loss) / init_loss * 100) if init_loss != 0 else 0.0
            st.metric("Loss ban đầu", f"{init_loss:.5f}")
            st.metric("Loss hiện tại", f"{final_loss:.5f}")
            st.metric("Thay đổi Loss", f"{-reduction_pct:+.2f}%")
    else:
        st.info("Không tìm thấy `loss_history` trên đối tượng optimizer.")

# ==============================================================================
# TAB 2: DỰ ĐOÁN
# ==============================================================================
with prediction_tab:
    st.markdown("### Thiết lập thông số đầu vào")
    st.caption("Chọn nhanh một kịch bản mẫu hoặc tự điều chỉnh từng thông số trong phạm vi dữ liệu gốc.")
    if metrics["MAE"] > metrics["MAE Baseline"]:
        st.warning(
            "Trên tập test, MAE của mô hình cao hơn baseline dự đoán bằng trung bình "
            "tập train. Hãy xem dự đoán ở đây như minh họa học thuật, chưa nên dùng "
            "làm ước lượng vận hành."
        )

    base_features = [c for c in raw_df.columns if c not in ["date", "Appliances", "rv1", "rv2"]]
    indoor_features = [c for c in base_features if c not in OUTDOOR_FEATURES]
    outdoor_features = [c for c in base_features if c in OUTDOOR_FEATURES]

    if "preset_mode" not in st.session_state:
        st.session_state.preset_mode = "Trung vị chuẩn"
    st.session_state.setdefault("preset_date", date(2016, 1, 11))
    st.session_state.setdefault("preset_time", time(17, 0))

    p1, p2, p3, p4 = st.columns(4)
    if p1.button("Trung vị chuẩn", icon=":material/push_pin:", width="stretch"):
        st.session_state.preset_mode = "Trung vị chuẩn"
        st.session_state.preset_date = date(2016, 1, 11)
        st.session_state.preset_time = time(12, 0)
        st.session_state.date_input_widget = date(2016, 1, 11)
        st.session_state.time_input_widget = time(12, 0)
        for f in base_features:
            st.session_state[f"input_{f}"] = float(raw_df[f].astype(float).median())
    if p2.button("Giờ cao điểm (18:30)", icon=":material/park:", width="stretch"):
        st.session_state.preset_mode = "Giờ cao điểm tối"
        st.session_state.preset_date = date(2016, 1, 18)
        st.session_state.preset_time = time(18, 30)
        st.session_state.date_input_widget = date(2016, 1, 18)
        st.session_state.time_input_widget = time(18, 30)
        high_sample = raw_df[raw_df["Appliances"] >= raw_df["Appliances"].quantile(0.75)]
        ref = high_sample if len(high_sample) > 0 else raw_df
        for f in base_features:
            st.session_state[f"input_{f}"] = float(ref[f].astype(float).median())
    if p3.button("Ban đêm (02:00)", icon=":material/nightlight:", width="stretch"):
        st.session_state.preset_mode = "Ban đêm"
        st.session_state.preset_date = date(2016, 1, 15)
        st.session_state.preset_time = time(2, 0)
        st.session_state.date_input_widget = date(2016, 1, 15)
        st.session_state.time_input_widget = time(2, 0)
        night_sample = raw_df[raw_df["Appliances"] <= raw_df["Appliances"].quantile(0.35)]
        ref = night_sample if len(night_sample) > 0 else raw_df
        for f in base_features:
            st.session_state[f"input_{f}"] = float(ref[f].astype(float).median())
    if p4.button("Mẫu ngẫu nhiên", icon=":material/casino:", width="stretch"):
        st.session_state.preset_mode = "Mẫu thực tế ngẫu nhiên"
        row = raw_df.sample(1, random_state=int(np.random.randint(0, 10000))).iloc[0]
        if pd.notna(row.get("date")):
            st.session_state.preset_date = pd.Timestamp(row["date"]).date()
            st.session_state.preset_time = pd.Timestamp(row["date"]).time().replace(microsecond=0)
            st.session_state.date_input_widget = st.session_state.preset_date
            st.session_state.time_input_widget = st.session_state.preset_time
        for f in base_features:
            st.session_state[f"input_{f}"] = float(row[f])
        st.session_state["actual_target_ref"] = float(row["Appliances"])

    st.caption(f"Kịch bản hiện tại: **{st.session_state.preset_mode}**")

    t1, t2 = st.columns(2)
    with t1:
        selected_date = st.date_input(
            "📅 Ngày quan sát",
            key="date_input_widget",
        )
    with t2:
        selected_time = st.time_input(
            "🕒 Giờ quan sát",
            key="time_input_widget",
        )

    def render_feature_inputs(feat_list: list[str], cols_count: int = 3) -> dict[str, float]:
        collected = {}
        cols = st.columns(cols_count)
        for idx, feat in enumerate(feat_list):
            series = raw_df[feat].astype(float)
            min_val = float(series.min())
            max_val = float(series.max())
            med_val = float(series.median())
            step_val = max((max_val - min_val) / 100.0, 0.01)
            input_key = f"input_{feat}"
            if input_key not in st.session_state:
                st.session_state[input_key] = med_val
            with cols[idx % cols_count]:
                collected[feat] = st.number_input(
                    LABELS.get(feat, feat),
                    min_value=min_val,
                    max_value=max_val,
                    step=float(step_val),
                    format="%.3f",
                    key=input_key,
                )
        return collected

    sub_in, sub_out = st.tabs(["🏠 Cảm biến trong nhà & Đèn", "🌤️ Thời tiết & Môi trường ngoài trời"])
    user_values = {}
    with sub_in:
        user_values.update(render_feature_inputs(indoor_features, cols_count=3))
    with sub_out:
        user_values.update(render_feature_inputs(outdoor_features, cols_count=3))

    if st.button(
        "Dự đoán mức tiêu thụ điện năng",
        type="primary",
        icon=":material/bolt:",
        width="stretch",
    ):
        timestamp = add_time_features(user_values, selected_date, selected_time)
        missing_cols = [c for c in feature_names if c not in user_values]
        if missing_cols:
            st.error(f"Thiếu các đặc trưng đầu vào: {missing_cols}")
        else:
            input_df = pd.DataFrame([[user_values[name] for name in feature_names]], columns=feature_names)
            input_scaled = scaler_X.transform(input_df.to_numpy())
            prediction_scaled = model.predict(input_scaled)
            prediction_wh = float(scaler_y.inverse_transform(prediction_scaled)[0, 0])
            level_text = classify_consumption(
                prediction_wh, raw_df.iloc[:n_train]
            )

            st.markdown(
                f"""
                <div class="pred-card">
                    <div class="pred-label">Ước lượng tại thời điểm {timestamp.strftime("%d/%m/%Y %H:%M")}</div>
                    <div class="pred-value">{prediction_wh:,.2f} Wh</div>
                    <div class="pred-badge">Phân loại tham khảo: {level_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if st.session_state.preset_mode == "Mẫu thực tế ngẫu nhiên" and "actual_target_ref" in st.session_state:
                actual_ref = st.session_state["actual_target_ref"]
                diff_wh = prediction_wh - actual_ref
                m1, m2, m3 = st.columns(3)
                m1.metric("Giá trị thực của dòng mẫu", f"{actual_ref:,.2f} Wh")
                m2.metric("Giá trị dự đoán", f"{prediction_wh:,.2f} Wh")
                m3.metric("Chênh lệch (Dự đoán − Thực)", f"{diff_wh:+,.2f} Wh")

            st.caption(
                "Đây là ước lượng tại cùng thời điểm từ các giá trị cảm biến bạn nhập, "
                "không phải dự báo tương lai nếu chưa biết trước thời tiết/cảm biến "
                "và không phải số đo công tơ trực tiếp."
            )

# ==============================================================================
# TAB 3: ĐÁNH GIÁ MÔ HÌNH
# ==============================================================================
with evaluation_tab:
    st.markdown("### Chỉ số đánh giá trên tập kiểm tra (Test Set)")
    m_cols = st.columns(4)
    m_cols[0].metric("MAE", f"{metrics['MAE']:.2f} Wh")
    m_cols[1].metric("RMSE", f"{metrics['RMSE']:.2f} Wh")
    m_cols[2].metric("MSE", f"{metrics['MSE']:,.1f}")
    m_cols[3].metric("R² Test", f"{metrics['R² Test']:.4f}")

    st.markdown("### Đối chiếu Train / Validation / Test / Baseline")
    b_cols = st.columns(3)
    b_cols[0].metric("R² Train", f"{metrics['R² Train']:.4f}")
    b_cols[1].metric("R² Validation", f"{metrics['R² Validation']:.4f}")
    b_cols[2].metric("R² Test", f"{metrics['R² Test']:.4f}")
    st.caption(
        f"Validation: MAE {metrics['MAE Validation']:.2f} Wh, "
        f"R² {metrics['R² Validation']:.4f}."
    )
    st.caption(
        f"Baseline trung bình train — MAE: {metrics['MAE Baseline']:.2f} Wh, "
        f"RMSE: {metrics['RMSE Baseline']:.2f} Wh, "
        f"R²: {metrics['R² Baseline']:.4f}. "
        "Đối chiếu MAE/RMSE với baseline để biết mô hình có cải thiện sai số thực tế không."
    )

    if metrics["R² Test"] < 0:
        st.warning(
            "R² Test âm nghĩa là sai số bình phương của mô hình lớn hơn khi luôn dự đoán "
            "trung bình của chính tập test. Hãy đối chiếu thêm baseline tính từ trung "
            "bình tập train; chênh lệch validation-test lớn có thể cho thấy quan hệ "
            "giữa cảm biến và mức tiêu thụ thay đổi theo thời gian."
        )
    elif metrics["R² Test"] <= metrics["R² Baseline"] + 0.01:
        st.info(
            "R² Test đang gần mức Baseline trung bình. Mô hình Linear Regression tuyến tính thuần túy có mức giải thích hạn chế "
            "trên dữ liệu có nhiều biến động đột ngột theo hành vi sinh hoạt."
        )
    else:
        st.success(
            f"Mô hình cải thiện R² so với Baseline trung bình ({metrics['R² Baseline']:.4f} → {metrics['R² Test']:.4f})."
        )

    st.markdown("### So sánh giá trị thực và dự đoán (150 mẫu đầu tập Test)")
    n_show = min(150, len(y_test_original))
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(range(n_show), y_test_original[:n_show], label="Giá trị thực (Wh)", color="#0f172a", linewidth=1.9)
    ax.plot(range(n_show), pred_test[:n_show], label="Giá trị dự đoán (Wh)", color="#0f766e", linewidth=1.9, linestyle="--")
    ax.set_xlabel("Chỉ số mẫu (Test Set)")
    ax.set_ylabel("Appliances (Wh)")
    ax.set_title("Đường biến thiên thực tế vs. dự đoán")
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")
    ax.grid(True, color="#cbd5e1", alpha=0.45)
    plt.tight_layout()
    st.pyplot(
        fig,
        alt="Giá trị thực và giá trị dự đoán của 150 mẫu đầu tập Test",
    )
    plt.close(fig)

    sc1, sc2 = st.columns(2)
    with sc1:
        st.markdown("### Tương quan Thực tế vs. Dự đoán")
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        ax.scatter(y_test_original, pred_test, alpha=0.35, s=15, color="#0369a1")
        min_v = min(float(y_test_original.min()), float(pred_test.min()))
        max_v = max(float(y_test_original.max()), float(pred_test.max()))
        ax.plot([min_v, max_v], [min_v, max_v], color="#be123c", linestyle="--", linewidth=1.6, label="Đường y = ŷ")
        ax.set_xlabel("Giá trị thực (Wh)")
        ax.set_ylabel("Giá trị dự đoán (Wh)")
        ax.set_title("Scatter Plot trên tập Test")
        ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")
        ax.grid(True, color="#cbd5e1", alpha=0.45)
        plt.tight_layout()
        st.pyplot(
            fig,
            alt="Tương quan giữa giá trị thực và giá trị dự đoán trên tập Test",
        )
        plt.close(fig)

    with sc2:
        st.markdown("### Phân bố sai số (Residuals)")
        residuals = y_test_original - pred_test
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        ax.hist(residuals, bins=35, color="#0f766e", edgecolor="#ffffff", alpha=0.9)
        ax.axvline(0, color="#be123c", linestyle="--", linewidth=1.6, label="Sai số = 0")
        ax.set_xlabel("Sai số: Thực tế − Dự đoán (Wh)")
        ax.set_ylabel("Số lượng mẫu")
        ax.set_title("Histogram phần dư trên tập Test")
        ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")
        ax.grid(True, axis="y", color="#cbd5e1", alpha=0.45)
        plt.tight_layout()
        st.pyplot(
            fig,
            alt="Phân bố sai số thực tế trừ dự đoán trên tập Test",
        )
        plt.close(fig)

    weights = getattr(model, "weights", None)
    bias = getattr(model, "bias", None)
    weight_names = feature_names
    if hasattr(scaler_X, "named_steps") and "polynomial" in scaler_X.named_steps:
        polynomial = scaler_X.named_steps["polynomial"]
        try:
            weight_names = polynomial.get_feature_names_out(feature_names).tolist()
        except (AttributeError, ValueError):
            weight_names = feature_names

    if weights is not None and len(np.ravel(weights)) == len(weight_names):
        st.markdown("### Top trọng số đặc trưng sau huấn luyện")
        w_arr = np.ravel(weights)
        coef_df = (
            pd.DataFrame(
                {
                    "Đặc trưng": weight_names,
                    "Trọng số (w)": w_arr,
                    "abs_w": np.abs(w_arr),
                }
            )
            .sort_values(by="abs_w", ascending=False)
            .reset_index(drop=True)
        )
        if bias is not None:
            st.caption(f"Hệ số chặn (bias): `{float(np.ravel(bias)[0]):.5f}`")
        st.dataframe(
            coef_df.drop(columns=["abs_w"]).head(15).round(5),
            alt="Mười lăm đặc trưng có trọng số tuyệt đối lớn nhất",
        )

st.markdown("---")
st.caption("Appliances Energy Prediction • Linear Regression tự cài đặt & Batch Gradient Descent")