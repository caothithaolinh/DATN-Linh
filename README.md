# FuelCast VN ⛽

Hệ thống dự báo giá xăng dầu bán lẻ Việt Nam sử dụng Machine Learning (XGBoost, Prophet, LSTM), kết hợp giá dầu thế giới và tỷ giá USD/VND.

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red) ![XGBoost](https://img.shields.io/badge/XGBoost-2.x-orange) ![License](https://img.shields.io/badge/License-MIT-green)

## Demo

![App Screenshot](model_charts/dashboard.jpg)

---

## Tính năng

- Dự báo giá kỳ tiếp theo (~15 ngày) cho 4 loại nhiên liệu: RON 95-III, E5 RON 92-II, DO 0.05S-II, KO
- Dự báo đa bước tới 4 kỳ với khả năng điều chỉnh Brent, WTI, USD/VND theo kịch bản
- Ước tính chi phí nhiên liệu cho doanh nghiệp với phân tích độ nhạy
- Đánh giá mô hình bằng Walk-Forward Validation trên dữ liệu 2026
- Dashboard Streamlit trực quan, hỗ trợ dark mode

---

## Kiến trúc pipeline

```
crawl_fulll.py          →  VN_FuelPrice_Full.csv
processing.py           →  VN_FuelPrice_Processed.csv
train_models.py         →  models/  +  model_results.csv
walk_forward_validation.py  →  wf_results.csv  +  wf_metrics.csv
app.py (Streamlit)      ←  đọc tất cả file trên
```

---

## Mô hình

| Model | Mục tiêu | Walk-Forward MAPE |
|---|---|---|
| XGBoost RON 95-III | RON_95_III_next | ~2.1% |
| XGBoost E5 RON 92-II | E5_RON_92_next | ~2.0% |
| XGBoost DO 0.05S | DO_005S_next | ~2.3% |
| XGBoost KO | KO_next | ~2.1% |
| Prophet | RON_95_III_next | ~9.2% |
| LSTM (2-layer, hidden=64) | RON_95_III_next | ~8.2% |

XGBoost là mô hình chính dùng cho dự báo live trong app. Prophet và LSTM được dùng để so sánh.

---

## Dữ liệu

- **Giá xăng dầu VN**: cào từ PVOIL (bi-monthly, từ 08/2018 đến nay)
- **Brent & WTI**: Yahoo Finance (`BZ=F`, `CL=F`)
- **Tỷ giá USD/VND**: Yahoo Finance (`VNDUSD=X`)
- **Giá vàng**: Yahoo Finance (`GC=F`)

### Features chính

Lag features (lag 1–3), rolling mean/std (window 3, 6), Brent-WTI spread, tỷ lệ DO/RON, pct_change giá dầu, cyclic encoding tháng (sin/cos), USD/VND.

---

## Cài đặt

**Yêu cầu**: Python 3.10+, Chrome browser (cho crawler)

```bash
git clone https://github.com/caothithaolinh/FuelCast-VN.git
cd FuelCast-VN

pip install streamlit xgboost prophet torch scikit-learn plotly \
            pandas numpy matplotlib undetected-chromedriver yfinance
```

---

## Chạy nhanh (dùng data + model có sẵn)

```bash
streamlit run app.py
```

Truy cập `http://localhost:8501`

---

## Chạy lại toàn bộ pipeline

```bash
# 1. Cào dữ liệu mới nhất (cần Chrome)
python crawl_fulll.py

# 2. Feature engineering
python processing.py

# 3. Train models
python train_models.py

# 4. Walk-forward validation
python walk_forward_validation.py

# 5. Chạy app
streamlit run app.py
```

---

## Cấu trúc thư mục

```
FuelCast-VN/
├── app.py                        # Streamlit web app
├── crawl_fulll.py                # Crawler PVOIL + Yahoo Finance
├── processing.py                 # Feature engineering
├── train_models.py               # Train XGBoost / Prophet / LSTM
├── walk_forward_validation.py    # Walk-forward validation
│
├── VN_FuelPrice_Full.csv         # Raw data (crawler output)
├── VN_FuelPrice_Processed.csv    # Processed data (training input)
├── model_results.csv             # Holdout metrics
├── wf_results.csv                # WFV predictions
├── wf_metrics.csv                # WFV metrics
│
├── models/
│   ├── xgb_model_ron95.pkl
│   ├── xgb_model_e5.pkl
│   ├── xgb_model_do.pkl
│   ├── xgb_model_ko.pkl
│   ├── prophet_model.pkl
│   ├── lstm_model.pt
│   ├── lstm_scalers.pkl
│   ├── feature_cols.json
│   └── forecast_multistep.csv
│
├── eda_charts/                   # EDA visualizations
└── model_charts/                 # Model performance charts
```

---

## Các trang trong app

| Trang | Nội dung |
|---|---|
| Tổng quan | Lịch sử giá 4 loại xăng dầu + giá dầu thế giới |
| Hiệu suất model | So sánh WFV metrics, biểu đồ Actual vs Predicted |
| Dự báo giá | Dự báo kỳ tiếp theo + multi-step, what-if scenario |
| Ước tính chi phí | Tính chi phí nhiên liệu doanh nghiệp + sensitivity analysis |

---

## License

MIT
