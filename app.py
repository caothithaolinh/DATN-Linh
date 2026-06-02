"""
Ung dung Dự báo gia xang dau VN - Streamlit Web App
"""

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pickle, json
from datetime import timedelta
from sklearn.metrics import mean_absolute_error, mean_squared_error

st.set_page_config(
    page_title="FuelCast VN — Dự báo gia xang dau",
    page_icon="⛽",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');
html, body, [class*="css"] { font-family: 'Be Vietnam Pro', sans-serif; }
.stApp { background: #0F1117; color: #E8EAF0; }
[data-testid="stSidebar"] { background: #161B27; border-right: 1px solid #252D3D; }
[data-testid="stSidebar"] .stMarkdown h2 { color: #F5A623; font-size: 0.85rem; letter-spacing: 0.12em; text-transform: uppercase; font-weight: 600; }
.metric-card { background: linear-gradient(135deg, #1A2035 0%, #1E2640 100%); border: 1px solid #2A3550; border-radius: 12px; padding: 20px 24px; margin-bottom: 12px; position: relative; overflow: hidden; }
.metric-card::before { content: ''; position: absolute; top: 0; left: 0; right: 0; height: 3px; background: var(--accent); }
.metric-card .label { font-size: 0.85rem; color: #8892A4; letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 8px; font-weight: 500; }
.metric-inline{
    display:flex;
    align-items:center;
    justify-content:center;
    gap:8px;
    margin-top:8px;
}

.metric-inline .meta {
    font-size: 0.95rem;
    color: #E1E6F0;
    font-weight: 500;
}

.percent{
    font-family:'Be Vietnam Pro', sans-serif;
    font-size:0.95rem;
    font-weight:500;
    color:#E1E6F0;
    letter-spacing:0;
}

.meta{
    font-size:0.82rem;
    color:#7F8899;
    font-weight:400;
}
.delta-up { color: #FF6B6B; } .delta-down { color: #4ECDC4; } .delta-flat { color: #8892A4; }
.section-header { font-size: 1.1rem; font-weight: 600; color: #C8D0E0; padding: 16px 0 10px 0; border-bottom: 1px solid #252D3D; margin-bottom: 16px; letter-spacing: 0.02em; }
.forecast-row { display: flex; align-items: center; padding: 10px 16px; border-radius: 8px; margin-bottom: 6px; background: #1A2035; border: 1px solid #252D3D; font-family: 'JetBrains Mono', monospace; font-size: 0.88rem; }
.forecast-row .ky { color: #8892A4; width: 30px; }
.forecast-row .date { color: #C8D0E0; flex: 1; }
.forecast-row .price { color: #F5A623; font-weight: 600; text-align: right; }
.chg-up { color: #FF6B6B; font-size: 0.78rem; text-align: right; width: 80px; }
.chg-down { color: #4ECDC4; font-size: 0.78rem; text-align: right; width: 80px; }
.cost-box { background: linear-gradient(135deg, #1E2A1A 0%, #1A2A20 100%); border: 1px solid #2D4A35; border-radius: 12px; padding: 24px; text-align: center; }
.cost-box .cost-label { color: #6B9B7A; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.1em; }
.cost-box .cost-value { font-family: 'JetBrains Mono', monospace; font-size: 2.2rem; font-weight: 700; color: #4ECDC4; }
.cost-box .cost-range { color: #4A7A58; font-size: 0.82rem; margin-top: 4px; }
.badge { display: inline-block; padding: 2px 10px; border-radius: 20px; font-size: 0.72rem; font-weight: 600; letter-spacing: 0.05em; text-transform: uppercase; }
.badge-gold { background: #3A2E0A; color: #F5A623; border: 1px solid #5A4615; }
.badge-green { background: #0A2A1A; color: #4ECDC4; border: 1px solid #1A4A35; }
.badge-red { background: #2A0A0A; color: #FF6B6B; border: 1px solid #4A1515; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
</style>
""", unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    paper_bgcolor="#0F1117", plot_bgcolor="#0F1117",
    font=dict(family="Be Vietnam Pro", color="#C8D0E0", size=12),
    xaxis=dict(gridcolor="#1E2640", zerolinecolor="#252D3D", tickfont=dict(size=11)),
    yaxis=dict(gridcolor="#1E2640", zerolinecolor="#252D3D", tickfont=dict(size=11)),
    margin=dict(l=10, r=10, t=40, b=10),
    legend=dict(bgcolor="rgba(0,0,0,0)", borderwidth=0, font=dict(size=11)),
    hovermode="x unified",
)

COLORS = {
    "ron95": "#E63946", "e5": "#2196F3", "do": "#FF9800", "ko": "#9C27B0",
    "brent": "#1B4F72", "wti": "#117A65",
    "actual": "#E8EAF0", "xgb": "#F5A623", "prophet": "#4ECDC4", "lstm": "#9B72CF",
}

FUEL_LABELS = {
    "RON_95_III":   "RON 95-III",
    "E5_RON_92_II": "E5 RON 92-II",
    "DO_005S_II":   "Dầu DO 0.05S-II",
    "KO":           "Dầu KO",
}

FUEL_KEY_MAP = {
    "RON_95_III":   "ron95",
    "E5_RON_92_II": "e5",
    "DO_005S_II":   "do",
    "KO":           "ko",
}

FUEL_TARGET_MAP = {
    "RON_95_III":   "RON_95_III_next",
    "E5_RON_92_II": "E5_RON_92_next",
    "DO_005S_II":   "DO_005S_next",
    "KO":           "KO_next",
}

# ══════════════════════════════════════════════════════════════════════════════
# DATA & MODEL LOADING
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_data
def load_data():
    df = pd.read_csv("VN_FuelPrice_Processed.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values("Date").reset_index(drop=True)

@st.cache_resource
def load_models():
    models = {}
    for key in ["ron95", "e5", "do", "ko"]:
        try:
            with open(f"models/xgb_model_{key}.pkl", "rb") as f:
                models[f"xgb_{key}"] = pickle.load(f)
        except: pass
    try:
        with open("models/xgb_model.pkl", "rb") as f:
            models["xgb"] = pickle.load(f)
    except: pass
    try:
        with open("models/prophet_model.pkl", "rb") as f:
            models["prophet"] = pickle.load(f)
    except: pass
    try:
        with open("models/feature_cols.json") as f:
            models["feature_cols"] = json.load(f)
    except: pass
    return models

@st.cache_data
def load_results():
    results = {}
    try:
        results["wf"] = pd.read_csv("wf_results.csv")
        results["wf"]["Date"] = pd.to_datetime(results["wf"]["Date"])
    except: pass
    try:
        results["wf_metrics"] = pd.read_csv("wf_metrics.csv")
    except: pass
    try:
        results["holdout"] = pd.read_csv("model_results.csv")
    except: pass
    try:
        fc = pd.read_csv("models/forecast_multistep.csv")
        fc["Date"] = pd.to_datetime(fc["Date"])
        results["forecast"] = fc
    except: pass
    return results

df      = load_data()
models  = load_models()
results = load_results()

FEATURE_COLS = [c for c in models.get("feature_cols", []) if c in df.columns]

# Raw market input columns (khong phai lag/rolling)
RAW_MARKET_COLS = [c for c in ["Brent_USD", "WTI_USD", "USDVND", "Gold_USD"]
                   if c in df.columns]


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def predict_next_fuel(fuel_col, market_overrides=None):
    """Predict ky tiep theo cho 1 loai nhien lieu."""
    key = FUEL_KEY_MAP.get(fuel_col, "ron95")
    model_key = f"xgb_{key}"
    if model_key not in models and "xgb" not in models:
        return None
    mdl = models.get(model_key, models.get("xgb"))
    if not FEATURE_COLS:
        return None
    row = df[FEATURE_COLS].iloc[-1].copy()
    if market_overrides:
        for col, val in market_overrides.items():
            if col in row.index:
                row[col] = val
    return float(mdl.predict(row.values.reshape(1, -1))[0])

def recursive_forecast_fuel(fuel_col, n_steps=4, market_overrides=None):
    """Multi-step recursive forecast cho 1 loai nhien lieu."""
    key = FUEL_KEY_MAP.get(fuel_col, "ron95")
    model_key = f"xgb_{key}"
    if model_key not in models and "xgb" not in models:
        return pd.DataFrame()
    mdl = models.get(model_key, models.get("xgb"))
    if not FEATURE_COLS:
        return pd.DataFrame()

    last_features = dict(zip(FEATURE_COLS, df[FEATURE_COLS].iloc[-1].values))
    current_price = float(df[fuel_col].iloc[-1]) if fuel_col in df.columns else float(df["RON_95_III"].iloc[-1])
    last_date = df["Date"].iloc[-1]

    if market_overrides:
        for col, val in market_overrides.items():
            if col in last_features:
                last_features[col] = val

    records, forecast_vals = [], []
    lag1_key = "RON_95_III_lag1"
    lag2_key = "RON_95_III_lag2"
    lag3_key = "RON_95_III_lag3"

    for step in range(n_steps):
        X = np.array([last_features[c] for c in FEATURE_COLS]).reshape(1, -1)
        next_price = float(mdl.predict(X)[0])
        next_date  = last_date + timedelta(days=15)

        forecast_vals.append(next_price)
        records.append({
            "Ky":     step + 1,
            "Date":   next_date,
            "Forecast": round(next_price),
            "Change":   round(next_price - current_price),
        })

        if lag3_key in last_features:
            last_features[lag3_key] = last_features.get(lag2_key, current_price)
        if lag2_key in last_features:
            last_features[lag2_key] = last_features.get(lag1_key, current_price)
        if lag1_key in last_features:
            last_features[lag1_key] = current_price
        if "Brent_USD_lag3" in last_features:
            last_features["Brent_USD_lag3"] = last_features.get("Brent_USD_lag2", last_features.get("Brent_USD", 80))
        if "Brent_USD_lag2" in last_features:
            last_features["Brent_USD_lag2"] = last_features.get("Brent_USD_lag1", last_features.get("Brent_USD", 80))
        if "Brent_USD_lag1" in last_features:
            last_features["Brent_USD_lag1"] = last_features.get("Brent_USD", 80)

        recent3 = ([df["RON_95_III"].iloc[-2], df["RON_95_III"].iloc[-1]] + forecast_vals)[-3:]
        recent6 = (list(df["RON_95_III"].iloc[-5:]) + forecast_vals)[-6:]
        if "RON_95_III_roll3_mean" in last_features: last_features["RON_95_III_roll3_mean"] = np.mean(recent3)
        if "RON_95_III_roll6_mean" in last_features: last_features["RON_95_III_roll6_mean"] = np.mean(recent6)
        if "RON_95_III_roll3_std"  in last_features: last_features["RON_95_III_roll3_std"]  = np.std(recent3)

        last_features["Month"]     = next_date.month
        last_features["Month_sin"] = np.sin(2 * np.pi * next_date.month / 12)
        last_features["Month_cos"] = np.cos(2 * np.pi * next_date.month / 12)
        last_features["Quarter"]   = (next_date.month - 1) // 3 + 1
        last_features["Year"]      = next_date.year

        current_price = next_price
        last_date     = next_date

    return pd.DataFrame(records)

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ⛽ FuelCast VN")
    st.markdown("---")

    page = st.radio(
        "Điều hướng",
        ["Tổng quan", "Hiệu suất model", "Dự báo giá", "Ước tính chi phí"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    
    # Initialize market_overrides
    market_overrides = {}
    last = df.iloc[-1]
    
    # Only show market inputs on the forecast page
    if page == "Dự báo giá":
        st.markdown("## Thị trường hôm nay")

        for col in RAW_MARKET_COLS:
            default_val = float(last[col]) if pd.notna(last[col]) else 0.0
            if col == "USDVND":
                val = st.number_input("Ty gia USD/VND", value=int(default_val), step=10)
            elif col == "Brent_USD":
                val = st.number_input("Brent (USD/thùng)", value=round(default_val, 2), step=0.5, format="%.2f")
            elif col == "WTI_USD":
                val = st.number_input("WTI (USD/thùng)", value=round(default_val, 2), step=0.5, format="%.2f")
            elif col == "Gold_USD":
                val = st.number_input("Gold (USD/oz)", value=round(default_val, 2), step=1.0, format="%.2f")
            else:
                val = st.number_input(col, value=round(default_val, 2))
            market_overrides[col] = val

        st.markdown("---")
    st.markdown(
        "<div style='color:#4A5568;font-size:0.75rem;line-height:1.5'>"
        "Data: PVOIL · Yahoo Finance<br>"
        "Model: XGBoost · Prophet · LSTM<br>"
        "</div>",
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Tổng quan
# ══════════════════════════════════════════════════════════════════════════════
if page == "Tổng quan":
    st.markdown("# Tổng quan thị trường xăng dầu VN và thế giới")

    # Metric cards
    prev = df.iloc[-2]
    fuels_display = [
        ("RON_95_III",   "RON 95-III",    COLORS["ron95"]),
        ("E5_RON_92_II", "E5 RON 92-II",  COLORS["e5"]),
        ("DO_005S_II",   "Dầu DO 0.05S",  COLORS["do"]),
        ("KO",           "Dầu KO",         COLORS["ko"]),
    ]
    cols = st.columns(4)
    for col, (field, label, color) in zip(cols, fuels_display):
        if field not in df.columns:
            continue
        curr_val  = last[field]
        prev_val  = prev[field]
        delta     = curr_val - prev_val
        delta_cls = "delta-up" if delta > 0 else ("delta-down" if delta < 0 else "delta-flat")
        delta_str = f"{'▲' if delta > 0 else ('▼' if delta < 0 else '●')} {abs(delta):,.0f}VNĐ/L"
        col.markdown(f"""
        <div class="metric-card" style="--accent:{color}">
            <div class="label">{label}</div>
            <div class="value">{curr_val:,.0f}<span style="font-size:1rem;color:#8892A4">VNĐ/L</span></div>
            <div class="delta {delta_cls}">{delta_str}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(f"<div style='color:#4A5568;font-size:0.78rem;margin:-6px 0 16px 0'>Kỳ điều chỉnh gần nhất: {last['Date'].strftime('%d/%m/%Y')}</div>", unsafe_allow_html=True)

    # Time range slider
    n_months = st.select_slider("Khoảng thời gian", options=[6, 12, 24, 36, 48, 99], value=24,
                                format_func=lambda x: "Tất cả" if x == 99 else f"{x} tháng")
    cutoff = df["Date"].max() - pd.DateOffset(months=n_months) if n_months != 99 else df["Date"].min()
    df_view = df[df["Date"] >= cutoff]

    # Chart gop: Gia xang dau VN (truc trai) + Gia dau the gioi (truc phai)
    st.markdown('<div class="section-header">Lịch sử giá xăng dầu VN & giá dầu thế giới</div>', unsafe_allow_html=True)
    fig1 = make_subplots(specs=[[{"secondary_y": True}]])

    fuel_chart_cfg = [
        ("RON_95_III",   "RON 95-III",    COLORS["ron95"]),
        ("E5_RON_92_II", "E5 RON 92-II",  COLORS["e5"]),
        ("DO_005S_II",   "Dầu DO 0.05S-II",   COLORS["do"]),
        ("KO",           "Dầu KO",         COLORS["ko"]),
    ]
    for field, label, color in fuel_chart_cfg:
        if field not in df_view.columns:
            continue
        fig1.add_trace(go.Scatter(
            x=df_view["Date"], y=df_view[field], name=label,
            line=dict(color=color, width=2),
            hovertemplate=f"<b>{label}</b><br>%{{x|%d/%m/%Y}}<br>%{{y:,.0f}}d/lít<extra></extra>",
        ), secondary_y=False)

    world_cfg = [
        ("Brent_USD", "Brent (USD/thùng)", COLORS["brent"]),
        ("WTI_USD",   "WTI (USD/thùng)",   COLORS["wti"]),
    ]
    for field, label, color in world_cfg:
        if field not in df_view.columns:
            continue
        fig1.add_trace(go.Scatter(
            x=df_view["Date"], y=df_view[field], name=label,
            line=dict(color=color, width=2, dash="dash"),
            hovertemplate=f"<b>{label}</b><br>%{{x|%d/%m/%Y}}<br>$%{{y:.2f}}<extra></extra>",
        ), secondary_y=True)

    layout1 = dict(PLOTLY_LAYOUT)
    layout1["legend"] = dict(bgcolor="rgba(0,0,0,0)", borderwidth=0, font=dict(size=11),
                             orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.25)
    fig1.update_yaxes(
        title_text="VNĐ/L",
        tickformat=",",
        secondary_y=False,
        gridcolor="#1E2640",
        title_font=dict(color="#C8D0E0"),
    )
    fig1.update_yaxes(
        title_text="USD/thùng (Brent & WTI)",
        secondary_y=True,
        gridcolor="rgba(0,0,0,0)",
        title_font=dict(color=COLORS["brent"]),
    )
    st.plotly_chart(fig1, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — HIEU SUAT MODEL
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Hiệu suất model":
    st.markdown("# Đánh giá hiệu suất mô hình dự báo")

    if True:
        if "wf_metrics" in results:
            m = results["wf_metrics"]

            st.markdown(
                '<div class="section-header">Metrics — WFV 2026</div>',
                unsafe_allow_html=True
            )

            # =========================
            # METRIC CARDS - RON95 ONLY
            # =========================
            model_list = m["model"].tolist() if "model" in m.columns else []
            # Filter only RON95 models: xgb_ron95, prophet, lstm
            model_list_ron95 = [x for x in model_list if "ron95" in x.lower() or x.lower() in ["prophet", "lstm"]]

            n_cols = min(len(model_list_ron95), 4)

            if n_cols > 0:
                metric_cols = st.columns(n_cols)

                for i, model_name in enumerate(model_list_ron95[:n_cols]):

                    row = m[m["model"] == model_name]

                    if row.empty:
                        continue

                    if "xgb" in model_name.lower():
                        color = COLORS["xgb"]
                        display_label = "XGBoost"
                    elif "prophet" in model_name.lower():
                        color = COLORS["prophet"]
                        display_label = "Prophet"
                    else:
                        color = COLORS["lstm"]
                        display_label = "LSTM"

                    mape = row["MAPE"].values[0]
                    mae = row["MAE"].values[0]

                    metric_cols[i].markdown(
                        f"""
                        <div class="metric-card" style="--accent:{color}">
                        <div class="label">{display_label}</div>
                        <div class="metric-inline" style="justify-content:center;">
                        <span class="meta">MAPE: {mape:.2f}% | MAE: {mae:,.0f}VNĐ</span>
                        </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                        )

            # =========================
            # FULL TABLE - RON95 ONLY
            # =========================
            st.markdown(
                '<div class="section-header">Bảng so sánh MAPE / RMSE / MAE (RON 95-III)</div>',
                unsafe_allow_html=True
            )

            # Filter dataframe for RON95 models only: xgb_ron95, prophet, lstm
            m_ron95 = m[m["model"].str.lower().isin(["xgb_ron95", "prophet", "lstm"])].copy()
            
            # Add units and friendly labels to display
            m_display = m_ron95.copy()
            if "model" in m_display.columns:
                m_display["model"] = m_display["model"].apply(
                    lambda x: "XGBoost" if "xgb" in str(x).lower()
                    else ("Prophet" if "prophet" in str(x).lower() else ("LSTM" if "lstm" in str(x).lower() else x))
                )
            if "MAE" in m_display.columns:
                m_display["MAE"] = m_display["MAE"].apply(lambda x: f"{x:,.0f}VNĐ")
            if "RMSE" in m_display.columns:
                m_display["RMSE"] = m_display["RMSE"].apply(lambda x: f"{x:,.0f}VNĐ")
            if "MAPE" in m_display.columns:
                m_display["MAPE"] = m_display["MAPE"].apply(lambda x: f"{x:.4f}%")

            st.dataframe(
                m_display.style.set_properties(**{'text-align': 'center'})
                                .set_table_styles([
                                    {'selector': 'th', 'props': [('text-align', 'center')]},
                                    {'selector': 'td', 'props': [('text-align', 'center')]},
                                ]),
                use_container_width=True,
                hide_index=True,
            )

        if "wf" in results:
            wf = results["wf"]
            st.markdown('<div class="section-header">📉 Dự đoán vs Thực tế - RON 95</div>', unsafe_allow_html=True)

            fig = go.Figure()
            if "Actual" in wf.columns:
                fig.add_trace(go.Scatter(x=wf["Date"], y=wf["Actual"],
                                         name="Thực tế", line=dict(color=COLORS["actual"], width=2.5)))

            model_chart_cfg = [
                ("xgb_ron95", COLORS["xgb"],     "XGBoost"),
                ("prophet",   COLORS["prophet"], "Prophet"),
                ("lstm",      COLORS["lstm"],    "LSTM"),
            ]
            for col, color, label in model_chart_cfg:
                if col in wf.columns:
                    fig.add_trace(go.Scatter(x=wf["Date"], y=wf[col],
                                             name=label,
                                             line=dict(color=color, width=1.5, dash="dash")))
            fig.update_layout(**PLOTLY_LAYOUT, height=380,
                              title="Walk-Forward Validation 2026 — Dự đoán vs Thực tế",
                              yaxis_tickformat=",", yaxis_title="VNĐ/L")
            st.plotly_chart(fig, use_container_width=True)

            # Error boxplot (moved up)
            st.markdown('<div class="section-header">Phân phối sai số tuyệt đối</div>', unsafe_allow_html=True)
            fig_box = go.Figure()
            for col, color, label in model_chart_cfg:
                if col in wf.columns and "Actual" in wf.columns:
                    err = (wf["Actual"] - wf[col]).abs().dropna()
                    fig_box.add_trace(go.Box(y=err, name=label, marker_color=color, boxmean=True))
            fig_box.update_layout(**PLOTLY_LAYOUT, height=320,
                                  yaxis_title="Sai số tuyệt đối (VNĐ/L)",
                                  yaxis_tickformat=",")
            st.plotly_chart(fig_box, use_container_width=True)

            # Chart cho tung loai nhien lieu (XGBoost)
            st.markdown('<div class="section-header">Dự đoán vs Thực tế — 4 loại nhiên liệu (XGBoost)</div>', unsafe_allow_html=True)
            fuel_wf_cfg = [
                ("xgb_ron95", "actual_ron95", "RON 95-III",   COLORS["ron95"]),
                ("xgb_e5",    "actual_e5",    "E5 RON 92-II", COLORS["e5"]),
                ("xgb_do",    "actual_do",    "DO 0.05S-II",  COLORS["do"]),
                ("xgb_ko",    "actual_ko",    "Dầu KO",        COLORS["ko"]),
            ]
            available = [(p, a, l, c) for p, a, l, c in fuel_wf_cfg if p in wf.columns and a in wf.columns]
            if available:
                fig_fuels = go.Figure()
                for pred_col, actual_col, label, color in available:
                    sub = wf[[pred_col, actual_col, "Date"]].dropna()
                    fig_fuels.add_trace(go.Scatter(
                        x=sub["Date"], y=sub[actual_col],
                        name=f"Thực tế {label}", line=dict(color=color, width=2),
                    ))
                    fig_fuels.add_trace(go.Scatter(
                        x=sub["Date"], y=sub[pred_col],
                        name=f"Dự báo {label}", line=dict(color=color, width=1.5, dash="dash"),
                    ))
                fig_fuels.update_layout(**PLOTLY_LAYOUT, height=400,
                                        title="XGBoost — 4 loại nhiên liệu",
                                        yaxis_tickformat=",", yaxis_title="VNĐ/L")
                st.plotly_chart(fig_fuels, use_container_width=True)
        else:
            st.info("Chua co du lieu WFV. Chay walk_forward_validation.py truoc.")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Dự báo GIA
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Dự báo giá":
    st.markdown("# Dự báo giá xăng dầu — 4 loại nhiên liệu chính")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown('<div class="section-header">Cài đặt dự báo</div>', unsafe_allow_html=True)
        n_steps = st.slider("Số kỳ dự báo (tối đa 4)", 1, 4, 4)
        
        fuel_col = st.selectbox("Loại nhiên liệu",
                                list(FUEL_LABELS.keys()),
                                format_func=lambda x: FUEL_LABELS[x])
        fuel_label = FUEL_LABELS[fuel_col]
        fuel_color = COLORS[FUEL_KEY_MAP[fuel_col]]

        st.markdown(f'<div class="section-header">Chi tiết dự báo {fuel_label}</div>', unsafe_allow_html=True)
        df_fc_fuel = recursive_forecast_fuel(fuel_col, n_steps, market_overrides)
        if not df_fc_fuel.empty:
            for _, row in df_fc_fuel.iterrows():
                chg     = row["Change"]
                chg_cls = "chg-up" if chg > 0 else ("chg-down" if chg < 0 else "delta-flat")
                chg_str = f"{'▲' if chg > 0 else ('▼' if chg < 0 else '●')}{abs(chg):,.0f} VNĐ"
                st.markdown(f"""
                <div class="forecast-row">
                    <span class="ky">K{int(row['Ky'])}</span>
                    <span class="date">{row['Date'].strftime('%d/%m/%Y')}</span>
                    <span class="price">{row['Forecast']:,} VNĐ</span>
                    <span class="{chg_cls}">{chg_str}</span>
                </div>
                """, unsafe_allow_html=True)

    with col2:
        st.markdown(f'<div class="section-header">Biểu đồ dự báo — {fuel_label}</div>', unsafe_allow_html=True)

        fig = go.Figure()
        
        if fuel_col in df.columns:
            # Lich su 30 ky
            fig.add_trace(go.Scatter(
                x=df["Date"].tail(30), y=df[fuel_col].tail(30),
                name=f"Lịch sử {fuel_label}",
                line=dict(color=fuel_color, width=2),
                hovertemplate=f"{fuel_label}: %{{y:,.0f}} VNĐ<extra></extra>",
            ))
            # Forecast
            df_fc = recursive_forecast_fuel(fuel_col, n_steps, market_overrides)
            if not df_fc.empty:
                # Bridge
                bridge_x = [df["Date"].iloc[-1], df_fc["Date"].iloc[0]]
                bridge_y = [float(df[fuel_col].iloc[-1]), df_fc["Forecast"].iloc[0]]
                fig.add_trace(go.Scatter(
                    x=bridge_x, y=bridge_y,
                    line=dict(color=fuel_color, width=1.5, dash="dot"),
                    showlegend=False, hoverinfo="skip",
                ))
                fig.add_trace(go.Scatter(
                    x=df_fc["Date"], y=df_fc["Forecast"],
                    name=f"Dự báo {fuel_label}",
                    mode="lines+markers",
                    line=dict(color=fuel_color, width=2, dash="dash"),
                    marker=dict(size=7, color=fuel_color, symbol="circle"),
                    hovertemplate=f"Dự báo {fuel_label}: %{{y:,.0f}} VNĐ<extra></extra>",
                ))

        x_today = df["Date"].iloc[-1].to_pydatetime()
        fig.add_vline(x=x_today, line_dash="dot", line_color="#4A5568", line_width=1.5)
        fig.add_annotation(x=x_today, y=1, yref="paper", text="Hôm nay",
                           showarrow=False, font=dict(color="#6B7280"), yanchor="bottom")
        fig.update_layout(**PLOTLY_LAYOUT, height=500,
                          title=f"Dự báo {n_steps} kỳ tới — {fuel_label}",
                          yaxis_tickformat=",", yaxis_title="VNĐ/L")
        st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — ƯỚC TÍNH CHI PHÍ
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Ước tính chi phí":
    st.markdown("# 💰 Ước tính chi phí nhiên liệu doanh nghiệp")

    # ── Inputs ────────────────────────────────────────────────────────────────
    inp1, inp2, inp3 = st.columns([3, 3, 3])
    with inp1:
        fuel_type = st.selectbox("Loại nhiên liệu",
                                  list(FUEL_LABELS.keys()),
                                  format_func=lambda x: FUEL_LABELS[x])
    with inp2:
        volume = st.number_input("Lượng tiêu thụ (lít/kỳ)",
                                  min_value=100, max_value=1_000_000,
                                  value=10_000, step=500)
    with inp3:
        margin = st.slider("Biên dự phòng (%)", 0, 20, 5)

    st.markdown("---")

    # ── Tính toán (chỉ 1 kỳ tới) ──────────────────────────────────────────────
    n_periods = 1
    df_fc2 = recursive_forecast_fuel(fuel_type, n_periods, market_overrides)
    curr_price = float(df[fuel_type].iloc[-1]) if fuel_type in df.columns else 0.0

    if df_fc2.empty:
        st.warning("Không tải được model. Kiểm tra lại thư mục models/.")
        st.stop()

    next_price = float(df_fc2["Forecast"].iloc[0])
    curr_cost = curr_price * volume
    next_cost = next_price * volume
    next_cost_buf = next_cost * (1 + margin / 100)
    cost_diff = next_cost - curr_cost
    cost_diff_pct = (cost_diff / curr_cost * 100) if curr_cost else 0

    delta_price = next_price - curr_price
    is_up = delta_price > 0
    is_down = delta_price < 0

    # ── Row 1: 4 KPI cards ────────────────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)

    with k1:
        st.markdown(f"""
        <div class="metric-card" style="--accent:#8892A4">
            <div class="label">Giá hiện tại</div>
            <div class="value" style="font-family:'JetBrains Mono',monospace;font-size:1.5rem;font-weight:600;color:#F0F2F8">
                {curr_price:,.0f}<span style="font-size:0.9rem;color:#8892A4"> VNĐ/L</span>
            </div>
            <div class="delta delta-flat">{df['Date'].iloc[-1].strftime('%d/%m/%Y')}</div>
        </div>
        """, unsafe_allow_html=True)

    with k2:
        d_cls = "delta-up" if is_up else ("delta-down" if is_down else "delta-flat")
        d_icon = "▲" if is_up else ("▼" if is_down else "●")
        d_color = "#FF6B6B" if is_up else ("#4ECDC4" if is_down else "#8892A4")
        st.markdown(f"""
        <div class="metric-card" style="--accent:{d_color}">
            <div class="label">Dự báo kỳ tới</div>
            <div class="value" style="font-family:'JetBrains Mono',monospace;font-size:1.5rem;font-weight:600;color:#F0F2F8">
                {next_price:,.0f}<span style="font-size:0.9rem;color:#8892A4"> VNĐ/L</span>
            </div>
            <div class="delta {d_cls}">{d_icon} {abs(delta_price):,.0f}đ so kỳ hiện tại</div>
        </div>
        """, unsafe_allow_html=True)

    with k3:
        cost_cls = "delta-up" if cost_diff > 0 else ("delta-down" if cost_diff < 0 else "delta-flat")
        cost_icon = "▲" if cost_diff > 0 else ("▼" if cost_diff < 0 else "●")
        st.markdown(f"""
        <div class="metric-card" style="--accent:#4ECDC4">
            <div class="label">Chi phí kỳ hiện tại</div>
            <div class="value" style="font-family:'JetBrains Mono',monospace;font-size:1.5rem;font-weight:600;color:#4ECDC4">
                {curr_cost/1e6:.2f}<span style="font-size:0.9rem;color:#8892A4"> VNĐ</span>
            </div>
            <div class="delta delta-flat">{volume:,.0f} lít × {curr_price:,.0f}VNĐ</div>
        </div>
        """, unsafe_allow_html=True)

    with k4:
        buf_color = "#FF6B6B" if cost_diff > 0 else "#4ECDC4"
        diff_sign = "▲" if cost_diff > 0 else ("▼" if cost_diff < 0 else "●")
        st.markdown(f"""
        <div class="metric-card" style="--accent:{buf_color}">
            <div class="label">Chi phí kỳ tới (+{margin}%)</div>
            <div class="value" style="font-family:'JetBrains Mono',monospace;font-size:1.5rem;font-weight:600;color:{buf_color}">
                {next_cost_buf/1e6:.2f}<span style="font-size:0.9rem;color:#8892A4"> VNĐ đ</span>
            </div>
            <div class="delta" style="color:{buf_color}">{diff_sign} {abs(cost_diff_pct):.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")

    # ── Row 2: So sánh kỳ hiện tại vs kỳ tới ────────────────────────────────────
    st.markdown('<div class="section-header">📊 So sánh chi phí kỳ hiện tại vs kỳ tới</div>', unsafe_allow_html=True)

    comp_col1, comp_col2, comp_col3 = st.columns([1.2, 1.2, 1])

    with comp_col1:
        st.markdown(f"""
        <div style="background:linear-gradient(135deg,#1A2035,#16212C);border:1px solid #252D3D;
                    border-radius:12px;padding:20px;text-align:center">
            <div style="font-size:0.75rem;color:#8892A4;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:8px">
                Kỳ hiện tại
            </div>
            <div style="font-family:'JetBrains Mono',monospace;font-size:1.8rem;font-weight:700;color:#F0F2F8;margin-bottom:4px">
                {curr_cost/1e6:.2f} triệu VNĐ
            </div>
            <div style="font-size:0.8rem;color:#8892A4">
                {curr_price:,.0f} VNĐ/L × {volume:,.0f}L
            </div>
        </div>
        """, unsafe_allow_html=True)

    with comp_col2:
        icon = "▲" if cost_diff > 0 else ("▼" if cost_diff < 0 else "●")
        color = "#FF6B6B" if cost_diff > 0 else ("#4ECDC4" if cost_diff < 0 else "#8892A4")
        st.markdown(f"""
        <div style="background:linear-gradient(135deg,#1A2035,#16212C);border:2px solid {color};
                    border-radius:12px;padding:20px;text-align:center">
            <div style="font-size:0.75rem;color:{color};text-transform:uppercase;letter-spacing:0.08em;margin-bottom:8px;font-weight:700">
                Kỳ tới (dự báo)
            </div>
            <div style="font-family:'JetBrains Mono',monospace;font-size:1.8rem;font-weight:700;color:{color};margin-bottom:4px">
                {next_cost/1e6:.2f} triệu VNĐ
            </div>
            <div style="font-size:0.8rem;color:#8892A4">
                {next_price:,.0f} VNĐ/L × {volume:,.0f}L
            </div>
        </div>
        """, unsafe_allow_html=True)

    with comp_col3:
        color = "#FF6B6B" if cost_diff > 0 else ("#4ECDC4" if cost_diff < 0 else "#8892A4")
        icon = "▲" if cost_diff > 0 else ("▼" if cost_diff < 0 else "●")
        st.markdown(f"""
        <div style="background:linear-gradient(135deg,#1A2035,#16212C);border:1px solid #252D3D;
                    border-radius:12px;padding:20px;text-align:center">
            <div style="font-size:0.75rem;color:#8892A4;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:8px">
                Chênh lệch
            </div>
            <div style="font-family:'JetBrains Mono',monospace;font-size:1.3rem;font-weight:700;color:{color};margin-bottom:4px">
                {icon} {abs(cost_diff)/1e6:.2f}VNĐ
            </div>
            <div style="font-size:0.8rem;color:{color}">
                {icon} {abs(cost_diff_pct):.1f}%
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")

    # ── Row 3: Khuyến nghị hành động ───────────────────────────────────────────
    st.markdown('<div class="section-header">💡 Khuyến nghị hành động</div>', unsafe_allow_html=True)

    if is_up:
        accent   = "#F5A623"
        title    = "⚠️ Giá có xu hướng TĂNG"
        bg       = "linear-gradient(135deg,#2A1F0A,#1E1708)"
        border   = "#5A4615"
        items    = [
            "Điều chỉnh ngân sách nhiên liệu kỳ tới lên ít nhất " + f"{(delta_price/curr_price*100):.1f}%.",
            "Cân nhắc nạp nhiên liệu sớm trước kỳ điều chỉnh nếu có kho chứa.",
            "Tối ưu lộ trình vận chuyển để giảm tiêu hao nhiên liệu.",
            "Rà soát hợp đồng vận tải — cập nhật phụ phí nhiên liệu nếu cần.",
            "Theo dõi sát diễn biến Brent và tỷ giá USD/VNĐ hàng tuần.",
        ]
    elif is_down:
        accent   = "#4ECDC4"
        title    = "✅ Giá có xu hướng GIẢM"
        bg       = "linear-gradient(135deg,#0A2A1A,#081E14)"
        border   = "#1A4A35"
        items    = [
            "Điều chỉnh ngân sách nhiên liệu kỳ tới xuống khoảng " + f"{abs(delta_price/curr_price*100):.1f}%.",
            "Tận dụng giá thấp — xem xét mở rộng lịch vận hành.",
            "Tái phân bổ ngân sách tiết kiệm sang bảo trì phương tiện.",
            "Theo dõi xu hướng để dự báo kỳ đảo chiều tăng trở lại.",
            "Cập nhật báo cáo chi phí nhiên liệu cho ban quản lý.",
        ]
    else:
        accent   = "#8892A4"
        title    = "📊 Giá ổn định"
        bg       = "linear-gradient(135deg,#1A2035,#161B27)"
        border   = "#252D3D"
        items    = [
            "Duy trì ngân sách và kế hoạch vận hành hiện tại.",
            "Theo dõi thị trường — ổn định ngắn hạn không đảm bảo dài hạn.",
            "Đánh giá hiệu suất tiêu thụ nhiên liệu của đội phương tiện.",
            "Cập nhật kịch bản ngân sách nếu Brent biến động >5 USD.",
            "Chuẩn bị phương án ứng phó cho kỳ điều chỉnh tiếp theo.",
        ]

    items_html = "".join(
        f'<div style="display:flex;gap:10px;margin-bottom:10px;align-items:flex-start">'
        f'<span style="color:{accent};font-weight:700;min-width:18px">{i+1}.</span>'
        f'<span style="color:#C8D0E0;font-size:0.9rem;line-height:1.5">{item}</span>'
        f'</div>'
        for i, item in enumerate(items)
    )
    st.markdown(f"""
    <div style="background:{bg};border:1px solid {border};border-radius:12px;
                padding:20px 22px;position:relative;overflow:hidden;">
        <div style="position:absolute;top:0;left:0;right:0;height:3px;background:{accent}"></div>
        <div style="font-size:0.95rem;font-weight:700;color:{accent};margin-bottom:16px">{title}</div>
        {items_html}
    </div>
    """, unsafe_allow_html=True)