"""
Training & Evaluation: Du bao gia xang dau VN
Models: XGBoost (4 fuels) | Prophet | LSTM
Input:  VN_FuelPrice_Processed.csv
Output: models/ model_charts/ model_results.csv
"""

import os, warnings, json, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pickle
from datetime import timedelta
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

INPUT_FILE  = "VN_FuelPrice_Processed.csv"
MODEL_DIR   = "models"
CHART_DIR   = "model_charts"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(CHART_DIR, exist_ok=True)

FORECAST_STEPS = 6

FUEL_TARGETS = {
    "ron95": "RON_95_III_next",
    "e5":    "E5_RON_92_next",
    "do":    "DO_005S_next",
    "ko":    "KO_next",
}

FUEL_PRICE_COLS = {
    "ron95": "RON_95_III",
    "e5":    "E5_RON_92_II",
    "do":    "DO_005S_II",
    "ko":    "KO",
}

COLORS = {"xgb":"#E63946", "prophet":"#2A9D8F", "lstm":"#6A4C93",
          "actual":"#1D3557", "grid":"#E9ECEF", "bg":"#FAFAFA"}

plt.rcParams.update({
    "figure.facecolor": COLORS["bg"], "axes.facecolor": COLORS["bg"],
    "axes.grid": True, "grid.color": COLORS["grid"], "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
})

def fmt_vnd(x, _): return f"{x/1000:.0f}k"
def mape(y_true, y_pred): return np.mean(np.abs((y_true - y_pred) / y_true)) * 100
def rmse(y_true, y_pred): return np.sqrt(mean_squared_error(y_true, y_pred))
def save_chart(fig, name):
    path = os.path.join(CHART_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close(fig)
    print(f"    chart saved: {name}")


# ══════════════════════════════════════════════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("  Training gia xang dau VN")
print("=" * 60)

df = pd.read_csv(INPUT_FILE)
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)
print(f"\n[Load] {len(df)} hang | {df['Date'].min().date()} -> {df['Date'].max().date()}")

FEATURE_COLS = [
    "RON_95_III_lag1", "RON_95_III_lag2", "RON_95_III_lag3",
    "RON_95_III_roll3_mean", "RON_95_III_roll6_mean", "RON_95_III_roll3_std",
    "Brent_USD", "Brent_USD_lag1", "Brent_USD_lag2", "Brent_USD_lag3",
    "Brent_USD_roll3_mean", "Brent_USD_roll6_mean",
    "WTI_USD", "WTI_USD_lag1",
    "Brent_WTI_spread", "Brent_USD_pct_chg", "WTI_USD_pct_chg",
    "DO_RON_ratio",
    "USDVND", "USDVND_lag1",
    "Month_sin", "Month_cos", "Quarter", "Year",
]
FEATURE_COLS = [c for c in FEATURE_COLS if c in df.columns]
print(f"  Features: {len(FEATURE_COLS)} cols: {FEATURE_COLS}")

CUTOFF = pd.Timestamp("2026-01-01")
train_df = df[df["Date"] < CUTOFF].copy()
test_df  = df[df["Date"] >= CUTOFF].copy()
print(f"  Train (< 2026): {len(train_df)} | Test (>= 2026): {len(test_df)}")

with open(os.path.join(MODEL_DIR, "feature_cols.json"), "w") as f:
    json.dump(FEATURE_COLS, f)
print(f"  Saved feature_cols.json")


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 1 — 4 XGBoost models (deploy tren toan bo data)
# ══════════════════════════════════════════════════════════════════════════════
print("\n[Model 1] XGBoost — 4 fuels (train tren toan bo data)...")
from xgboost import XGBRegressor

results_rows = []

for key, target_col in FUEL_TARGETS.items():
    if target_col not in df.columns:
        print(f"  SKIP {key}: column {target_col} not found")
        continue

    df_fuel = df.dropna(subset=[target_col] + FEATURE_COLS).copy()
    X_all = df_fuel[FEATURE_COLS].values
    y_all = df_fuel[target_col].values

    xgb_model = XGBRegressor(
        n_estimators=500, learning_rate=0.03, max_depth=4,
        subsample=0.8, colsample_bytree=0.8,
        min_child_weight=3, gamma=0.1,
        random_state=42, n_jobs=-1, verbosity=0,
    )
    xgb_model.fit(X_all, y_all, verbose=False)
    pred_all = xgb_model.predict(X_all)

    mae_v  = mean_absolute_error(y_all, pred_all)
    rmse_v = rmse(y_all, pred_all)
    mape_v = mape(y_all, pred_all)
    r2_v   = r2_score(y_all, pred_all)
    print(f"  [{key}] MAE={mae_v:,.0f}  RMSE={rmse_v:,.0f}  MAPE={mape_v:.2f}%  R2={r2_v:.4f}  (n={len(y_all)})")

    model_path = os.path.join(MODEL_DIR, f"xgb_model_{key}.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(xgb_model, f)

    if key == "ron95":
        with open(os.path.join(MODEL_DIR, "xgb_model.pkl"), "wb") as f:
            pickle.dump(xgb_model, f)

    results_rows.append({
        "model": f"xgb_{key}", "fuel_type": key,
        "MAPE": round(mape_v, 4), "RMSE": round(rmse_v, 2),
        "MAE": round(mae_v, 2), "R2": round(r2_v, 4),
    })

# Feature importance chart ron95
if os.path.exists(os.path.join(MODEL_DIR, "xgb_model_ron95.pkl")):
    with open(os.path.join(MODEL_DIR, "xgb_model_ron95.pkl"), "rb") as f:
        xgb_ron95 = pickle.load(f)
    fig, ax = plt.subplots(figsize=(9, 6))
    importances = pd.Series(xgb_ron95.feature_importances_, index=FEATURE_COLS).sort_values()
    importances.tail(15).plot.barh(ax=ax, color=COLORS["xgb"], alpha=0.8)
    ax.set_title("XGBoost RON95 Feature Importance (Top 15)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Importance Score")
    fig.tight_layout()
    save_chart(fig, "xgb_feature_importance.png")


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 2 — Prophet (holdout: train < 2026, test >= 2026)
# ══════════════════════════════════════════════════════════════════════════════
print("\n[Model 2] Prophet (train < 2026, test >= 2026)...")
from prophet import Prophet

TARGET_PROPHET = "RON_95_III"

df_prophet_train = train_df[["Date", TARGET_PROPHET, "Brent_USD"]].rename(
    columns={"Date": "ds", TARGET_PROPHET: "y", "Brent_USD": "brent"}
).dropna()

prophet_model = Prophet(
    changepoint_prior_scale=0.05,
    seasonality_prior_scale=10,
    yearly_seasonality=True,
    weekly_seasonality=False,
    daily_seasonality=False,
)
prophet_model.add_regressor("brent")
prophet_model.fit(df_prophet_train)

if len(test_df) > 0:
    test_with_next = test_df.dropna(subset=["RON_95_III_next"])
    if len(test_with_next) > 0:
        df_prophet_test = test_with_next[["Date", "Brent_USD"]].rename(columns={"Date": "ds", "Brent_USD": "brent"})
        forecast_prophet = prophet_model.predict(df_prophet_test)
        pred_p = forecast_prophet["yhat"].values
        y_test_p = test_with_next["RON_95_III_next"].values
        n = min(len(pred_p), len(y_test_p))
        mae_p  = mean_absolute_error(y_test_p[:n], pred_p[:n])
        rmse_p = rmse(y_test_p[:n], pred_p[:n])
        mape_p = mape(y_test_p[:n], pred_p[:n])
        print(f"  Prophet MAE={mae_p:,.0f}  RMSE={rmse_p:,.0f}  MAPE={mape_p:.2f}%")
        results_rows.append({
            "model": "prophet", "fuel_type": "ron95",
            "MAPE": round(mape_p, 4), "RMSE": round(rmse_p, 2),
            "MAE": round(mae_p, 2), "R2": None,
        })
    else:
        print("  Prophet: khong du test data co RON_95_III_next")
else:
    print("  Prophet: khong co test data 2026")

with open(os.path.join(MODEL_DIR, "prophet_model.pkl"), "wb") as f:
    pickle.dump(prophet_model, f)
print("  Saved prophet_model.pkl")


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 3 — LSTM (holdout: train < 2026, test >= 2026)
# ══════════════════════════════════════════════════════════════════════════════
print("\n[Model 3] LSTM (train < 2026, test >= 2026)...")
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

SEQUENCE_LEN = 6
HIDDEN_SIZE  = 64
NUM_LAYERS   = 2
EPOCHS       = 150
BATCH_SIZE   = 16
LR           = 1e-3

TARGET_LSTM = "RON_95_III_next"
df_lstm = df.dropna(subset=[TARGET_LSTM] + FEATURE_COLS).copy()

train_lstm = df_lstm[df_lstm["Date"] < CUTOFF]
test_lstm  = df_lstm[df_lstm["Date"] >= CUTOFF]

scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

X_train_raw = train_lstm[FEATURE_COLS].values
y_train_raw = train_lstm[TARGET_LSTM].values

X_train_sc = scaler_X.fit_transform(X_train_raw)
y_train_sc = scaler_y.fit_transform(y_train_raw.reshape(-1, 1)).flatten()

def make_sequences(X, y, seq_len):
    Xs, ys = [], []
    for i in range(len(X) - seq_len):
        Xs.append(X[i:i+seq_len])
        ys.append(y[i+seq_len])
    return np.array(Xs), np.array(ys)

X_seq_tr, y_seq_tr = make_sequences(X_train_sc, y_train_sc, SEQUENCE_LEN)

X_tr_t = torch.FloatTensor(X_seq_tr)
y_tr_t = torch.FloatTensor(y_seq_tr)

dataset = TensorDataset(X_tr_t, y_tr_t)
loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze()

model_lstm = LSTMModel(len(FEATURE_COLS), HIDDEN_SIZE, NUM_LAYERS)
optimizer  = torch.optim.Adam(model_lstm.parameters(), lr=LR)
criterion  = nn.HuberLoss()
scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

train_losses = []
model_lstm.train()
for epoch in range(EPOCHS):
    epoch_loss = 0
    for xb, yb in loader:
        optimizer.zero_grad()
        pred = model_lstm(xb)
        loss = criterion(pred, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model_lstm.parameters(), 1.0)
        optimizer.step()
        epoch_loss += loss.item()
    scheduler.step()
    avg_loss = epoch_loss / len(loader)
    train_losses.append(avg_loss)
    if (epoch + 1) % 30 == 0:
        print(f"    Epoch {epoch+1:>3}/{EPOCHS}  loss={avg_loss:.6f}")

model_lstm.eval()
if len(test_lstm) > SEQUENCE_LEN:
    X_test_raw = test_lstm[FEATURE_COLS].values
    y_test_raw = test_lstm[TARGET_LSTM].values
    X_test_sc  = scaler_X.transform(X_test_raw)
    y_test_sc  = scaler_y.transform(y_test_raw.reshape(-1, 1)).flatten()
    X_combined = np.vstack([X_train_sc[-SEQUENCE_LEN:], X_test_sc])
    y_combined = np.concatenate([y_train_sc[-SEQUENCE_LEN:], y_test_sc])
    X_seq_te, y_seq_te = make_sequences(X_combined, y_combined, SEQUENCE_LEN)
    with torch.no_grad():
        pred_lstm_sc = model_lstm(torch.FloatTensor(X_seq_te)).numpy()
    pred_lstm_vals = scaler_y.inverse_transform(pred_lstm_sc.reshape(-1, 1)).flatten()
    y_test_lstm = scaler_y.inverse_transform(y_seq_te.reshape(-1, 1)).flatten()
    mae_l  = mean_absolute_error(y_test_lstm, pred_lstm_vals)
    rmse_l = rmse(y_test_lstm, pred_lstm_vals)
    mape_l = mape(y_test_lstm, pred_lstm_vals)
    print(f"  LSTM MAE={mae_l:,.0f}  RMSE={rmse_l:,.0f}  MAPE={mape_l:.2f}%")
    results_rows.append({
        "model": "lstm", "fuel_type": "ron95",
        "MAPE": round(mape_l, 4), "RMSE": round(rmse_l, 2),
        "MAE": round(mae_l, 2), "R2": None,
    })
else:
    print("  LSTM: khong du test data 2026 de evaluate")

# Luu scalers fit tren toan bo data de dung cho inference
scaler_X_full = MinMaxScaler()
scaler_y_full = MinMaxScaler()
X_full = df_lstm[FEATURE_COLS].values
y_full = df_lstm[TARGET_LSTM].values
scaler_X_full.fit(X_full)
scaler_y_full.fit(y_full.reshape(-1, 1))

torch.save(model_lstm.state_dict(), os.path.join(MODEL_DIR, "lstm_model.pt"))
with open(os.path.join(MODEL_DIR, "lstm_scalers.pkl"), "wb") as f:
    pickle.dump({
        "scaler_X": scaler_X_full,
        "scaler_y": scaler_y_full,
        "seq_len": SEQUENCE_LEN,
        "feature_cols": FEATURE_COLS,
    }, f)
print("  Saved lstm_model.pt + lstm_scalers.pkl")

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(train_losses, color=COLORS["lstm"], lw=1.8)
ax.set_title("LSTM Training Loss (Huber)", fontsize=13, fontweight="bold")
ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
fig.tight_layout()
save_chart(fig, "lstm_training_loss.png")


# ══════════════════════════════════════════════════════════════════════════════
# MULTI-STEP FORECAST (RON95, 6 ky toi)
# ══════════════════════════════════════════════════════════════════════════════
print("\n[Forecast] Multi-step XGBoost RON95 (6 ky toi)...")

with open(os.path.join(MODEL_DIR, "xgb_model_ron95.pkl"), "rb") as f:
    xgb_ron95 = pickle.load(f)

last_features = dict(zip(FEATURE_COLS, df[FEATURE_COLS].iloc[-1].values))
current_price = df["RON_95_III"].iloc[-1]
last_date = df["Date"].iloc[-1]
forecast_vals = []
forecast_dates = []

for step in range(FORECAST_STEPS):
    X = np.array([last_features[c] for c in FEATURE_COLS]).reshape(1, -1)
    next_price = float(xgb_ron95.predict(X)[0])
    next_date  = last_date + timedelta(days=15)
    forecast_vals.append(next_price)
    forecast_dates.append(next_date)

    if "RON_95_III_lag3" in last_features:
        last_features["RON_95_III_lag3"] = last_features.get("RON_95_III_lag2", current_price)
    if "RON_95_III_lag2" in last_features:
        last_features["RON_95_III_lag2"] = last_features.get("RON_95_III_lag1", current_price)
    if "RON_95_III_lag1" in last_features:
        last_features["RON_95_III_lag1"] = current_price
    if "Brent_USD_lag3" in last_features:
        last_features["Brent_USD_lag3"] = last_features.get("Brent_USD_lag2", last_features.get("Brent_USD", 80))
    if "Brent_USD_lag2" in last_features:
        last_features["Brent_USD_lag2"] = last_features.get("Brent_USD_lag1", last_features.get("Brent_USD", 80))
    if "Brent_USD_lag1" in last_features:
        last_features["Brent_USD_lag1"] = last_features.get("Brent_USD", 80)

    recent = list(df["RON_95_III"].iloc[-(3 - min(step, 2)):]) + forecast_vals
    recent3 = recent[-3:]
    recent6 = (list(df["RON_95_III"].iloc[-(6 - min(step, 5)):]) + forecast_vals)[-6:]
    if "RON_95_III_roll3_mean" in last_features:
        last_features["RON_95_III_roll3_mean"] = np.mean(recent3)
    if "RON_95_III_roll6_mean" in last_features:
        last_features["RON_95_III_roll6_mean"] = np.mean(recent6)
    if "RON_95_III_roll3_std" in last_features:
        last_features["RON_95_III_roll3_std"] = np.std(recent3) if len(recent3) > 1 else 0

    last_features["Month"]     = next_date.month
    last_features["Month_sin"] = np.sin(2 * np.pi * next_date.month / 12)
    last_features["Month_cos"] = np.cos(2 * np.pi * next_date.month / 12)
    last_features["Quarter"]   = (next_date.month - 1) // 3 + 1
    last_features["Year"]      = next_date.year

    current_price = next_price
    last_date = next_date

df_forecast = pd.DataFrame({
    "Date": forecast_dates,
    "Forecast_RON_95_III": [round(v) for v in forecast_vals],
    "Step": range(1, FORECAST_STEPS + 1),
})
df_forecast.to_csv(os.path.join(MODEL_DIR, "forecast_multistep.csv"), index=False, encoding="utf-8-sig")
print("  Saved forecast_multistep.csv")


# ══════════════════════════════════════════════════════════════════════════════
# LUU model_results.csv
# ══════════════════════════════════════════════════════════════════════════════
df_results = pd.DataFrame(results_rows)
df_results.to_csv("model_results.csv", index=False, encoding="utf-8-sig")

print(f"\n{'='*60}")
print(f"  Hoan thanh training!")
print(f"\n  KET QUA:")
print(f"  {'Model':<15} {'Fuel':<8} {'MAE':>10} {'RMSE':>10} {'MAPE':>8}")
print(f"  {'-'*55}")
for _, row in df_results.iterrows():
    print(f"  {row['model']:<15} {row['fuel_type']:<8} {row['MAE']:>8,.0f}  {row['RMSE']:>8,.0f}  {row['MAPE']:>6.2f}%")
print(f"{'='*60}")
