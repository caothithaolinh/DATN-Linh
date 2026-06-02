"""
Walk-Forward Validation — Du bao gia xang dau VN
Train set: Date < 2026-01-01
Test set:  Date >= 2026-01-01 (expanding window)
Output: wf_results.csv, wf_metrics.csv
"""

import os, warnings, json, sys, pickle
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.dates as mdates
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")

INPUT_FILE  = "VN_FuelPrice_Processed.csv"
MODEL_DIR   = "models"
CHART_DIR   = "model_charts"
os.makedirs(CHART_DIR, exist_ok=True)

CUTOFF = pd.Timestamp("2026-01-01")

FUEL_TARGETS = {
    "ron95": "RON_95_III_next",
    "e5":    "E5_RON_92_next",
    "do":    "DO_005S_next",
    "ko":    "KO_next",
}

COLORS = {"xgb":"#E63946", "prophet":"#2A9D8F", "lstm":"#6A4C93",
          "actual":"#1D3557", "band":"#ADB5BD", "grid":"#E9ECEF", "bg":"#FAFAFA"}

plt.rcParams.update({
    "figure.facecolor": COLORS["bg"], "axes.facecolor": COLORS["bg"],
    "axes.grid": True, "grid.color": COLORS["grid"], "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelsize": 11, "xtick.labelsize": 9, "ytick.labelsize": 9,
})

def fmt_vnd(x, _): return f"{x/1000:.0f}k"
def mape(y_true, y_pred): return np.mean(np.abs((y_true - y_pred) / y_true)) * 100
def rmse(y_true, y_pred): return np.sqrt(mean_squared_error(y_true, y_pred))
def save_chart(fig, name):
    path = os.path.join(CHART_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close(fig)
    print(f"  chart saved: {name}")


# ── Load ──────────────────────────────────────────────────────────────────────
print("=" * 60)
print("  Walk-Forward Validation (2026 test set)")
print("=" * 60)

df = pd.read_csv(INPUT_FILE)
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

with open(os.path.join(MODEL_DIR, "feature_cols.json")) as f:
    FEATURE_COLS = json.load(f)
FEATURE_COLS = [c for c in FEATURE_COLS if c in df.columns]

# Xac dinh test indices (Date >= 2026-01-01)
test_indices = df[df["Date"] >= CUTOFF].index.tolist()
print(f"\n  Data: {len(df)} ky | Features: {len(FEATURE_COLS)}")
print(f"  Train base: {len(df[df['Date'] < CUTOFF])} ky (< 2026)")
print(f"  Test folds: {len(test_indices)} ky (>= 2026)")
print(f"  Test range: {df.loc[test_indices[0], 'Date'].date()} -> {df.loc[test_indices[-1], 'Date'].date()}\n")


# ── LSTM class ────────────────────────────────────────────────────────────────
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32), nn.ReLU(), nn.Linear(32, 1)
        )
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze()

SEQUENCE_LEN = 6


# ══════════════════════════════════════════════════════════════════════════════
# WALK-FORWARD LOOP
# ══════════════════════════════════════════════════════════════════════════════
from xgboost import XGBRegressor
from prophet import Prophet

records = []

for fold_num, test_idx in enumerate(test_indices):
    # Train: tat ca data truoc test_idx (expanding window)
    train_df = df.iloc[:test_idx].copy()
    test_row  = df.iloc[test_idx]

    if len(train_df) < SEQUENCE_LEN + 10:
        print(f"  Fold {fold_num+1}: skip (khong du train data)")
        continue

    X_te = test_row[FEATURE_COLS].values.reshape(1, -1)

    # ── XGBoost cho 4 loai nhien lieu ────────────────────────────────────────
    xgb_preds = {}
    for key, target_col in FUEL_TARGETS.items():
        if target_col not in train_df.columns:
            continue
        df_tr = train_df.dropna(subset=[target_col] + FEATURE_COLS)
        if len(df_tr) < 10:
            continue
        X_tr = df_tr[FEATURE_COLS].values
        y_tr = df_tr[target_col].values

        xgb = XGBRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=4,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
            random_state=42, n_jobs=-1, verbosity=0,
        )
        xgb.fit(X_tr, y_tr, verbose=False)
        xgb_preds[key] = float(xgb.predict(X_te)[0])

    # ── Prophet (chi RON 95-III) ──────────────────────────────────────────────
    pred_prophet = None
    try:
        df_prop = train_df[["Date", "RON_95_III", "Brent_USD"]].rename(
            columns={"Date": "ds", "RON_95_III": "y", "Brent_USD": "brent"}
        ).dropna()
        prophet = Prophet(
            changepoint_prior_scale=0.05, seasonality_prior_scale=10,
            yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False,
        )
        prophet.add_regressor("brent")
        prophet.fit(df_prop)
        future = pd.DataFrame({
            "ds":    [test_row["Date"]],
            "brent": [test_row["Brent_USD"]],
        })
        pred_prophet = float(prophet.predict(future)["yhat"].iloc[0])
    except Exception as e:
        print(f"  Fold {fold_num+1} Prophet error: {e}")
        pred_prophet = xgb_preds.get("ron95", np.nan)

    # ── LSTM (chi RON 95-III) ─────────────────────────────────────────────────
    pred_lstm = None
    target_lstm = "RON_95_III_next"
    if target_lstm in train_df.columns:
        df_lstm_tr = train_df.dropna(subset=[target_lstm] + FEATURE_COLS)
        if len(df_lstm_tr) > SEQUENCE_LEN + 5:
            try:
                scaler_X = MinMaxScaler()
                scaler_y = MinMaxScaler()
                X_sc = scaler_X.fit_transform(df_lstm_tr[FEATURE_COLS].values)
                y_sc = scaler_y.fit_transform(df_lstm_tr[target_lstm].values.reshape(-1, 1)).flatten()

                Xs, ys = [], []
                for i in range(len(X_sc) - SEQUENCE_LEN):
                    Xs.append(X_sc[i:i+SEQUENCE_LEN])
                    ys.append(y_sc[i+SEQUENCE_LEN])
                X_t = torch.FloatTensor(np.array(Xs))
                y_t = torch.FloatTensor(np.array(ys))

                lstm_model = LSTMModel(len(FEATURE_COLS))
                opt  = torch.optim.Adam(lstm_model.parameters(), lr=1e-3)
                crit = nn.HuberLoss()
                lstm_model.train()
                for _ in range(60):
                    opt.zero_grad()
                    loss = crit(lstm_model(X_t), y_t)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(lstm_model.parameters(), 1.0)
                    opt.step()

                lstm_model.eval()
                X_te_sc = scaler_X.transform(X_te)
                last_seq = np.vstack([X_sc[-SEQUENCE_LEN+1:], X_te_sc])
                inp = torch.FloatTensor(last_seq).unsqueeze(0)
                with torch.no_grad():
                    pred_sc = lstm_model(inp).item()
                pred_lstm = float(scaler_y.inverse_transform([[pred_sc]])[0][0])
            except Exception as e:
                print(f"  Fold {fold_num+1} LSTM error: {e}")
                pred_lstm = xgb_preds.get("ron95", np.nan)
        else:
            pred_lstm = xgb_preds.get("ron95", np.nan)
    else:
        pred_lstm = xgb_preds.get("ron95", np.nan)

    # ── Actual values ─────────────────────────────────────────────────────────
    actual_ron95 = test_row.get("RON_95_III_next", test_row.get("RON_95_III", np.nan))

    rec = {
        "Date":   test_row["Date"],
        "Actual": actual_ron95,
    }
    for key in FUEL_TARGETS:
        if key in xgb_preds:
            rec[f"xgb_{key}"] = xgb_preds[key]
        # actual cho tung loai nhien lieu
        target_col = FUEL_TARGETS[key]
        if target_col in test_row.index:
            rec[f"actual_{key}"] = test_row[target_col]

    rec["prophet"] = pred_prophet if pred_prophet is not None else np.nan
    rec["lstm"]    = pred_lstm    if pred_lstm    is not None else np.nan
    records.append(rec)

    print(f"  Fold {fold_num+1:>2} | {test_row['Date'].strftime('%d/%m/%Y')} "
          f"| Actual={actual_ron95:>8,.0f} "
          f"| XGB_ron95={xgb_preds.get('ron95', 0):>8,.0f} "
          f"| Prophet={pred_prophet or 0:>8,.0f} "
          f"| LSTM={pred_lstm or 0:>8,.0f}")

df_wf = pd.DataFrame(records)
df_wf.to_csv("wf_results.csv", index=False, encoding="utf-8-sig")
print(f"\n  Saved wf_results.csv ({len(df_wf)} folds)")


# ══════════════════════════════════════════════════════════════════════════════
# METRICS
# ══════════════════════════════════════════════════════════════════════════════
metrics_rows = []

# XGBoost metrics cho tung loai nhien lieu
for key in FUEL_TARGETS:
    col_pred   = f"xgb_{key}"
    col_actual = f"actual_{key}"
    if col_pred in df_wf.columns and col_actual in df_wf.columns:
        sub = df_wf[[col_actual, col_pred]].dropna()
        if len(sub) > 0:
            y_a = sub[col_actual].values
            y_p = sub[col_pred].values
            metrics_rows.append({
                "model": col_pred,
                "MAE":  round(mean_absolute_error(y_a, y_p), 2),
                "RMSE": round(rmse(y_a, y_p), 2),
                "MAPE": round(mape(y_a, y_p), 4),
            })

# Prophet & LSTM metrics (dung Actual = RON_95_III_next)
for model_col in ["prophet", "lstm"]:
    if model_col in df_wf.columns and "Actual" in df_wf.columns:
        sub = df_wf[["Actual", model_col]].dropna()
        if len(sub) > 0:
            y_a = sub["Actual"].values
            y_p = sub[model_col].values
            metrics_rows.append({
                "model": model_col,
                "MAE":  round(mean_absolute_error(y_a, y_p), 2),
                "RMSE": round(rmse(y_a, y_p), 2),
                "MAPE": round(mape(y_a, y_p), 4),
            })

df_metrics = pd.DataFrame(metrics_rows)
df_metrics.to_csv("wf_metrics.csv", index=False, encoding="utf-8-sig")
print(f"  Saved wf_metrics.csv")


# ══════════════════════════════════════════════════════════════════════════════
# CHARTS
# ══════════════════════════════════════════════════════════════════════════════
print("\n[Charts] Ve bieu do...")

# Chart 1: RON95 Predicted vs Actual
fig, ax = plt.subplots(figsize=(14, 5))
if "Actual" in df_wf.columns:
    ax.plot(df_wf["Date"], df_wf["Actual"], color=COLORS["actual"], lw=2.5, label="Thuc te", zorder=5)
for col, color, label in [
    ("xgb_ron95", COLORS["xgb"],     "XGBoost RON95"),
    ("prophet",   COLORS["prophet"], "Prophet"),
    ("lstm",      COLORS["lstm"],    "LSTM"),
]:
    if col in df_wf.columns:
        ax.plot(df_wf["Date"], df_wf[col], color=color, lw=1.8,
                linestyle="--", label=label)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_vnd))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
plt.xticks(rotation=30, ha="right")
ax.set_title(f"Walk-Forward Validation 2026 — Du bao RON 95 (ky t+1)",
             fontsize=13, fontweight="bold", pad=12)
ax.set_ylabel("VND/lit")
ax.legend(framealpha=0.9)
fig.tight_layout()
save_chart(fig, "wf_predicted_vs_actual.png")

# Chart 2: Metrics comparison
if len(df_metrics) > 0:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    model_names = df_metrics["model"].tolist()
    bar_colors  = [COLORS["xgb"] if "xgb" in m else
                   (COLORS["prophet"] if m == "prophet" else COLORS["lstm"])
                   for m in model_names]
    for ax, metric in zip(axes, ["MAE", "RMSE", "MAPE"]):
        vals = df_metrics[metric].tolist()
        bars = ax.bar(model_names, vals, color=bar_colors, alpha=0.85, width=0.5)
        ax.set_title(metric, fontsize=12, fontweight="bold")
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8)
        for bar, val in zip(bars, vals):
            label = f"{val:.2f}%" if metric == "MAPE" else f"{val:,.0f}"
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.02,
                    label, ha="center", va="bottom", fontsize=8, fontweight="bold")
        if metric != "MAPE":
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_vnd))
    fig.suptitle("Walk-Forward Validation Metrics (2026)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_chart(fig, "wf_metrics_comparison.png")


# ══════════════════════════════════════════════════════════════════════════════
# TONG KET
# ══════════════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print(f"  Walk-Forward Validation ({len(df_wf)} folds) hoan thanh!")
print(f"\n  KET QUA:")
print(f"  {'Model':<15} {'MAE':>10} {'RMSE':>10} {'MAPE':>8}")
print(f"  {'-'*48}")
for _, row in df_metrics.iterrows():
    print(f"  {row['model']:<15} {row['MAE']:>8,.0f}  {row['RMSE']:>8,.0f}  {row['MAPE']:>6.2f}%")
print(f"{'='*60}")
