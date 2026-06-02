"""
Pipeline xử lý dữ liệu giá xăng dầu VN
────────────────────────────────────────
Input:  VN_FuelPrice_Full.csv  (output từ crawler)
Output: VN_FuelPrice_Processed.csv

Chạy:
    pip install pandas numpy
    python data_processing.py
"""

import pandas as pd
import numpy as np
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

INPUT_FILE  = "VN_FuelPrice_Full.csv"
OUTPUT_FILE = "VN_FuelPrice_Processed.csv"


def load_data(path):
    print(f"[1/6] Load data từ {path}...")
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    print(f"      Shape gốc: {df.shape}")
    print(f"      Date range: {df['Date'].min().date()} → {df['Date'].max().date()}")
    return df


def drop_useless_columns(df):
    print("\n[2/6] Loại cột quá nhiều missing (>90%)...")

    # Tính % missing
    missing_pct = df.isnull().mean() * 100
    drop_cols = missing_pct[missing_pct > 90].index.tolist()

    # Loại thêm _diff của các cột bị drop
    extra = [c + "_diff" for c in drop_cols if c + "_diff" in df.columns]
    drop_cols = list(set(drop_cols + extra))

    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)
    print(f"      Dropped: {drop_cols}")
    print(f"      Còn lại: {list(df.columns)}")
    return df


def fix_missing_values(df):
    print("\n[3/6] Xử lý missing values...")

    # Các cột giá: interpolate tuyến tính
    price_cols = [c for c in df.columns if c not in ["Date"] and not c.endswith("_diff")]
    for col in price_cols:
        n_missing = df[col].isnull().sum()
        if n_missing > 0:
            df[col] = df[col].interpolate(method="linear")
            # Round về số nguyên cho giá VNĐ
            if df[col].max() > 1000:
                df[col] = df[col].round(0)
            print(f"      {col}: interpolate {n_missing} hàng")

    # Cột _diff: recalculate từ giá gốc
    fuel_cols = ["RON_95_III", "E5_RON_92_II", "DO_005S_II", "KO"]
    for col in fuel_cols:
        if col in df.columns:
            diff_col = col + "_diff"
            df[diff_col] = df[col].diff().fillna(0)

    return df


def feature_engineering(df):
    print("\n[4/6] Feature engineering...")

    target = "RON_95_III"

    # ── Lag features ──────────────────────────────────────────
    lag_features = {
        target:       [1, 2, 3],
        "E5_RON_92_II": [1],
        "DO_005S_II": [1],
        "Brent_USD":  [1, 2, 3],
        "WTI_USD":    [1],
        "USDVND":     [1],
        "Gold_USD":   [1],
    }
    for col, lags in lag_features.items():
        if col in df.columns:
            for lag in lags:
                df[f"{col}_lag{lag}"] = df[col].shift(lag)

    # ── Rolling statistics ─────────────────────────────────────
    for col in [target, "Brent_USD", "WTI_USD"]:
        if col in df.columns:
            df[f"{col}_roll3_mean"] = df[col].rolling(3).mean()
            df[f"{col}_roll6_mean"] = df[col].rolling(6).mean()
            df[f"{col}_roll3_std"]  = df[col].rolling(3).std()

    # ── Percent change (tốc độ thay đổi) ──────────────────────
    for col in ["Brent_USD", "WTI_USD", "USDVND", "Gold_USD"]:
        if col in df.columns:
            df[f"{col}_pct_chg"] = df[col].pct_change() * 100

    # ── Spread & ratio features ────────────────────────────────
    if "Brent_USD" in df.columns and "WTI_USD" in df.columns:
        df["Brent_WTI_spread"] = df["Brent_USD"] - df["WTI_USD"]

    if "DO_005S_II" in df.columns:
        df["DO_RON_ratio"] = df["DO_005S_II"] / df[target]

    # ── Time features ──────────────────────────────────────────
    df["Month"]   = df["Date"].dt.month
    df["Quarter"] = df["Date"].dt.quarter
    df["Year"]    = df["Date"].dt.year

    # Sin/cos encoding cho tháng (tránh 12→1 bị hiểu là bước nhảy lớn)
    df["Month_sin"] = np.sin(2 * np.pi * df["Month"] / 12)
    df["Month_cos"] = np.cos(2 * np.pi * df["Month"] / 12)

    # ── Targets: giá kỳ tiếp theo cho 4 loại nhiên liệu ──────────
    df["RON_95_III_next"] = df["RON_95_III"].shift(-1)
    if "E5_RON_92_II" in df.columns:
        df["E5_RON_92_next"] = df["E5_RON_92_II"].shift(-1)
    if "DO_005S_II" in df.columns:
        df["DO_005S_next"] = df["DO_005S_II"].shift(-1)
    if "KO" in df.columns:
        df["KO_next"] = df["KO"].shift(-1)

    print(f"      Tổng cột sau FE: {len(df.columns)}")
    return df


def final_clean(df):
    print("\n[5/6] Làm sạch cuối...")

    # Drop hàng NaN sinh ra từ lag/rolling (đầu và cuối)
    n_before = len(df)
    df_clean = df.dropna().reset_index(drop=True)
    n_after  = len(df_clean)
    print(f"      Drop NaN: {n_before} → {n_after} hàng (mất {n_before - n_after})")
    print(f"      Missing còn lại: {df_clean.isnull().sum().sum()} (phải = 0)")
    return df_clean


def save_and_report(df, path):
    print(f"\n[6/6] Lưu file và báo cáo...")
    df.to_csv(path, index=False, encoding="utf-8-sig")

    print(f"\n{'='*60}")
    print(f"  ✅ Đã lưu: {path}")
    print(f"  Shape: {df.shape}")
    print(f"  Date: {df['Date'].min().date()} → {df['Date'].max().date()}")
    print(f"\n  Columns ({len(df.columns)}):")
    # Nhóm cột theo loại
    groups = {
        "Giá VN (target & related)": [c for c in df.columns if any(x in c for x in ["RON","E5","DO","KO"])],
        "Thị trường thế giới":        [c for c in df.columns if any(x in c for x in ["Brent","WTI","USDVND","Gold"])],
        "Time features":              [c for c in df.columns if any(x in c for x in ["Month","Quarter","Year"])],
        "Spread / ratio":             [c for c in df.columns if any(x in c for x in ["spread","premium","ratio"])],
    }
    for group, cols in groups.items():
        if cols:
            print(f"\n  [{group}]")
            for c in cols:
                print(f"    {c}")

    print(f"\n  Thống kê target (RON_95_III):")
    print(f"    Min:  {df['RON_95_III'].min():,.0f} VNĐ/lít")
    print(f"    Max:  {df['RON_95_III'].max():,.0f} VNĐ/lít")
    print(f"    Mean: {df['RON_95_III'].mean():,.0f} VNĐ/lít")

    print(f"\n  5 dòng cuối:")
    preview_cols = ["Date", "RON_95_III", "RON_95_III_next", "E5_RON_92_next", "DO_005S_next", "KO_next", "Brent_USD"]
    print(df[preview_cols].tail(5).to_string(index=False))
    print(f"{'='*60}")


def main():
    print("=" * 60)
    print("  Pipeline xử lý dữ liệu giá xăng dầu VN")
    print("=" * 60)

    df = load_data(INPUT_FILE)
    df = drop_useless_columns(df)
    df = fix_missing_values(df)
    df = feature_engineering(df)
    df = final_clean(df)
    save_and_report(df, OUTPUT_FILE)


if __name__ == "__main__":
    main()