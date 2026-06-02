"""
EDA - Phân tích khám phá dữ liệu giá xăng dầu VN
───────────────────────────────────────────────────
Input:  VN_FuelPrice_Processed.csv
Output: thư mục eda_charts/ chứa toàn bộ biểu đồ (.png)

Cài đặt:
    pip install pandas numpy matplotlib seaborn statsmodels

Chạy:
    python eda.py
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose

warnings.filterwarnings("ignore")

# ── Config ──────────────────────────────────────────────────────────────────
INPUT_FILE = "VN_FuelPrice_Processed.csv"
OUT_DIR    = "eda_charts"
os.makedirs(OUT_DIR, exist_ok=True)

COLORS = {
    "ron95":  "#E63946",
    "e5ron92":"#F4A261",
    "diesel": "#2A9D8F",
    "ko":     "#457B9D",
    "brent":  "#1D3557",
    "wti":    "#6A4C93",
    "usdvnd": "#F77F00",
    "gold":   "#FCBF49",
    "grid":   "#E9ECEF",
    "bg":     "#FAFAFA",
}

plt.rcParams.update({
    "figure.facecolor":  COLORS["bg"],
    "axes.facecolor":    COLORS["bg"],
    "axes.grid":         True,
    "grid.color":        COLORS["grid"],
    "grid.linewidth":    0.8,
    "font.family":       "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.labelsize":    11,
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
})


def fmt_vnd(x, _):
    return f"{x/1000:.0f}k"

def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close(fig)
    print(f"  ✅ {name}")


# ── Load ─────────────────────────────────────────────────────────────────────
print(f"[Load] Đọc {INPUT_FILE}...")
df = pd.read_csv(INPUT_FILE)
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)
print(f"  {len(df)} hàng | {df['Date'].min().date()} → {df['Date'].max().date()}")


# ══════════════════════════════════════════════════════════════════════════════
# CHART 1 — Lịch sử giá xăng dầu VN
# ══════════════════════════════════════════════════════════════════════════════
print("\n[Chart 1] Lịch sử giá xăng dầu VN...")

fig, ax = plt.subplots(figsize=(14, 5))

ax.plot(df["Date"], df["RON_95_III"],   color=COLORS["ron95"],   lw=2,   label="RON 95-III")
ax.plot(df["Date"], df["E5_RON_92_II"], color=COLORS["e5ron92"], lw=1.8, label="E5 RON 92-II", alpha=0.85)
ax.plot(df["Date"], df["DO_005S_II"],   color=COLORS["diesel"],  lw=1.8, label="Dầu DO 0.05S-II", alpha=0.85)
ax.plot(df["Date"], df["KO"],           color=COLORS["ko"],      lw=1.5, label="Dầu KO", alpha=0.7, linestyle="--")

# Annotate đỉnh giá RON 95
peak_idx = df["RON_95_III"].idxmax()
ax.annotate(
    f"Đỉnh: {df.loc[peak_idx,'RON_95_III']:,.0f}đ\n{df.loc[peak_idx,'Date'].strftime('%m/%Y')}",
    xy=(df.loc[peak_idx,"Date"], df.loc[peak_idx,"RON_95_III"]),
    xytext=(50, -40), textcoords="offset points",
    arrowprops=dict(arrowstyle="->", color="gray"),
    fontsize=9, color=COLORS["ron95"],
)

# Annotate đáy
trough_idx = df["RON_95_III"].idxmin()
ax.annotate(
    f"Đáy: {df.loc[trough_idx,'RON_95_III']:,.0f}đ\n{df.loc[trough_idx,'Date'].strftime('%m/%Y')}",
    xy=(df.loc[trough_idx,"Date"], df.loc[trough_idx,"RON_95_III"]),
    xytext=(40, 30), textcoords="offset points",
    arrowprops=dict(arrowstyle="->", color="gray"),
    fontsize=9, color=COLORS["ron95"],
)

ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_vnd))
plt.xticks(rotation=30, ha="right")
ax.set_title("Lịch sử giá xăng dầu tại Việt Nam (2018–2026)", fontsize=14, fontweight="bold", pad=15)
ax.set_ylabel("Giá (VNĐ/lít)")
ax.legend(loc="upper left", framealpha=0.9)
fig.tight_layout()
save(fig, "01_lich_su_gia_xang_dau.png")


# ══════════════════════════════════════════════════════════════════════════════
# CHART 2 — Giá dầu thế giới (Brent & WTI)
# ══════════════════════════════════════════════════════════════════════════════
print("[Chart 2] Giá dầu thế giới...")

fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(df["Date"], df["Brent_USD"], color=COLORS["brent"], lw=2,   label="Brent (USD/thùng)")
ax.plot(df["Date"], df["WTI_USD"],   color=COLORS["wti"],   lw=1.8, label="WTI (USD/thùng)", alpha=0.8, linestyle="--")
ax.fill_between(df["Date"], df["Brent_USD"], df["WTI_USD"], alpha=0.12, color=COLORS["brent"])
ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
plt.xticks(rotation=30, ha="right")
ax.set_title("Giá dầu thế giới: Brent & WTI (USD/thùng)", fontsize=14, fontweight="bold", pad=15)
ax.set_ylabel("USD / thùng")
ax.legend(framealpha=0.9)
fig.tight_layout()
save(fig, "02_gia_dau_the_gioi.png")


# ══════════════════════════════════════════════════════════════════════════════
# CHART 3 — Tỷ giá USD/VND & Vàng
# ══════════════════════════════════════════════════════════════════════════════
print("[Chart 3] Tỷ giá & Vàng...")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 6), sharex=True)

ax1.plot(df["Date"], df["USDVND"], color=COLORS["usdvnd"], lw=2)
ax1.set_title("Tỷ giá USD/VND", fontsize=12, fontweight="bold")
ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
ax1.set_ylabel("VND")

ax2.plot(df["Date"], df["Gold_USD"], color=COLORS["gold"], lw=2)
ax2.set_title("Giá vàng thế giới (USD/oz)", fontsize=12, fontweight="bold")
ax2.set_ylabel("USD / oz")
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
plt.xticks(rotation=30, ha="right")

fig.suptitle("Tỷ giá USD/VND và Giá vàng thế giới", fontsize=14, fontweight="bold", y=1.01)
fig.tight_layout()
save(fig, "03_ty_gia_vang.png")


# ══════════════════════════════════════════════════════════════════════════════
# CHART 4 — Correlation heatmap
# ══════════════════════════════════════════════════════════════════════════════
print("[Chart 4] Correlation heatmap...")

corr_cols = ["RON_95_III", "E5_RON_92_II", "DO_005S_II", "KO",
             "Brent_USD", "WTI_USD", "USDVND", "Gold_USD"]
corr_labels = ["RON 95", "E5 RON 92", "Dầu DO", "Dầu KO",
               "Brent", "WTI", "USD/VND", "Vàng"]

corr_matrix = df[corr_cols].corr()
corr_matrix.index   = corr_labels
corr_matrix.columns = corr_labels

fig, ax = plt.subplots(figsize=(9, 7))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)  # chỉ hiện nửa dưới
sns.heatmap(
    corr_matrix, mask=mask, annot=True, fmt=".2f",
    cmap="RdYlGn", center=0, vmin=-1, vmax=1,
    linewidths=0.5, linecolor="white",
    annot_kws={"size": 10},
    ax=ax,
)
ax.set_title("Ma trận tương quan giữa các biến", fontsize=14, fontweight="bold", pad=15)
fig.tight_layout()
save(fig, "04_correlation_heatmap.png")


# ══════════════════════════════════════════════════════════════════════════════
# CHART 5 — Scatter: RON 95 vs Brent
# ══════════════════════════════════════════════════════════════════════════════
print("[Chart 5] Scatter RON 95 vs Brent...")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for ax, (xcol, xlabel, color) in zip(axes, [
    ("Brent_USD", "Brent (USD/thùng)", COLORS["brent"]),
    ("USDVND",    "Tỷ giá USD/VND",    COLORS["usdvnd"]),
]):
    ax.scatter(df[xcol], df["RON_95_III"], alpha=0.55, s=30, color=color, edgecolors="white", lw=0.4)
    # Trendline
    m, b = np.polyfit(df[xcol], df["RON_95_III"], 1)
    x_line = np.linspace(df[xcol].min(), df[xcol].max(), 100)
    ax.plot(x_line, m * x_line + b, color="gray", lw=1.5, linestyle="--", alpha=0.8)
    corr_val = df[[xcol, "RON_95_III"]].corr().iloc[0, 1]
    ax.set_title(f"RON 95 vs {xlabel}\n(r = {corr_val:.4f})", fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("RON 95 (VNĐ/lít)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_vnd))

fig.suptitle("Mối quan hệ giữa RON 95 và các biến thị trường", fontsize=14, fontweight="bold", y=1.02)
fig.tight_layout()
save(fig, "05_scatter_ron95_vs_features.png")


# ══════════════════════════════════════════════════════════════════════════════
# CHART 6 — Phân phối giá xăng (histogram + KDE)
# ══════════════════════════════════════════════════════════════════════════════
print("[Chart 6] Phân phối giá...")

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
fuel_pairs = [
    ("RON_95_III",   "RON 95-III",    COLORS["ron95"]),
    ("DO_005S_II",   "Dầu DO 0.05S",  COLORS["diesel"]),
    ("E5_RON_92_II", "E5 RON 92-II",  COLORS["e5ron92"]),
]
for ax, (col, label, color) in zip(axes, fuel_pairs):
    ax.hist(df[col], bins=25, color=color, alpha=0.6, edgecolor="white", density=True)
    df[col].plot.kde(ax=ax, color=color, lw=2.5)
    ax.axvline(df[col].mean(),   color="gray",    lw=1.5, linestyle="--", label=f"Mean: {df[col].mean():,.0f}đ")
    ax.axvline(df[col].median(), color="black",   lw=1.5, linestyle=":",  label=f"Median: {df[col].median():,.0f}đ")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_vnd))
    ax.set_title(label, fontsize=11, fontweight="bold")
    ax.set_xlabel("VNĐ/lít")
    ax.legend(fontsize=8)

fig.suptitle("Phân phối giá xăng dầu (2018–2026)", fontsize=14, fontweight="bold", y=1.02)
fig.tight_layout()
save(fig, "06_phan_phoi_gia.png")


# ══════════════════════════════════════════════════════════════════════════════
# CHART 7 — Giá trung bình theo năm (boxplot)
# ══════════════════════════════════════════════════════════════════════════════
print("[Chart 7] Boxplot theo năm...")

fig, ax = plt.subplots(figsize=(13, 5))
years = sorted(df["Year"].unique())
data_by_year = [df[df["Year"] == y]["RON_95_III"].values for y in years]
bp = ax.boxplot(data_by_year, labels=years, patch_artist=True, widths=0.5,
                medianprops=dict(color="white", lw=2.5))
for patch in bp["boxes"]:
    patch.set_facecolor(COLORS["ron95"])
    patch.set_alpha(0.7)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_vnd))
ax.set_title("Phân phối giá RON 95 theo từng năm", fontsize=14, fontweight="bold", pad=15)
ax.set_xlabel("Năm")
ax.set_ylabel("VNĐ/lít")
fig.tight_layout()
save(fig, "07_boxplot_theo_nam.png")


# ══════════════════════════════════════════════════════════════════════════════
# CHART 8 — Giá trung bình theo tháng (seasonality)
# ══════════════════════════════════════════════════════════════════════════════
print("[Chart 8] Giá trung bình theo tháng...")

monthly = df.groupby("Month")["RON_95_III"].agg(["mean", "std"]).reset_index()
month_names = ["T1","T2","T3","T4","T5","T6","T7","T8","T9","T10","T11","T12"]

fig, ax = plt.subplots(figsize=(11, 4))
bars = ax.bar(monthly["Month"], monthly["mean"], yerr=monthly["std"],
              color=COLORS["ron95"], alpha=0.75, capsize=4, width=0.65,
              error_kw=dict(ecolor="gray", lw=1.2))
ax.set_xticks(range(1, 13))
ax.set_xticklabels(month_names)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_vnd))
ax.set_title("Giá RON 95 trung bình theo tháng (±1 std)", fontsize=13, fontweight="bold", pad=15)
ax.set_xlabel("Tháng")
ax.set_ylabel("VNĐ/lít")
fig.tight_layout()
save(fig, "08_gia_trung_binh_theo_thang.png")


# ══════════════════════════════════════════════════════════════════════════════
# CHART 9 — Decomposition (Trend + Seasonal + Residual)
# ══════════════════════════════════════════════════════════════════════════════
print("[Chart 9] Decomposition...")

# Resample về monthly trước (irregular interval → không decompose trực tiếp được)
df_monthly = df.set_index("Date")["RON_95_III"].resample("ME").mean().dropna()
result = seasonal_decompose(df_monthly, model="additive", period=12)

fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
components = [
    (df_monthly,        "Dữ liệu gốc",    COLORS["ron95"]),
    (result.trend,      "Xu hướng (Trend)", COLORS["brent"]),
    (result.seasonal,   "Mùa vụ (Seasonal)", COLORS["diesel"]),
    (result.resid,      "Phần dư (Residual)", "gray"),
]
for ax, (series, title, color) in zip(axes, components):
    ax.plot(series, color=color, lw=1.8)
    if title == "Phần dư (Residual)":
        ax.axhline(0, color="black", lw=0.8, linestyle="--")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_vnd if series.max() > 1000 else lambda x, _: f"{x:,.0f}"))

axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=6))
plt.xticks(rotation=30, ha="right")
fig.suptitle("Phân rã chuỗi thời gian giá RON 95", fontsize=14, fontweight="bold", y=1.01)
fig.tight_layout()
save(fig, "09_decomposition.png")


# ══════════════════════════════════════════════════════════════════════════════
# CHART 10 — Biến động giá (Price change mỗi kỳ)
# ══════════════════════════════════════════════════════════════════════════════
print("[Chart 10] Biến động giá mỗi kỳ điều chỉnh...")

fig, ax = plt.subplots(figsize=(14, 4))
diff = df["RON_95_III_diff"]
colors = [COLORS["ron95"] if v >= 0 else COLORS["diesel"] for v in diff]
ax.bar(df["Date"], diff, color=colors, width=10, alpha=0.8)
ax.axhline(0, color="black", lw=0.8)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
plt.xticks(rotation=30, ha="right")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:+,.0f}đ"))
ax.set_title("Biến động giá RON 95 mỗi kỳ điều chỉnh", fontsize=14, fontweight="bold", pad=15)
ax.set_ylabel("Thay đổi (VNĐ/lít)")

# Legend
from matplotlib.patches import Patch
ax.legend(handles=[
    Patch(color=COLORS["ron95"],  label="Tăng giá"),
    Patch(color=COLORS["diesel"], label="Giảm giá"),
], framealpha=0.9)
fig.tight_layout()
save(fig, "10_bien_dong_gia_moi_ky.png")


# ══════════════════════════════════════════════════════════════════════════════
# CHART 11 — DO premium (diesel vs xăng)
# ══════════════════════════════════════════════════════════════════════════════
print("[Chart 11] DO premium...")

fig, ax = plt.subplots(figsize=(14, 4))
premium = df["DO_premium"]
colors_p = [COLORS["diesel"] if v >= 0 else COLORS["ron95"] for v in premium]
ax.bar(df["Date"], premium, color=colors_p, width=10, alpha=0.8)
ax.axhline(0, color="black", lw=1, linestyle="--")
ax.fill_between(df["Date"], premium, 0, where=(premium >= 0),
                alpha=0.15, color=COLORS["diesel"], label="Diesel > Xăng")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
plt.xticks(rotation=30, ha="right")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:+,.0f}đ"))
ax.set_title("Chênh lệch giá Dầu DO − RON 95 (DO Premium)", fontsize=14, fontweight="bold", pad=15)
ax.set_ylabel("VNĐ/lít")
ax.legend(framealpha=0.9)
fig.tight_layout()
save(fig, "11_do_premium.png")


# ══════════════════════════════════════════════════════════════════════════════
# CHART 12 — Dual axis: RON 95 vs Brent theo thời gian
# ══════════════════════════════════════════════════════════════════════════════
print("[Chart 12] RON 95 vs Brent dual-axis...")

fig, ax1 = plt.subplots(figsize=(14, 5))
ax2 = ax1.twinx()

l1, = ax1.plot(df["Date"], df["RON_95_III"], color=COLORS["ron95"], lw=2, label="RON 95 (VNĐ/lít)")
l2, = ax2.plot(df["Date"], df["Brent_USD"],  color=COLORS["brent"], lw=2, label="Brent (USD/thùng)", linestyle="--", alpha=0.8)

ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
plt.xticks(rotation=30, ha="right")
ax1.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_vnd))
ax1.set_ylabel("RON 95 (VNĐ/lít)", color=COLORS["ron95"])
ax2.set_ylabel("Brent (USD/thùng)", color=COLORS["brent"])
ax1.tick_params(axis="y", labelcolor=COLORS["ron95"])
ax2.tick_params(axis="y", labelcolor=COLORS["brent"])
ax1.set_title("Giá RON 95 (VN) và giá dầu Brent (thế giới)", fontsize=14, fontweight="bold", pad=15)
ax1.legend(handles=[l1, l2], loc="upper left", framealpha=0.9)
ax1.spines["right"].set_visible(False)
fig.tight_layout()
save(fig, "12_ron95_vs_brent_dualaxis.png")


# ══════════════════════════════════════════════════════════════════════════════
# TỔNG KẾT
# ══════════════════════════════════════════════════════════════════════════════
print(f"\n{'='*55}")
print(f"  ✅ EDA hoàn thành! 12 biểu đồ đã lưu vào thư mục: {OUT_DIR}/")
print(f"{'='*55}")

# In thống kê tóm tắt ra terminal
print(f"\n📊 THỐNG KÊ TÓM TẮT")
print(f"  Số kỳ điều chỉnh giá: {len(df)}")
print(f"  Giai đoạn: {df['Date'].min().date()} → {df['Date'].max().date()}")
print(f"\n  Giá RON 95:")
print(f"    Thấp nhất : {df['RON_95_III'].min():>10,.0f} đ/lít  ({df.loc[df['RON_95_III'].idxmin(),'Date'].strftime('%d/%m/%Y')})")
print(f"    Cao nhất  : {df['RON_95_III'].max():>10,.0f} đ/lít  ({df.loc[df['RON_95_III'].idxmax(),'Date'].strftime('%d/%m/%Y')})")
print(f"    Trung bình: {df['RON_95_III'].mean():>10,.0f} đ/lít")
print(f"\n  Tương quan với RON 95:")
corr_cols = {"E5_RON_92_II":"E5 RON 92","DO_005S_II":"Dầu DO","Brent_USD":"Brent","WTI_USD":"WTI","USDVND":"USD/VND","Gold_USD":"Vàng"}
for col, label in corr_cols.items():
    r = df[["RON_95_III", col]].corr().iloc[0,1]
    bar = "█" * int(abs(r) * 20)
    sign = "+" if r >= 0 else "-"
    print(f"    {label:<12}: {sign}{abs(r):.4f}  {bar}")