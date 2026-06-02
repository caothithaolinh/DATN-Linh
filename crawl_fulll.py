"""
Crawler giá xăng dầu VN + thị trường thế giới (v3)
────────────────────────────────────────────────────
Cài đặt:
    pip install undetected-chromedriver pandas yfinance

Chạy:
    python crawl_full_v3.py
"""

import re
import time
import pandas as pd
import yfinance as yf
from datetime import datetime
import undetected_chromedriver as uc
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import Select, WebDriverWait
from selenium.webdriver.support import expected_conditions as EC


PVOIL_URL = "https://www.pvoil.com.vn/tin-gia-xang-dau"

FUEL_MAP = {
    "ron 95-iii":   "RON_95_III",
    "ron 95-iv":    "RON_95_IV",
    "e5 ron 92-ii": "E5_RON_92_II",
    "e5 ron 92":    "E5_RON_92_II",
    "do 0,05s-ii":  "DO_005S_II",
    "do 0,05s":     "DO_005S_II",
    "do 0,005s-iv": "DO_0005S_IV",
    "dầu ko":       "KO",
    "dau ko":       "KO",
    "fo 3%s":       "FO_3S",
    "fo 3,5%s":     "FO_35S",
}

YAHOO_TICKERS = {
    "Brent_USD": "BZ=F",
    "WTI_USD":   "CL=F",
    "USDVND":    "USDVND=X",
    "Gold_USD":  "GC=F",
}


# ══════════════════════════════════════════════════════════════
# PHẦN 1 — CRAWL PVOIL
# ══════════════════════════════════════════════════════════════

def init_driver(headless=False):
    """
    undetected-chromedriver bypass Cloudflare bot check.
    headless=False để thấy Chrome chạy (khuyến nghị lần đầu).
    """
    options = uc.ChromeOptions()
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    if headless:
        options.add_argument("--headless=new")
    driver = uc.Chrome(options=options, use_subprocess=True, version_main=147)
    return driver


def wait_for_page_load(driver, wait, timeout=20):
    """Đợi qua màn hình verify Cloudflare."""
    print("  Đợi trang load (bypass Cloudflare)...", end="", flush=True)
    deadline = time.time() + timeout
    while time.time() < deadline:
        title = driver.title.lower()
        # Cloudflare verify thường có title là "just a moment" hoặc "attention"
        if "just a moment" in title or "attention" in title or "checking" in title:
            print(".", end="", flush=True)
            time.sleep(2)
        else:
            print(" ✅")
            return True
    print(" ⚠️  Timeout!")
    return False


def parse_table(driver):
    record = {}
    try:
        table = driver.find_element(By.TAG_NAME, "table")
        rows = table.find_elements(By.TAG_NAME, "tr")
        for row in rows[1:]:
            cols = row.find_elements(By.TAG_NAME, "td")
            if len(cols) < 3:
                continue
            name_raw = cols[1].text.strip().lower()
            price_raw = re.sub(r"[^\d]", "", cols[2].text)
            price = int(price_raw) if price_raw else None

            matched_col = next((v for k, v in FUEL_MAP.items() if k in name_raw), None)
            if matched_col and price:
                record[matched_col] = price
                if len(cols) >= 4:
                    diff_raw = re.sub(r"[^\d\-\+]", "", cols[3].text.strip())
                    try:
                        record[matched_col + "_diff"] = float(diff_raw)
                    except:
                        pass
    except Exception as e:
        print(f"    ⚠️  parse lỗi: {e}")
    return record


def crawl_pvoil(headless=False):
    print("\n[PVOIL] Khởi động Chrome (undetected)...")
    driver = init_driver(headless=headless)
    wait = WebDriverWait(driver, 20)
    records = []

    try:
        driver.get(PVOIL_URL)
        time.sleep(4)  # đợi Cloudflare xử lý

        # Kiểm tra và đợi qua verify page
        wait_for_page_load(driver, wait, timeout=30)
        time.sleep(2)

        # Tìm select dropdown
        try:
            select_el = wait.until(
                EC.presence_of_element_located((By.TAG_NAME, "select"))
            )
        except:
            print(f"\n  ❌ Không tìm thấy dropdown. Title hiện tại: '{driver.title}'")
            print(f"  URL hiện tại: {driver.current_url}")
            print("  Thử tắt headless và chạy lại để xem trang bị gì.")
            return pd.DataFrame()

        sel = Select(select_el)
        all_options = [(o.get_attribute("value"), o.text.strip()) for o in sel.options]
        print(f"  ✅ Tìm thấy {len(all_options)} kỳ điều chỉnh giá")
        print(f"  Từ: {all_options[-1][1]} → {all_options[0][1]}")

        for i, (val, label) in enumerate(all_options):
            try:
                # Re-find để tránh stale element
                select_el = wait.until(
                    EC.presence_of_element_located((By.TAG_NAME, "select"))
                )
                sel = Select(select_el)
                sel.select_by_value(val)
                time.sleep(1.5)

                rec = parse_table(driver)
                if rec:
                    rec["Date"] = label if label else val
                    records.append(rec)
                    fuels_found = [k for k in rec if not k.endswith("_diff") and k != "Date"]
                    print(f"  [{i+1:>3}/{len(all_options)}] {label:15s} ✅  {fuels_found}")
                else:
                    print(f"  [{i+1:>3}/{len(all_options)}] {label:15s} ⚠️  parse rỗng")

            except Exception as e:
                print(f"  [{i+1:>3}/{len(all_options)}] {label:15s} ❌  {e}")

    finally:
        driver.quit()

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)
    print(f"\n  ✅ PVOIL xong: {len(df)} dòng | {df['Date'].min().date()} → {df['Date'].max().date()}")
    return df


# ══════════════════════════════════════════════════════════════
# PHẦN 2 — YAHOO FINANCE
# ══════════════════════════════════════════════════════════════

def fetch_yahoo(start="2018-01-01"):
    end = datetime.today().strftime("%Y-%m-%d")
    print(f"\n[Yahoo Finance] Tải dữ liệu {start} → {end}...")

    dfs = []
    for col_name, ticker in YAHOO_TICKERS.items():
        try:
            raw = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
            if raw.empty:
                print(f"  ⚠️  {col_name} ({ticker}): không có dữ liệu")
                continue
            close = raw[["Close"]].copy()
            close.columns = [col_name]
            close.index = pd.to_datetime(close.index)
            dfs.append(close)
            print(f"  ✅ {col_name} ({ticker}): {len(close)} ngày")
        except Exception as e:
            print(f"  ❌ {col_name} ({ticker}): {e}")

    if not dfs:
        return pd.DataFrame()

    df_world = dfs[0]
    for d in dfs[1:]:
        df_world = df_world.join(d, how="outer")
    df_world = df_world.sort_index().ffill().reset_index()
    df_world.columns = ["Date"] + [str(c) for c in df_world.columns[1:]]
    print(f"  ✅ Yahoo Finance tổng hợp: {len(df_world)} dòng")
    return df_world


# ══════════════════════════════════════════════════════════════
# PHẦN 3 — MERGE & LƯU
# ══════════════════════════════════════════════════════════════

def merge_and_save(df_pvoil, df_world, output="VN_FuelPrice_Full.csv"):
    print("\n[Merge] Ghép PVOIL + Yahoo Finance...")

    if df_pvoil.empty:
        print("  ❌ Không có dữ liệu PVOIL.")
        return

    if df_world.empty:
        df_pvoil.to_csv(output, index=False, encoding="utf-8-sig")
        print(f"  ⚠️  Lưu PVOIL only → {output}")
        return

    df_merged = pd.merge_asof(
        df_pvoil.sort_values("Date"),
        df_world.sort_values("Date"),
        on="Date",
        direction="nearest",
        tolerance=pd.Timedelta("3 days"),
    )

    df_merged.to_csv(output, index=False, encoding="utf-8-sig")

    print(f"\n{'='*60}")
    print(f"  ✅ Lưu thành công: {output}")
    print(f"  Rows: {len(df_merged)} | Columns: {len(df_merged.columns)}")
    print(f"  Cột: {list(df_merged.columns)}")
    print(f"\n  5 dòng cuối:")
    print(df_merged.tail(5).to_string(index=False))
    missing = df_merged.isnull().sum()
    missing = missing[missing > 0]
    if not missing.empty:
        print(f"\n  Missing values:\n{missing}")


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  Crawler giá xăng dầu VN (v3 - undetected-chromedriver)")
    print("=" * 60)

    # headless=False → thấy Chrome chạy, dễ debug hơn
    # Đổi thành True sau khi chạy thành công lần đầu
    df_pvoil = crawl_pvoil(headless=False)

    start_date = (
        df_pvoil["Date"].min().strftime("%Y-%m-%d")
        if not df_pvoil.empty else "2018-01-01"
    )
    df_world = fetch_yahoo(start=start_date)

    merge_and_save(df_pvoil, df_world, output="VN_FuelPrice_Full.csv")
    print("\n✅ Xong! File: VN_FuelPrice_Full.csv")