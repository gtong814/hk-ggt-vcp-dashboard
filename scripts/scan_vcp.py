import datetime
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy.signal import argrelextrema
import yfinance as yf

warnings.filterwarnings("ignore")

# ==========================================
# 1. 全港股通 VCP 參數設定
# ==========================================
BENCHMARK = "^HSI"
RS_THRESHOLD = 60
MA200_RISING_MONTHS = 1

PIVOT_ORDER = 4
MIN_CONTRACTIONS = 2
MAX_CONTRACTIONS = 5
FIRST_CONT_MIN = 10.0
FIRST_CONT_MAX = 35.0
FINAL_CONT_MIN = 3.0
FINAL_CONT_MAX = 10.0
TIGHTEN_RATIO = 0.85

MIN_BASE_BARS = 15
MAX_BASE_BARS = 325
VDU_RATIO = 0.90
MIN_BREAKOUT_VOL = 1.4
MAX_EXTENDED_PCT = 10.0
MIN_AVG_TURNOVER = 30_000_000
BATCH_SIZE = 40

XLSX_URL = "https://raw.githubusercontent.com/gtong814/hk-ggt-dmi-dashboard/main/ggt_list.xlsx"
LOCAL_CSV = "data/ggt_tickers.csv"

FALLBACK_TICKERS = [
    "0700.HK", "9988.HK", "1810.HK", "1211.HK", "2318.HK",
    "1299.HK", "1177.HK", "2269.HK", "2899.HK", "6693.HK",
    "9880.HK", "0522.HK", "1686.HK", "0020.HK", "2800.HK",
    "3033.HK", "9618.HK", "0981.HK", "9999.HK", "1093.HK"
]


def _normalize_hk_tickers(values):
    tickers = []
    for raw in values:
        digits = "".join(ch for ch in str(raw) if ch.isdigit())
        if digits:
            tickers.append(f"{digits.zfill(5)[-4:]}.HK")
    return sorted(list(dict.fromkeys(tickers)))


def load_tickers():
    if os.path.exists(LOCAL_CSV):
        try:
            df = pd.read_csv(LOCAL_CSV)
            col = "ticker" if "ticker" in df.columns else df.columns[0]
            tickers = _normalize_hk_tickers(df[col].dropna().tolist())
            if len(tickers) > 50:
                print(f"已從 {LOCAL_CSV} 載入 {len(tickers)} 隻港股通股份")
                return tickers
        except Exception as e:
            print(f"讀取 {LOCAL_CSV} 失敗 ({e})，改由 Excel 來源抓取")

    try:
        print("正在從 ggt_list.xlsx 載入港股通名單...")
        df_xlsx = pd.read_excel(XLSX_URL)
        target_col = None
        for c in df_xlsx.columns:
            sample = df_xlsx[c].dropna().astype(str).head(30)
            valid_cnt = sum(len("".join(ch for ch in x if ch.isdigit())) >= 4 for x in sample)
            if valid_cnt >= 5:
                target_col = c
                break
        col = target_col if target_col is not None else df_xlsx.columns[0]
        tickers = _normalize_hk_tickers(df_xlsx[col].dropna().tolist())
        if tickers:
            os.makedirs("data", exist_ok=True)
            pd.DataFrame({"ticker": tickers}).to_csv(LOCAL_CSV, index=False, encoding="utf-8-sig")
            print(f"成功由 ggt_list.xlsx 載入 {len(tickers)} 隻港股通股份並快取至 {LOCAL_CSV}")
            return tickers
    except Exception as e:
        print(f"讀取 ggt_list.xlsx 失敗 ({e})，改用後備名單")

    return FALLBACK_TICKERS


def calc_weighted_excess_return(stock_close, bench_close):
    if len(stock_close) < 252 or len(bench_close) < 252:
        return np.nan
    periods = [(63, 0.40), (126, 0.20), (189, 0.20), (252, 0.20)]
    total_excess = 0.0
    for days, weight in periods:
        s_ret = (stock_close.iloc[-1] / stock_close.iloc[-days]) - 1
        b_ret = (bench_close.iloc[-1] / bench_close.iloc[-days]) - 1
        total_excess += (s_ret - b_ret) * weight
    return total_excess * 100.0


def check_ma200_rising_strict(ma200_series, months=1):
    steps = months * 2
    step_bars = 11
    if len(ma200_series) < (steps * step_bars + 1):
        return False
    for i in range(steps):
        curr_idx = -1 - (i * step_bars)
        prev_idx = curr_idx - step_bars
        if not (ma200_series.iloc[curr_idx] > ma200_series.iloc[prev_idx]):
            return False
    return True


def detect_vcp(df):
    if len(df) < 120:
        return False, 0, [], None, None, None

    sub = df.iloc[-MAX_BASE_BARS:].copy().reset_index(drop=True)
    highs = sub["High"].values
    lows = sub["Low"].values

    peak_idxs = argrelextrema(highs, np.greater_equal, order=PIVOT_ORDER)[0]
    trough_idxs = argrelextrema(lows, np.less_equal, order=PIVOT_ORDER)[0]

    if len(peak_idxs) < 2 or len(trough_idxs) < 2:
        return False, 0, [], None, None, None

    contractions = []
    for p in peak_idxs:
        later_troughs = [t for t in trough_idxs if t > p]
        if not later_troughs:
            continue
        t = later_troughs[0]
        if any((pk > p and pk < t) for pk in peak_idxs):
            continue
        depth_pct = (highs[p] - lows[t]) / highs[p] * 100.0
        if depth_pct > 0:
            contractions.append({
                "peak_idx": p,
                "trough_idx": t,
                "peak_price": highs[p],
                "trough_price": lows[t],
                "depth_pct": round(float(depth_pct), 2),
            })

    if len(contractions) < MIN_CONTRACTIONS:
        return False, len(contractions), [], None, None, None

    for k in range(min(MAX_CONTRACTIONS, len(contractions)), MIN_CONTRACTIONS - 1, -1):
        cand = contractions[-k:]
        base_len = len(sub) - cand[0]["peak_idx"]
        if not (MIN_BASE_BARS <= base_len <= MAX_BASE_BARS):
            continue

        depths = [c["depth_pct"] for c in cand]
        if not (FIRST_CONT_MIN <= depths[0] <= FIRST_CONT_MAX):
            continue
        if not (FINAL_CONT_MIN <= depths[-1] <= FINAL_CONT_MAX):
            continue

        tightening_ok = all(
            depths[i] <= depths[i - 1] * TIGHTEN_RATIO for i in range(1, len(depths))
        )
        higher_lows_ok = all(
            cand[i]["trough_price"] >= cand[i - 1]["trough_price"] * 0.99
            for i in range(1, len(cand))
        )

        if tightening_ok and higher_lows_ok:
            pivot_price = cand[-1]["peak_price"]
            stop_price = cand[-1]["trough_price"] * 0.99
            return (
                True,
                len(cand),
                depths,
                round(float(pivot_price), 2),
                round(float(stop_price), 2),
                int(base_len),
            )

    return False, 0, [], None, None, None


def _extract_single_ticker_df(batch_df, ticker):
    if batch_df is None or batch_df.empty:
        return pd.DataFrame()
    if isinstance(batch_df.columns, pd.MultiIndex):
        lvl0 = batch_df.columns.get_level_values(0)
        lvl1 = batch_df.columns.get_level_values(1)
        if ticker in lvl0:
            sub = batch_df[ticker].copy()
        elif ticker in lvl1:
            sub = batch_df.xs(ticker, axis=1, level=1).copy()
        else:
            return pd.DataFrame()
        return sub.dropna(how="all")
    return batch_df.dropna(how="all")


def main():
    os.makedirs("docs", exist_ok=True)
    tickers = load_tickers()
    print(f"Loaded {len(tickers)} tickers to scan in batches of {BATCH_SIZE}.")

    now_hkt = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=8)
    start_date = now_hkt - datetime.timedelta(days=520)

    bench_df = yf.download(
        BENCHMARK, start=start_date, end=now_hkt, progress=False, auto_adjust=True
    )
    if isinstance(bench_df.columns, pd.MultiIndex):
        bench_df.columns = bench_df.columns.get_level_values(0)
    bench_close = bench_df["Close"].squeeze()

    raw_data = {}
    excess_returns = {}

    for start_idx in range(0, len(tickers), BATCH_SIZE):
        batch = tickers[start_idx : start_idx + BATCH_SIZE]
        try:
            batch_df = yf.download(
                " ".join(batch),
                start=start_date,
                end=now_hkt,
                group_by="ticker",
                threads=True,
                progress=False,
                auto_adjust=True,
            )
            for t in batch:
                df = _extract_single_ticker_df(batch_df, t)
                if df.empty or len(df) < 252:
                    continue
                if not {"Close", "High", "Low", "Volume"}.issubset(df.columns):
                    continue
                avg_turnover = (df["Close"] * df["Volume"]).rolling(20).mean().iloc[-1]
                if pd.isna(avg_turnover) or avg_turnover < MIN_AVG_TURNOVER:
                    continue
                raw_data[t] = df
                er = calc_weighted_excess_return(df["Close"], bench_close)
                if not np.isnan(er):
                    excess_returns[t] = er
        except Exception as e:
            print(f"批次 {start_idx // BATCH_SIZE + 1} 下載異常 ({e})，改逐隻補抓...")
            for t in batch:
                try:
                    df = yf.download(
                        t, start=start_date, end=now_hkt, progress=False, auto_adjust=True
                    )
                    if isinstance(df.columns, pd.MultiIndex):
                        df.columns = df.columns.get_level_values(0)
                    if df.empty or len(df) < 252:
                        continue
                    avg_turnover = (df["Close"] * df["Volume"]).rolling(20).mean().iloc[-1]
                    if pd.isna(avg_turnover) or avg_turnover < MIN_AVG_TURNOVER:
                        continue
                    raw_data[t] = df
                    er = calc_weighted_excess_return(df["Close"], bench_close)
                    if not np.isnan(er):
                        excess_returns[t] = er
                except Exception:
                    continue

        done = min(start_idx + BATCH_SIZE, len(tickers))
        print(f"Progress: {done}/{len(tickers)}...")
        time.sleep(0.5)

    rs_ranks = {}
    if excess_returns:
        er_series = pd.Series(excess_returns)
        rs_ranks = (er_series.rank(pct=True) * 98 + 1).round(1).to_dict()

    rows = []
    for t, df in raw_data.items():
        close = df["Close"]
        vol = df["Volume"]

        ma50 = close.rolling(50).mean()
        ma150 = close.rolling(150).mean()
        ma200 = close.rolling(200).mean()
        vol_ma50 = vol.rolling(50).mean()

        c = float(close.iloc[-1])
        m50, m150, m200 = float(ma50.iloc[-1]), float(ma150.iloc[-1]), float(ma200.iloc[-1])
        low_52w = float(df["Low"].iloc[-250:].min())
        high_52w = float(df["High"].iloc[-250:].max())
        rs_val = float(rs_ranks.get(t, 50.0))

        tt_checks = {
            "C>MA150/200": c > m150 and c > m200,
            "MA150>200": m150 > m200,
            "MA200↑": check_ma200_rising_strict(ma200, MA200_RISING_MONTHS),
            "MA50>150/200": m50 > m150 and m50 > m200,
            "C>MA50": c > m50,
            ">30%52wL": c >= low_52w * 1.30,
            "≤25%52wH": c >= high_52w * 0.75,
            "RS": rs_val >= RS_THRESHOLD,
        }
        tt_score = sum(1 for v in tt_checks.values() if v)
        tt_pass = tt_score == 8
        tt_missing = [k for k, v in tt_checks.items() if not v]

        vcp_valid, n_cont, depths, pivot, stop, base_len = detect_vcp(df)

        if stop and stop > 0:
            ref_price = pivot if (pivot and pivot > 0) else c
            stop_loss_pct = round(float((stop - ref_price) / ref_price * 100.0), 2)
        else:
            stop_loss_pct = None

        vdu_denom = (
            float(vol_ma50.iloc[-1])
            if pd.notna(vol_ma50.iloc[-1]) and vol_ma50.iloc[-1] > 0
            else 1.0
        )
        vdu_ratio_curr = float(vol.iloc[-6:-1].mean() / vdu_denom)
        vdu_ok = (vdu_ratio_curr < VDU_RATIO) or (VDU_RATIO >= 1.0)

        vol_mult = float(vol.iloc[-1] / vdu_denom)
        vol_surge = vol_mult >= MIN_BREAKOUT_VOL

        if pivot and pivot > 0:
            breaking_out = c > pivot
            ext_pct = (c - pivot) / pivot * 100.0
            not_extended = ext_pct <= MAX_EXTENDED_PCT
            dist_to_pivot = round(float(ext_pct), 2)
            stalking = (-6.0 <= dist_to_pivot <= 2.0) and vdu_ok and (tt_score >= 7)
        else:
            breaking_out = False
            not_extended = False
            dist_to_pivot = None
            stalking = False

        ready_to_buy = all([tt_pass, vcp_valid, vdu_ok, breaking_out, vol_surge, not_extended])
        zone_tag = "突破區" if ready_to_buy else ("伏擊區" if stalking else ("觀察區" if vcp_valid else "-"))

        if vcp_valid or tt_score >= 6:
            rows.append({
                "ticker": t,
                "zone": zone_tag,
                "close": round(c, 2),
                "rs_proxy": rs_val,
                "tt_score": int(tt_score),
                "tt_pass": int(tt_pass),
                "tt_missing": ", ".join(tt_missing) if tt_missing else "ALL OK",
                "vcp_valid": int(vcp_valid),
                "ready_to_buy": int(ready_to_buy),
                "contractions": int(n_cont),
                "depths_pct": ", ".join(str(x) for x in depths) if depths else "-",
                "pivot": pivot,
                "stop_loss": stop,
                "stop_loss_pct": stop_loss_pct,
                "dist_pivot_pct": dist_to_pivot,
                "vol_x50d": round(vol_mult, 2),
                "base_days": base_len,
            })

    res_df = pd.DataFrame(rows)
    if not res_df.empty:
        res_df = res_df.sort_values(
            by=["ready_to_buy", "tt_pass", "vcp_valid", "tt_score", "rs_proxy"],
            ascending=False,
        )

    date_str = now_hkt.strftime("%Y%m%d")
    csv_path = f"docs/HK_VCP_Scan_{date_str}.csv"
    txt_path = f"docs/TV_HK_VCP_{date_str}.txt"
    json_path = "docs/data.json"

    res_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    tv_list = []
    if not res_df.empty:
        cands = res_df[(res_df["vcp_valid"] == 1) & (res_df["tt_pass"] == 1)]["ticker"]
        tv_list = [f"HKEX:{str(x).replace('.HK', '').lstrip('0')}" for x in cands]

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(",".join(tv_list))

    payload = {
        "updated_at": now_hkt.strftime("%Y-%m-%d %H:%M HKT"),
        "benchmark": BENCHMARK,
        "rs_threshold": RS_THRESHOLD,
        "total_tickers": len(tickers),
        "scanned_count": len(raw_data),
        "matched_count": int(len(res_df)),
        "ready_to_buy_count": int(res_df["ready_to_buy"].sum()) if not res_df.empty else 0,
        "vcp_valid_count": int(res_df["vcp_valid"].sum()) if not res_df.empty else 0,
        "tv_watchlist": ",".join(tv_list),
        "items": res_df.fillna("").to_dict(orient="records") if not res_df.empty else [],
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
