import datetime
import json
import os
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
RS_THRESHOLD = 70
MA200_RISING_MONTHS = 1

PIVOT_ORDER = 3
MIN_CONTRACTIONS = 2
MAX_CONTRACTIONS = 6
FIRST_CONT_MIN = 10.0
FIRST_CONT_MAX = 35.0
FINAL_CONT_MIN = 3.0
FINAL_CONT_MAX = 12.0
TIGHTEN_RATIO = 0.9

MIN_BASE_BARS = 15
MAX_BASE_BARS = 325
VDU_RATIO = 0.95
MIN_BREAKOUT_VOL = 1.4
MAX_EXTENDED_PCT = 12.0
MIN_AVG_TURNOVER = 50_000_000

FALLBACK_TICKERS = [
    "0700.HK", "9988.HK", "1810.HK", "1211.HK", "2318.HK",
    "1299.HK", "1177.HK", "2899.HK", "6693.HK", "9880.HK",
    "0522.HK", "1686.HK", "0020.HK", "2800.HK", "3033.HK"
]


def load_tickers():
    csv_path = "data/ggt_tickers.csv"
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        col = "ticker" if "ticker" in df.columns else df.columns[0]
        tickers = []
        for raw in df[col].dropna().astype(str):
            t = raw.strip().upper()
            if not t:
                continue
            if t.isdigit():
                t = f"{t.zfill(4)}.HK"
            elif not t.endswith(".HK") and not t.startswith("^"):
                t = f"{t}.HK"
            tickers.append(t)
        if tickers:
            return list(dict.fromkeys(tickers))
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
            cand[i]["trough_price"] >= cand[i - 1]["trough_price"] * 0.98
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


def main():
    os.makedirs("docs", exist_ok=True)
    tickers = load_tickers()
    now_hkt = datetime.datetime.utcnow() + datetime.timedelta(hours=8)
    start_date = now_hkt - datetime.timedelta(days=520)

    bench_df = yf.download(
        BENCHMARK, start=start_date, end=now_hkt, progress=False, auto_adjust=True
    )
    if isinstance(bench_df.columns, pd.MultiIndex):
        bench_df.columns = bench_df.columns.get_level_values(0)
    bench_close = bench_df["Close"].squeeze()

    raw_data = {}
    excess_returns = {}

    for t in tickers:
        try:
            df = yf.download(
                t, start=start_date, end=now_hkt, progress=False, auto_adjust=True
            )
            if df.empty or len(df) < 252:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            avg_turnover = (df["Close"] * df["Volume"]).rolling(20).mean().iloc[-1]
            if pd.isna(avg_turnover) or avg_turnover < MIN_AVG_TURNOVER:
                continue

            raw_data[t] = df
            er = calc_weighted_excess_return(df["Close"], bench_close)
            if not np.isnan(er):
                excess_returns[t] = er
        except Exception:
            continue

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

        tt_1 = c > m150 and c > m200
        tt_2 = m150 > m200
        tt_3 = check_ma200_rising_strict(ma200, MA200_RISING_MONTHS)
        tt_4 = m50 > m150 and m50 > m200
        tt_5 = c > m50
        tt_6 = c >= low_52w * 1.30
        tt_7 = c >= high_52w * 0.75
        tt_8 = rs_val >= RS_THRESHOLD

        tt_pass = all([tt_1, tt_2, tt_3, tt_4, tt_5, tt_6, tt_7, tt_8])
        vcp_valid, n_cont, depths, pivot, stop, base_len = detect_vcp(df)

        vdu_denom = float(vol_ma50.iloc[-1]) if pd.notna(vol_ma50.iloc[-1]) and vol_ma50.iloc[-1] > 0 else 1.0
        vdu_ratio_curr = float(vol.iloc[-6:-1].mean() / vdu_denom)
        vdu_ok = (vdu_ratio_curr < VDU_RATIO) or (VDU_RATIO >= 1.0)

        vol_mult = float(vol.iloc[-1] / vdu_denom)
        vol_surge = vol_mult >= MIN_BREAKOUT_VOL

        if pivot and pivot > 0:
            breaking_out = c > pivot
            ext_pct = (c - pivot) / pivot * 100.0
            not_extended = ext_pct <= MAX_EXTENDED_PCT
            dist_to_pivot = round(float(ext_pct), 2)
        else:
            breaking_out = False
            not_extended = False
            dist_to_pivot = None

        ready_to_buy = all([tt_pass, vcp_valid, vdu_ok, breaking_out, vol_surge, not_extended])

        if tt_pass or vcp_valid:
            rows.append({
                "ticker": t,
                "close": round(c, 2),
                "rs_proxy": rs_val,
                "tt_pass": int(tt_pass),
                "vcp_valid": int(vcp_valid),
                "ready_to_buy": int(ready_to_buy),
                "contractions": int(n_cont),
                "depths_pct": ", ".join(str(x) for x in depths) if depths else "-",
                "pivot": pivot,
                "stop_loss": stop,
                "dist_pivot_pct": dist_to_pivot,
                "vol_x50d": round(vol_mult, 2),
                "base_days": base_len,
            })

    res_df = pd.DataFrame(rows)
    if not res_df.empty:
        res_df = res_df.sort_values(
            by=["ready_to_buy", "vcp_valid", "tt_pass", "rs_proxy"], ascending=False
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
