import datetime as dt
import io
import json
import os
import numpy as np
import pandas as pd
import requests
from scipy.stats import gaussian_kde, kurtosis, skew
import yfinance as yf


CACHE_FILE = "ssga_holdings_cache.json"

SECTOR_MAP = {
    "Communication Services": "Communications",
    "Consumer Discretionary": "Consumer Discretionary",
    "Consumer Staples": "Consumer Staples",
    "Energy": "Energy",
    "Financials": "Financials",
    "Health Care": "Healthcare",
    "Industrials": "Industrials",
    "Materials": "Materials",
    "Real Estate": "Real Estate",
    "Information Technology": "Technology",
    "Utilities": "Utilities",
}

SECTOR_ETFS = {
    "S&P 500": "SPY",
    "Communications": "XLC",
    "Consumer Discretionary": "XLY",
    "Consumer Staples": "XLP",
    "Energy": "XLE",
    "Financials": "XLF",
    "Healthcare": "XLV",
    "Industrials": "XLI",
    "Materials": "XLB",
    "Real Estate": "XLRE",
    "Technology": "XLK",
    "Utilities": "XLU",
}

# Fallback sector weights if live ETF holdings download is blocked/offline
FALLBACK_SECTOR_CAP_WEIGHTS = {
    "Technology": 0.315,
    "Financials": 0.135,
    "Healthcare": 0.115,
    "Consumer Discretionary": 0.105,
    "Communications": 0.090,
    "Industrials": 0.085,
    "Consumer Staples": 0.058,
    "Energy": 0.035,
    "Utilities": 0.023,
    "Real Estate": 0.021,
    "Materials": 0.018,
}

FALLBACK_MEGA_CAP_WEIGHTS = {
    "AAPL": 0.071,
    "MSFT": 0.068,
    "NVDA": 0.064,
    "AMZN": 0.038,
    "META": 0.026,
    "GOOGL": 0.022,
    "GOOG": 0.019,
    "BRK-B": 0.017,
    "LLY": 0.015,
    "AVGO": 0.015,
    "JPM": 0.013,
    "TSLA": 0.013,
    "UNH": 0.011,
    "XOM": 0.011,
    "V": 0.010,
    "MA": 0.009,
    "PG": 0.008,
    "COST": 0.008,
    "JNJ": 0.008,
    "HD": 0.008,
}

TIMEFRAMES = ["1D", "1W", "1M", "3M", "YTD"]


def get_sp500_constituents():
    """Fetches current S&P 500 tickers, company names, and GICS sectors from Wikipedia."""
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(url, headers=headers, timeout=15)
    tables = pd.read_html(io.StringIO(resp.text))
    df = tables[0]
    df["Symbol"] = df["Symbol"].str.replace(".", "-", regex=False)
    df["SectorLabel"] = df["GICS Sector"].map(SECTOR_MAP).fillna(df["GICS Sector"])
    return df[["Symbol", "Security", "SectorLabel"]]


def fetch_ssga_etf_holdings(etf_ticker):
    """Downloads official daily holdings weights (.xlsx) directly from State Street SPDR (SSGA)."""
    url = (
        "https://www.ssga.com/us/en/intermediary/etfs/library-content/"
        f"products/fund-data/etfs/us/holdings-daily-us-en-{etf_ticker.lower()}.xlsx"
    )
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        )
    }
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()

    raw_df = pd.read_excel(io.BytesIO(resp.content), header=None)
    header_idx = None
    for i in range(min(15, len(raw_df))):
        row_vals = [str(v).strip().lower() for v in raw_df.iloc[i].tolist()]
        if "ticker" in row_vals and "weight" in row_vals:
            header_idx = i
            break

    if header_idx is None:
        return {}

    df = pd.read_excel(io.BytesIO(resp.content), skiprows=header_idx)
    df.columns = [str(c).strip() for c in df.columns]

    weights_map = {}
    for _, row in df.iterrows():
        raw_t = str(row.get("Ticker", "")).strip()
        raw_w = row.get("Weight", None)
        if not raw_t or raw_t.lower() in ("nan", "none", "-", "cash", "usd"):
            continue
        try:
            w_val = float(str(raw_w).replace("%", "").strip())
            if w_val > 0:
                clean_t = raw_t.replace(".", "-")
                weights_map[clean_t] = weights_map.get(clean_t, 0.0) + w_val
        except (ValueError, TypeError):
            continue

    return weights_map


def load_holdings_cache(today_str):
    """Loads cached SSGA ETF holdings if saved today."""
    if not os.path.exists(CACHE_FILE):
        return None
    try:
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if payload.get("date") == today_str:
            spy_w = payload.get("spy_weights", {})
            sec_w = payload.get("sector_etf_weights", {})
            if len(spy_w) >= 400:
                print(
                    f"Loaded SPDR ETF holdings from local daily cache ({CACHE_FILE},"
                    f" {today_str})."
                )
                return spy_w, sec_w
    except Exception as e:
        print(f"Cache read warning ({e}); refreshing from SSGA...")
    return None


def save_holdings_cache(today_str, spy_weights, sector_etf_weights):
    """Saves downloaded SSGA ETF holdings to local JSON cache for the current day."""
    if len(spy_weights) < 400:
        return
    try:
        payload = {
            "date": today_str,
            "updated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "spy_weights": spy_weights,
            "sector_etf_weights": sector_etf_weights,
        }
        with open(CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved SPDR ETF holdings to local cache: {CACHE_FILE}")
    except Exception as e:
        print(f"Warning: could not write cache file ({e}).")


def fetch_all_etf_holdings_weights():
    """Fetches official SPY and Sector SPDR ETF holdings weights using a once-per-day JSON cache."""
    today_str = dt.date.today().isoformat()
    cached = load_holdings_cache(today_str)
    if cached is not None:
        return cached[0], cached[1], True

    print("Fetching official SPDR ETF holdings weights (SPY + 11 Sector ETFs)...")
    spy_weights = {}
    sector_etf_weights = {}

    try:
        spy_weights = fetch_ssga_etf_holdings("SPY")
        if len(spy_weights) >= 400:
            print(f"  -> Loaded {len(spy_weights)} live SPY constituent weights from SSGA.")
        else:
            print("  -> SPY holdings table incomplete; activating fallback weights.")
            spy_weights = {}
    except Exception as e:
        print(f"  -> Could not download SPY holdings ({e}); using fallback weights.")
        spy_weights = {}

    for sec_name, etf_sym in SECTOR_ETFS.items():
        if sec_name == "S&P 500":
            continue
        try:
            w_map = fetch_ssga_etf_holdings(etf_sym)
            if len(w_map) >= 10:
                sector_etf_weights[sec_name] = w_map
                print(f"  -> Loaded {len(w_map)} live {etf_sym} ({sec_name}) holdings weights.")
        except Exception:
            continue

    if len(spy_weights) >= 400:
        save_holdings_cache(today_str, spy_weights, sector_etf_weights)

    return spy_weights, sector_etf_weights, False


def build_fallback_index_weights(df_base):
    """Builds fallback index weights when offline or if SSGA blocks requests."""
    weights = np.zeros(len(df_base))
    for sec, grp in df_base.groupby("Sector"):
        target_sec_w = FALLBACK_SECTOR_CAP_WEIGHTS.get(sec, 0.01)
        raw_mega = grp["Ticker"].map(lambda t: FALLBACK_MEGA_CAP_WEIGHTS.get(t, 0.0)).values
        mega_sum = raw_mega.sum()
        non_mega_count = int((raw_mega == 0.0).sum())

        if mega_sum >= target_sec_w and mega_sum > 0:
            mega_alloc = target_sec_w * 0.85
            rem_alloc = target_sec_w * 0.15
            w_vals = np.where(
                raw_mega > 0,
                (raw_mega / mega_sum) * mega_alloc,
                rem_alloc / max(1, non_mega_count),
            )
        else:
            rem_alloc = max(0.0, target_sec_w - mega_sum)
            w_vals = np.where(
                raw_mega > 0,
                raw_mega,
                rem_alloc / max(1, non_mega_count),
            )
        weights[grp.index] = w_vals
    return weights / weights.sum()


def compute_period_return(close_series, tf):
    """Calculates percentage return for 1D, 1W, 1M, 3M, or YTD from daily close series."""
    s = close_series.dropna()
    if len(s) < 2:
        return None
    curr = float(s.iloc[-1])
    last_dt = s.index[-1]

    if tf == "1D":
        prev = float(s.iloc[-2])
    elif tf == "1W":
        idx = max(0, len(s) - 6)
        prev = float(s.iloc[idx])
    elif tf == "1M":
        idx = max(0, len(s) - 22)
        prev = float(s.iloc[idx])
    elif tf == "3M":
        idx = max(0, len(s) - 64)
        prev = float(s.iloc[idx])
    elif tf == "YTD":
        ytd_s = s[s.index.year == last_dt.year]
        if len(ytd_s) >= 2:
            prev = float(ytd_s.iloc[0])
        else:
            prev = float(s.iloc[0])
    else:
        prev = float(s.iloc[-2])

    if prev == 0:
        return None
    return ((curr - prev) / prev) * 100.0


def build_view_payload(df_sub, benchmark_meta, tf, scope_name, weight_source_label):
    """Precomputes KDE curve, callout labels, gauge, stats, and full constituent table rows."""
    df_local = df_sub.copy()
    df_local["LocalWeight"] = df_local["Weight"] / df_local["Weight"].sum()
    df_local["ScopeSharePct"] = df_local["LocalWeight"] * 100.0
    df_local["WeightedContrib"] = df_local["PctChg"] * df_local["LocalWeight"]

    adv_df = df_local[df_local["PctChg"] >= 0]
    dec_df = df_local[df_local["PctChg"] < 0]

    adv_count = int(len(adv_df))
    dec_count = int(len(dec_df))
    cap_adv_pct = float(adv_df["LocalWeight"].sum()) * 100.0
    cap_dec_pct = float(dec_df["LocalWeight"].sum()) * 100.0

    avg_gain = (
        float(np.average(adv_df["PctChg"], weights=adv_df["LocalWeight"]))
        if adv_count > 0
        else 0.0
    )
    avg_decline = (
        float(np.average(dec_df["PctChg"], weights=dec_df["LocalWeight"]))
        if dec_count > 0
        else 0.0
    )
    cap_wt_change = float(np.average(df_local["PctChg"], weights=df_local["LocalWeight"]))
    mbad_ratio = cap_adv_pct / 100.0
    eq_wt_change = float(df_local["PctChg"].mean())
    ret_arr = df_local["PctChg"].values
    skew_val = float(skew(ret_arr)) if len(ret_arr) >= 3 and np.std(ret_arr) > 1e-6 else 0.0
    kurt_val = float(kurtosis(ret_arr, fisher=False)) if len(ret_arr) >= 4 and np.std(ret_arr) > 1e-6 else 3.0
    distortion_pct = min(100.0, abs(cap_wt_change - eq_wt_change) / max(0.05, abs(cap_wt_change) + abs(eq_wt_change)) * 100.0)

    gauge_score = int(round((cap_adv_pct / 100.0) * 500))
    if gauge_score < 175:
        gauge_label, gauge_color = "Weak", "#e05a2b"
    elif gauge_score < 325:
        gauge_label, gauge_color = "Neutral", "#d4a017"
    else:
        gauge_label, gauge_color = "Strong", "#2ea043"

    p02, p98 = np.percentile(df_local["PctChg"].values, [2, 98])
    x_min = float(min(-8.5, np.floor(p02 / 2.0) * 2.0 - 2.0))
    x_max = float(max(6.8, np.ceil(p98 / 2.0) * 2.0 + 2.0))
    x_min = max(x_min, -55.0)
    x_max = min(x_max, 65.0)

    x_vals = df_local["PctChg"].clip(x_min, x_max).values
    weights = df_local["LocalWeight"].values

    if len(x_vals) >= 3 and np.std(x_vals) > 1e-6:
        kde = gaussian_kde(x_vals, weights=weights, bw_method=0.38)
        x_grid = np.linspace(x_min, x_max, 600)
        y_grid = kde(x_grid)
        y_eq_grid = gaussian_kde(x_vals, bw_method=0.38)(x_grid)
    else:
        x_grid = np.linspace(x_min, x_max, 600)
        center = float(np.mean(x_vals)) if len(x_vals) > 0 else 0.0
        y_grid = np.exp(-0.5 * ((x_grid - center) / 0.8) ** 2) * 0.25; y_eq_grid = y_grid.copy()

    neg_mask = x_grid <= 0
    pos_mask = x_grid >= 0

    x_neg = [round(float(v), 4) for v in x_grid[neg_mask]]
    y_neg = [round(float(v), 5) for v in y_grid[neg_mask]]
    x_pos = [round(float(v), 4) for v in x_grid[pos_mask]]
    y_pos = [round(float(v), 5) for v in y_grid[pos_mask]]

    y_max = float(max(max(y_grid) * 1.18, 0.05))

    dot_x = []
    dot_y = []
    dot_colors = []
    dot_sizes = []
    annotations = []

    if scope_name == "S&P 500":
        sector_rows = []
        for sec, grp in df_local.groupby("Sector"):
            sec_w_ret = float(np.average(grp["PctChg"], weights=grp["LocalWeight"]))
            sec_cap_w = float(grp["LocalWeight"].sum()) * 100.0
            sector_rows.append({
                "Label": sec,
                "Ret": sec_w_ret,
                "SharePct": sec_cap_w,
            })
        items_df = (
            pd.DataFrame(sector_rows)
            .sort_values(by="SharePct", ascending=False)
            .reset_index(drop=True)
        )
        subtitle = (
            f"{weight_source_label} {tf}% Return Distribution For SPY ETF &mdash; GICS Sectors"
        )
    else:
        top_by_weight = df_local.sort_values(by="ScopeSharePct", ascending=False).head(10)
        extremes = pd.concat([
            df_local.sort_values(by="PctChg", ascending=False).head(2),
            df_local.sort_values(by="PctChg", ascending=True).head(2),
        ])
        combined = (
            pd.concat([top_by_weight, extremes])
            .drop_duplicates(subset=["Ticker"])
            .sort_values(by="ScopeSharePct", ascending=False)
            .head(12)
            .reset_index(drop=True)
        )
        items_df = pd.DataFrame({
            "Label": combined["Ticker"].str.replace("-B", "", regex=False),
            "Ret": combined["PctChg"],
            "SharePct": combined["ScopeSharePct"],
        })
        etf_sym = SECTOR_ETFS.get(scope_name, scope_name)
        subtitle = (
            f"{weight_source_label} {tf}% Return Distribution For {scope_name} ({etf_sym})"
            f" &mdash; Top Constituents"
        )

    n_items = max(1, len(items_df))
    y_levels = np.linspace(y_max * 0.85, y_max * 0.13, n_items)

    for idx, row in items_df.iterrows():
        sx = float(np.clip(row["Ret"], x_min + 0.5, x_max - 0.5))
        sy = float(y_levels[idx])
        s_text_color = "#7ee787" if sx >= 0 else "#ffa198"

        dot_x.append(round(sx, 4))
        dot_y.append(round(sy, 5))
        dot_colors.append("#2ea043" if sx >= 0 else "#e05a2b")
        dot_sizes.append(round(max(5.5, min(12.0, row["SharePct"] * 0.45)), 2))

        annotations.append({
            "x": round(sx, 4),
            "y": round(sy + (y_max * 0.032), 5),
            "text": f"<b>{row['Label']}</b> ({row['Ret']:+.2f}% | {row['SharePct']:.1f}%)",
            "showarrow": False,
            "font": {"size": 10.5, "color": s_text_color},
        })

    sorted_stocks = df_local.sort_values(by="ScopeSharePct", ascending=False)
    constituents_list = []
    for _, r in sorted_stocks.iterrows():
        constituents_list.append({
            "t": r["Ticker"],
            "n": r["Name"],
            "s": r["Sector"],
            "p": round(float(r["LastPrice"]), 2),
            "r": round(float(r["PctChg"]), 2),
            "w": round(float(r["ScopeSharePct"]), 3),
            "c": round(float(r["WeightedContrib"]), 4),
        })

    return {
        "scope": scope_name,
        "etf": benchmark_meta["etf"],
        "tf": tf,
        "subtitle": subtitle,
        "adv_count": adv_count,
        "dec_count": dec_count,
        "cap_adv_pct": round(cap_adv_pct, 2),
        "cap_dec_pct": round(cap_dec_pct, 2),
        "spot_price": round(benchmark_meta["spot"], 2),
        "tf_chg": round(benchmark_meta["tf_chg"][tf], 2),
        "avg_gain": round(avg_gain, 2),
        "avg_decline": round(avg_decline, 2),
        "cap_wt_change": round(cap_wt_change, 2),
        "mbad_ratio": round(mbad_ratio, 2),
        "eq_wt_change": round(eq_wt_change, 2),
        "skewness": round(skew_val, 3),
        "kurtosis": round(kurt_val, 3),
        "distortion": round(distortion_pct, 2),
        "x_eq": [round(float(v), 4) for v in x_grid],
        "y_eq": [round(float(v), 5) for v in y_eq_grid],
        "vol_millions": round(benchmark_meta["avg_vol"] / 1_000_000.0, 2),
        "ytd_ret": round(benchmark_meta["tf_chg"]["YTD"], 2),
        "high_52w": round(benchmark_meta["high_52w"], 2),
        "low_52w": round(benchmark_meta["low_52w"], 2),
        "gauge_score": gauge_score,
        "gauge_label": gauge_label,
        "gauge_color": gauge_color,
        "x_min": round(x_min, 2),
        "x_max": round(x_max, 2),
        "y_max": round(y_max, 5),
        "x_neg": x_neg,
        "y_neg": y_neg,
        "x_pos": x_pos,
        "y_pos": y_pos,
        "avg_dec_line": round(avg_decline, 4),
        "avg_gain_line": round(avg_gain, 4),
        "dot_x": dot_x,
        "dot_y": dot_y,
        "dot_colors": dot_colors,
        "dot_sizes": dot_sizes,
        "annotations": annotations,
        "constituents": constituents_list,
    }


def fetch_all_scopes_and_timeframes():
    """Fetches S&P 500 constituents, cached/live SPDR ETF holdings weights, and 1Y price history."""
    print("Fetching S&P 500 constituents and GICS sectors...")
    sp500 = get_sp500_constituents()
    tickers = sp500["Symbol"].tolist()
    sector_lookup = dict(zip(sp500["Symbol"], sp500["SectorLabel"]))
    name_lookup = dict(zip(sp500["Symbol"], sp500["Security"]))

    spy_weights, sector_etf_weights, from_cache = fetch_all_etf_holdings_weights()
    using_live_spy = len(spy_weights) >= 400

    etf_list = list(SECTOR_ETFS.values())
    all_symbols = list(dict.fromkeys(tickers + etf_list))

    print(f"Downloading 1Y daily price history for {len(all_symbols)} symbols...")
    hist = yf.download(
        all_symbols,
        period="1y",
        interval="1d",
        group_by="ticker",
        auto_adjust=True,
        threads=True,
        progress=False,
    )

    benchmarks = {}
    for scope_name, etf_sym in SECTOR_ETFS.items():
        try:
            c_ser = hist[etf_sym]["Close"].dropna()
            h_ser = hist[etf_sym]["High"].dropna()
            l_ser = hist[etf_sym]["Low"].dropna()
            v_ser = hist[etf_sym]["Volume"].dropna()

            tf_returns = {}
            for tf in TIMEFRAMES:
                tf_returns[tf] = compute_period_return(c_ser, tf) or 0.0

            benchmarks[scope_name] = {
                "etf": etf_sym,
                "spot": float(c_ser.iloc[-1]),
                "high_52w": float(h_ser.max()),
                "low_52w": float(l_ser.min()),
                "avg_vol": float(v_ser.tail(30).mean()),
                "tf_chg": tf_returns,
            }
        except Exception:
            benchmarks[scope_name] = {
                "etf": etf_sym,
                "spot": 0.0,
                "high_52w": 0.0,
                "low_52w": 0.0,
                "avg_vol": 0.0,
                "tf_chg": {tf: 0.0 for tf in TIMEFRAMES},
            }

    ticker_series = {}
    for t in tickers:
        try:
            s = hist[t]["Close"].dropna()
            if len(s) >= 2:
                ticker_series[t] = s
        except Exception:
            continue

    scopes = ["S&P 500"] + sorted(FALLBACK_SECTOR_CAP_WEIGHTS.keys())
    all_data = {sc: {} for sc in scopes}

    for tf in TIMEFRAMES:
        rows = []
        for t, s in ticker_series.items():
            ret = compute_period_return(s, tf)
            if ret is not None:
                rows.append({
                    "Ticker": t,
                    "Name": name_lookup.get(t, t),
                    "Sector": sector_lookup.get(t, "Other"),
                    "LastPrice": float(s.iloc[-1]),
                    "PctChg": ret,
                })

        df_tf = pd.DataFrame(rows)

        if using_live_spy:
            raw_spy_w = df_tf["Ticker"].map(lambda t: spy_weights.get(t, 0.0)).values
            min_floor = np.min(raw_spy_w[raw_spy_w > 0]) * 0.5 if np.any(raw_spy_w > 0) else 1e-5
            raw_spy_w = np.where(raw_spy_w > 0, raw_spy_w, min_floor)
            df_tf["Weight"] = raw_spy_w / raw_spy_w.sum()
            spy_label = "SPY Holdings-Weighted"
        else:
            df_tf["Weight"] = build_fallback_index_weights(df_tf)
            spy_label = "Approx. Cap-Weighted"

        all_data["S&P 500"][tf] = build_view_payload(
            df_tf, benchmarks["S&P 500"], tf, "S&P 500", spy_label
        )

        for sec in FALLBACK_SECTOR_CAP_WEIGHTS.keys():
            df_sec = df_tf[df_tf["Sector"] == sec].copy()
            if len(df_sec) == 0:
                continue

            sec_w_map = sector_etf_weights.get(sec, {})
            if len(sec_w_map) >= 10:
                raw_sec_w = df_sec["Ticker"].map(lambda t: sec_w_map.get(t, 0.0)).values
                if np.any(raw_sec_w > 0):
                    min_sec_floor = np.min(raw_sec_w[raw_sec_w > 0]) * 0.5
                    raw_sec_w = np.where(raw_sec_w > 0, raw_sec_w, min_sec_floor)
                    df_sec["Weight"] = raw_sec_w / raw_sec_w.sum()
                    sec_label = f"{SECTOR_ETFS[sec]} Holdings-Weighted"
                else:
                    sec_label = "SPY Holdings-Weighted" if using_live_spy else "Approx. Cap-Weighted"
            else:
                sec_label = "SPY Holdings-Weighted" if using_live_spy else "Approx. Cap-Weighted"

            all_data[sec][tf] = build_view_payload(
                df_sec, benchmarks[sec], tf, sec, sec_label
            )

    if using_live_spy:
        source_mode = "Cached Today" if from_cache else "Fetched Live"
        weight_status = (
            f"SSGA ETF Holdings [{source_mode}: {len(spy_weights)} SPY +"
            f" {len(sector_etf_weights)} Sector ETFs]"
        )
    else:
        weight_status = "Fallback Cap Weights (SSGA unreachable)"

    return all_data, scopes, weight_status


def generate_interactive_sector_dashboard():
    all_data, scopes, weight_status = fetch_all_scopes_and_timeframes()
    data_json = json.dumps(all_data)

    options_html = "".join(

        f'<option value="{sc}">{sc} ({SECTOR_ETFS.get(sc, "")})</option>'
        if sc != "S&P 500"
        else '<option value="S&P 500" selected>S&amp;P 500 (All Sectors)</option>'
        for sc in scopes
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>S&P 500 ETF-Holdings Weighted Sector & Constituent MBAD Dashboard</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
body {{
    background-color: #0d1117;
    color: #c9d1d9;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    margin: 0;
    padding: 16px;
}}
.container {{
    max-width: 1280px;
    margin: 0 auto;
    display: flex;
    flex-direction: column;
    gap: 12px;
}}
.top-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
}}
.card {{
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 12px 16px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
}}
.card-tag {{
    font-size: 10px;
    color: #8b949e;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin-bottom: 4px;
}}
.big-num {{
    font-size: 30px;
    font-weight: 600;
    color: #c9d1d9;
    line-height: 1.15;
}}
.sub-num {{
    font-size: 18px;
    font-weight: 600;
    margin-top: 4px;
}}
.section-bar {{
    background-color: #21262d;
    border: 1px solid #30363d;
    border-radius: 6px 6px 0 0;
    padding: 8px 16px;
    display: grid;
    grid-template-columns: 1.2fr 1.6fr 1.2fr;
    align-items: center;
}}
.scope-select {{
    justify-self: start;
    background-color: #161b22;
    color: #f0f6fc;
    font-size: 12px;
    font-weight: 600;
    padding: 5px 10px;
    border-radius: 4px;
    border: 1px solid #30363d;
    cursor: pointer;
    outline: none;
}}
.scope-select:hover {{
    border-color: #58a6ff;
}}
.title-wrap {{
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
}}
.regime-badge {{
    font-size: 11px;
    font-weight: 700;
    padding: 3px 9px;
    border-radius: 12px;
    text-transform: uppercase;
    letter-spacing: 0.4px;
    border: 1px solid transparent;
}}
.bar-title {{
    text-align: center;
    font-size: 17px;
    font-weight: 600;
    color: #e6edf3;
}}
.tf-pills {{
    justify-self: end;
    display: flex;
    gap: 4px;
    background-color: #161b22;
    padding: 3px 6px;
    border-radius: 4px;
    border: 1px solid #30363d;
}}
.tf-pill {{
    background: transparent;
    border: none;
    font-size: 11px;
    color: #8b949e;
    padding: 3px 8px;
    border-radius: 3px;
    cursor: pointer;
    transition: background-color 0.15s, color 0.15s;
}}
.tf-pill:hover {{
    color: #f0f6fc;
    background-color: #21262d;
}}
.tf-pill.active {{
    background-color: #30363d;
    color: #f0f6fc;
    font-weight: 600;
}}
.chart-box {{
    background-color: #161b22;
    border: 1px solid #30363d;
    border-top: none;
    border-radius: 0 0 6px 6px;
    padding: 12px;
}}
.sub-title {{
    text-align: center;
    font-size: 13px;
    color: #c9d1d9;
    margin-bottom: 4px;
    font-weight: 500;
}}
.weight-badge {{
    text-align: center;
    font-size: 11px;
    color: #8b949e;
    margin-bottom: 4px;
}}
.stats-grid {{
    display: grid;
    grid-template-columns: repeat(7, 1fr);
    gap: 12px;
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 14px 20px;
}}
.stat-col {{
    display: flex;
    flex-direction: column;
    gap: 12px;
    text-align: center;
}}
.stat-item-label {{
    font-size: 11px;
    color: #8b949e;
    margin-bottom: 3px;
}}
.stat-item-val {{
    font-size: 16px;
    font-weight: 600;
}}

/* Constituent Table Section */
.table-card {{
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 6px;
    overflow: hidden;
}}
.table-header-bar {{
    background-color: #21262d;
    border-bottom: 1px solid #30363d;
    padding: 10px 16px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
}}
.table-title {{
    font-size: 14px;
    font-weight: 600;
    color: #e6edf3;
}}
.table-controls {{
    display: flex;
    align-items: center;
    gap: 8px;
}}
.filter-pills {{
    display: flex;
    gap: 4px;
    background-color: #161b22;
    padding: 3px;
    border-radius: 4px;
    border: 1px solid #30363d;
}}
.filter-btn {{
    background: transparent;
    border: none;
    color: #8b949e;
    font-size: 11px;
    padding: 3px 8px;
    border-radius: 3px;
    cursor: pointer;
}}
.filter-btn.active {{
    background-color: #30363d;
    color: #f0f6fc;
    font-weight: 600;
}}
.search-input {{
    background-color: #0d1117;
    border: 1px solid #30363d;
    color: #c9d1d9;
    font-size: 12px;
    padding: 5px 10px;
    border-radius: 4px;
    width: 190px;
    outline: none;
}}
.search-input:focus {{
    border-color: #58a6ff;
}}
.table-scroll {{
    max-height: 420px;
    overflow-y: auto;
}}
table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
}}
thead th {{
    position: sticky;
    top: 0;
    background-color: #161b22;
    color: #8b949e;
    font-weight: 600;
    text-transform: uppercase;
    font-size: 11px;
    letter-spacing: 0.4px;
    padding: 10px 14px;
    border-bottom: 1px solid #30363d;
    cursor: pointer;
    user-select: none;
    text-align: right;
}}
thead th:first-child,
thead th:nth-child(2),
thead th:nth-child(3) {{
    text-align: left;
}}
thead th:hover {{
    color: #f0f6fc;
}}
tbody tr {{
    border-bottom: 1px solid #21262d;
    cursor: pointer;
    transition: background-color 0.12s;
}}
tbody tr:hover {{
    background-color: #1f242c;
}}
tbody tr.selected-row {{
    background-color: #1c2d41;
}}
tbody td {{
    padding: 8px 14px;
    text-align: right;
    color: #c9d1d9;
}}
tbody td:first-child {{
    text-align: left;
    font-weight: 700;
    color: #58a6ff;
}}
tbody td:nth-child(2) {{
    text-align: left;
    color: #e6edf3;
}}
tbody td:nth-child(3) {{
    text-align: left;
    color: #8b949e;
    font-size: 11.5px;
}}
.sector-link {{
    color: #8b949e;
    text-decoration: underline dotted;
}}
.sector-link:hover {{
    color: #58a6ff;
}}
.top-nav {{
    max-width: 1280px;
    margin: 0 auto 14px auto;
    padding: 8px 16px;
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 6px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
}}
.top-nav-brand {{
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #58a6ff;
    text-decoration: none;
}}
.top-nav-links {{
    display: flex;
    align-items: center;
    gap: 16px;
    flex-wrap: wrap;
}}
.top-nav-links a {{
    font-size: 12px;
    font-weight: 600;
    color: #8b949e;
    text-decoration: none;
    transition: color 0.15s ease;
}}
.top-nav-links a:hover {{
    color: #f0f6fc;
}}
.top-nav-links a.active {{
    color: #58a6ff;
}}
</style>
</head>
<body>
<nav class="top-nav">
    <a class="top-nav-brand" href="../">DoubleWide Capital</a>
    <div class="top-nav-links">
        <a href="../">All Dashboards</a>
        <a href="../gamma/">SPX/ES Gamma</a>
        <a href="../mbad/" class="active">MBAD Breadth</a>
        <a href="../volregime/">Vol Regime</a>
        <a href="../sysflows/">Systematic Flows</a>
    </div>
</nav>
<div class="container">
    <div class="top-grid">
        <div class="card">
            <div class="card-tag">Advancing (ETF Wt %)</div>
            <div class="big-num" id="adv-count">--</div>
            <div class="sub-num" id="adv-pct" style="color:#2ea043;">--</div>
        </div>
        <div class="card">
            <div class="card-tag">Declining (ETF Wt %)</div>
            <div class="big-num" id="dec-count">--</div>
            <div class="sub-num" id="dec-pct" style="color:#e05a2b;">--</div>
        </div>
        <div class="card">
            <div class="card-tag" id="spot-tag">SPY Spot Price (1D)</div>
            <div class="big-num" id="spy-spot">--</div>
            <div class="sub-num" id="spy-chg">--</div>
        </div>
        <div class="card" style="padding: 4px 8px;">
            <div id="gauge-chart" style="width:100%; height:105px;"></div>
        </div>
    </div>

    <div>
        <div class="section-bar">
            <select id="scope-selector" class="scope-select" aria-label="Select Index or GICS Sector">
                {options_html}
            </select>
            <div class="title-wrap">
    <div class="bar-title" id="main-bar-title">S&amp;P 500 MBAD Indicator</div>
    <span class="regime-badge" id="regime-badge">--</span>
</div>
            <div class="tf-pills" id="tf-selector">
                <button class="tf-pill active" data-tf="1D">1D</button>
                <button class="tf-pill" data-tf="1W">1W</button>
                <button class="tf-pill" data-tf="1M">1M</button>
                <button class="tf-pill" data-tf="3M">3M</button>
                <button class="tf-pill" data-tf="YTD">YTD</button>
            </div>
        </div>
        <div class="chart-box">
            <div class="sub-title" id="chart-subtitle">SPY Holdings-Weighted 1D% Return Distribution For SPY ETF &mdash; GICS Sectors</div>
            <div class="weight-badge">Weights Source: {weight_status}</div>
            <div id="mbad-chart" style="width:100%; height:450px;"></div>
        </div>
    </div>

    <div class="stats-grid">
        <div class="stat-col">
            <div>
                <div class="stat-item-label" id="stat-price-label">SPY Spot Price:</div>
                <div class="stat-item-val" id="stat-price" style="color:#2ea043;">--</div>
            </div>
            <div>
                <div class="stat-item-label" id="stat-chg-label">1D % Change:</div>
                <div class="stat-item-val" id="stat-chg">--</div>
            </div>
        </div>
        <div class="stat-col">
            <div>
                <div class="stat-item-label">ETF-Wt Avg Gain:</div>
                <div class="stat-item-val" id="stat-gain" style="color:#2ea043;">--</div>
            </div>
            <div>
                <div class="stat-item-label">ETF-Wt Avg Decline:</div>
                <div class="stat-item-val" id="stat-dec" style="color:#e05a2b;">--</div>
            </div>
        </div>
        <div class="stat-col">
            <div>
                <div class="stat-item-label">ETF-Wt Avg Change:</div>
                <div class="stat-item-val" id="stat-avg-chg">--</div>
            </div>
            <div>
                <div class="stat-item-label">ETF-Wt MBAD Ratio:</div>
                <div class="stat-item-val" id="stat-ratio" style="color:#2ea043;">--</div>
            </div>
        </div>
        <div class="stat-col">
            <div>
                <div class="stat-item-label">Equal-Wt Avg Chg:</div>
                <div class="stat-item-val" id="stat-eq-chg">--</div>
            </div>
            <div>
                <div class="stat-item-label">Index Distortion:</div>
                <div class="stat-item-val" id="stat-distortion">--</div>
            </div>
        </div>
        <div class="stat-col">
            <div>
                <div class="stat-item-label">Skewness:</div>
                <div class="stat-item-val" id="stat-skew">--</div>
            </div>
            <div>
                <div class="stat-item-label">Kurtosis:</div>
                <div class="stat-item-val" id="stat-kurt">--</div>
            </div>
        </div>
        <div class="stat-col">
            <div>
                <div class="stat-item-label" id="stat-vol-label">SPY Avg Volume:</div>
                <div class="stat-item-val" id="stat-vol" style="color:#2ea043;">--</div>
            </div>
            <div>
                <div class="stat-item-label">YTD Return:</div>
                <div class="stat-item-val" id="stat-ytd">--</div>
            </div>
        </div>
        <div class="stat-col">
            <div>
                <div class="stat-item-label">52 Week High:</div>
                <div class="stat-item-val" id="stat-high" style="color:#2ea043;">--</div>
            </div>
            <div>
                <div class="stat-item-label">52 Week Low:</div>
                <div class="stat-item-val" id="stat-low" style="color:#e05a2b;">--</div>
            </div>
        </div>
    </div>

    <div class="table-card">
        <div class="table-header-bar">
            <div class="table-title" id="table-title">S&amp;P 500 Constituents (1D) &mdash; Click any row to pin ticker on curve</div>
            <div class="table-controls">
                <div class="filter-pills" id="breadth-filter">
                    <button class="filter-btn active" data-filter="ALL">All</button>
                    <button class="filter-btn" data-filter="ADV">Advancing</button>
                    <button class="filter-btn" data-filter="DEC">Declining</button>
                </div>
                <input type="text" id="ticker-search" class="search-input" placeholder="Search ticker or company..." />
            </div>
        </div>
        <div class="table-scroll">
            <table>
                <thead>
                    <tr>
                        <th data-sort="t">Ticker</th>
                        <th data-sort="n">Company</th>
                        <th data-sort="s">Sector</th>
                        <th data-sort="p">Last Price</th>
                        <th data-sort="r" id="th-ret">1D % Chg</th>
                        <th data-sort="w" id="th-wt">SPY Weight %</th>
                        <th data-sort="c">Wt Contrib %</th>
                    </tr>
                </thead>
                <tbody id="constituents-tbody"></tbody>
            </table>
        </div>
    </div>
</div>

<script>
const MBAD_DATA = {data_json};
let currentScope = 'S&P 500';
let currentTf = '1D';
let currentFilter = 'ALL';
let searchQuery = '';
let sortCol = 'w';
let sortAsc = false;
let pinnedTicker = null;

function renderChartAndSummary() {{
    const d = MBAD_DATA[currentScope][currentTf];
    if (!d) return;

    document.querySelectorAll('.tf-pill').forEach(btn => {{
        btn.classList.toggle('active', btn.dataset.tf === currentTf);
    }});
    document.getElementById('scope-selector').value = currentScope;

    document.getElementById('main-bar-title').textContent = `${{currentScope}} MBAD Indicator`;

      const badgeEl = document.getElementById('regime-badge');
      let regimeText = 'Balanced / Rotational';
      let badgeBg = 'rgba(139, 148, 158, 0.15)';
      let badgeColor = '#8b949e';
      let badgeBorder = '#30363d';

      if (d.distortion < 25 && d.mbad_ratio >= 0.65 && d.cap_wt_change > 0) {{
          regimeText = 'Broad Bull Trend';
          badgeBg = 'rgba(46, 160, 67, 0.18)';
          badgeColor = '#3fb950';
          badgeBorder = 'rgba(46, 160, 67, 0.5)';
      }} else if (d.distortion < 25 && d.mbad_ratio <= 0.35 && d.cap_wt_change < 0) {{
          regimeText = 'Broad Bear Trend';
          badgeBg = 'rgba(224, 90, 43, 0.18)';
          badgeColor = '#f85149';
          badgeBorder = 'rgba(224, 90, 43, 0.5)';
      }} else if (d.distortion >= 45 && d.mbad_ratio < 0.50 && d.cap_wt_change >= 0) {{
          regimeText = 'Mega-Cap Trap';
          badgeBg = 'rgba(212, 160, 23, 0.18)';
          badgeColor = '#e3b341';
          badgeBorder = 'rgba(212, 160, 23, 0.5)';
      }} else if (d.distortion >= 45 && d.mbad_ratio > 0.50 && d.cap_wt_change <= 0) {{
          regimeText = 'Stealth Accumulation';
          badgeBg = 'rgba(88, 166, 255, 0.18)';
          badgeColor = '#58a6ff';
          badgeBorder = 'rgba(88, 166, 255, 0.5)';
      }}

      badgeEl.textContent = regimeText;
      badgeEl.style.backgroundColor = badgeBg;
      badgeEl.style.color = badgeColor;
      badgeEl.style.borderColor = badgeBorder;
    document.getElementById('chart-subtitle').innerHTML = d.subtitle;

    document.getElementById('adv-count').textContent = d.adv_count;
    document.getElementById('adv-pct').innerHTML = `&#9650;${{d.cap_adv_pct.toFixed(2)}}%`;

    document.getElementById('dec-count').textContent = d.dec_count;
    document.getElementById('dec-pct').innerHTML = `&#9660;${{d.cap_dec_pct.toFixed(2)}}%`;

    const spotColor = d.tf_chg >= 0 ? '#2ea043' : '#e05a2b';
    const spotArrow = d.tf_chg >= 0 ? '&#9650;' : '&#9660;';
    document.getElementById('spot-tag').textContent = `${{d.etf}} Spot Price (${{currentTf}})`;
    document.getElementById('spy-spot').textContent = `$${{d.spot_price.toLocaleString('en-US', {{minimumFractionDigits: 2, maximumFractionDigits: 2}})}}`;
    const spyChgEl = document.getElementById('spy-chg');
    spyChgEl.style.color = spotColor;
    spyChgEl.innerHTML = `${{spotArrow}}${{d.tf_chg.toFixed(2)}}%`;

    document.getElementById('stat-price-label').textContent = `${{d.etf}} Spot Price:`;
    document.getElementById('stat-price').textContent = `$${{d.spot_price.toLocaleString('en-US', {{minimumFractionDigits: 2, maximumFractionDigits: 2}})}}`;
    document.getElementById('stat-chg-label').textContent = `${{currentTf}} % Change:`;
    const statChgEl = document.getElementById('stat-chg');
    statChgEl.style.color = spotColor;
    statChgEl.textContent = `${{d.tf_chg.toFixed(2)}}%`;

    document.getElementById('stat-gain').textContent = `${{d.avg_gain.toFixed(2)}}%`;
    document.getElementById('stat-dec').textContent = `${{d.avg_decline.toFixed(2)}}%`;

    const avgChgEl = document.getElementById('stat-avg-chg');
    avgChgEl.style.color = d.cap_wt_change >= 0 ? '#2ea043' : '#e05a2b';
    avgChgEl.textContent = `${{d.cap_wt_change.toFixed(2)}}%`;

    document.getElementById('stat-ratio').textContent = d.mbad_ratio.toFixed(2);
      const eqEl = document.getElementById('stat-eq-chg');
      eqEl.style.color = d.eq_wt_change >= 0 ? '#2ea043' : '#e05a2b';
      eqEl.textContent = `${{d.eq_wt_change >= 0 ? '+' : ''}}${{d.eq_wt_change.toFixed(2)}}%`;
      const distEl = document.getElementById('stat-distortion');
      distEl.style.color = d.distortion >= 45 ? '#d4a017' : '#58a6ff';
      distEl.textContent = `${{d.distortion.toFixed(1)}}%`;
      const skewEl = document.getElementById('stat-skew');
      skewEl.style.color = d.skewness >= 0 ? '#2ea043' : '#e05a2b';
      skewEl.textContent = `${{d.skewness >= 0 ? '+' : ''}}${{d.skewness.toFixed(3)}}`;
      const kurtEl = document.getElementById('stat-kurt');
      kurtEl.style.color = d.kurtosis > 3.5 ? '#d4a017' : '#c9d1d9';
      kurtEl.textContent = d.kurtosis.toFixed(3);
    document.getElementById('stat-vol-label').textContent = `${{d.etf}} Avg Volume:`;
    document.getElementById('stat-vol').textContent = `${{d.vol_millions.toFixed(2)}}M`;

    const ytdEl = document.getElementById('stat-ytd');
    ytdEl.style.color = d.ytd_ret >= 0 ? '#2ea043' : '#e05a2b';
    ytdEl.textContent = `${{d.ytd_ret.toFixed(2)}}%`;

    document.getElementById('stat-high').textContent = d.high_52w.toLocaleString('en-US', {{minimumFractionDigits: 2, maximumFractionDigits: 2}});
    document.getElementById('stat-low').textContent = d.low_52w.toLocaleString('en-US', {{minimumFractionDigits: 2, maximumFractionDigits: 2}});

    const gaugeData = [{{
        type: 'indicator',
        mode: 'gauge',
        value: d.gauge_score,
        gauge: {{
            shape: 'angular',
            axis: {{
                range: [0, 500],
                tickvals: [0, 100, 200, 300, 400, 500],
                tickfont: {{ color: '#8b949e', size: 10 }},
                tickcolor: '#8b949e'
            }},
            bar: {{ color: d.gauge_color, thickness: 0.35 }},
            bgcolor: '#262b33',
            borderwidth: 0
        }}
    }}];

    const gaugeLayout = {{
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        margin: {{ l: 20, r: 20, t: 20, b: 5 }},
        height: 105,
        annotations: [{{
            x: 0.5,
            y: 0.18,
            text: `<b>${{d.gauge_label}}</b>`,
            showarrow: false,
            font: {{ size: 16, color: d.gauge_color }}
        }}]
    }};

    Plotly.react('gauge-chart', gaugeData, gaugeLayout, {{ displayModeBar: false, responsive: true }});

    const shapes = [
        {{
            type: 'line',
            x0: d.avg_dec_line,
            x1: d.avg_dec_line,
            y0: 0,
            y1: d.y_max,
            line: {{ color: '#e05a2b', width: 1.5, dash: 'dash' }}
        }},
        {{
            type: 'line',
            x0: d.avg_gain_line,
            x1: d.avg_gain_line,
            y0: 0,
            y1: d.y_max,
            line: {{ color: '#2ea043', width: 1.5, dash: 'dash' }}
        }}
    ];

    const annotations = [...d.annotations];

    if (pinnedTicker) {{
        const found = d.constituents.find(item => item.t === pinnedTicker);
        if (found) {{
            const clampedX = Math.max(d.x_min + 0.3, Math.min(d.x_max - 0.3, found.r));
            shapes.push({{
                type: 'line',
                x0: clampedX,
                x1: clampedX,
                y0: 0,
                y1: d.y_max,
                line: {{ color: '#58a6ff', width: 2, dash: 'dot' }}
            }});
            annotations.push({{
                x: clampedX,
                y: d.y_max * 0.94,
                text: `<b>${{found.t}} (${{found.r >= 0 ? '+' : ''}}${{found.r.toFixed(2)}}%)</b>`,
                showarrow: true,
                arrowhead: 2,
                arrowcolor: '#58a6ff',
                ax: 0,
                ay: -18,
                bgcolor: '#0d1117',
                bordercolor: '#58a6ff',
                borderwidth: 1,
                font: {{ size: 11, color: '#58a6ff' }}
            }});
        }}
    }}

    const mbadTraces = [
        {{
            x: d.x_neg,
            y: d.y_neg,
            mode: 'lines',
            line: {{ color: '#d9532f', width: 2 }},
            fill: 'tozeroy',
            fillcolor: 'rgba(217, 83, 47, 0.55)',
            name: 'Declining (ETF-Wt)',
            hovertemplate: 'Return: %{{x:.2f}}%<br>ETF Density: %{{y:.3f}}<extra></extra>'
        }},
        {{
            x: d.x_pos,
            y: d.y_pos,
            mode: 'lines',
            line: {{ color: '#2e8b57', width: 2 }},
            fill: 'tozeroy',
            fillcolor: 'rgba(46, 139, 87, 0.55)',
            name: 'Advancing (ETF-Wt)',
        }},
        {{
          x: d.x_eq,
          y: d.y_eq,
          mode: 'lines',
          line: {{ color: '#a371f7', width: 2, dash: 'dash' }},
          fill: 'tozeroy',
          fillcolor: 'rgba(163, 113, 247, 0.12)',
            name: 'Equal-Weighted Overlay',
            hovertemplate: 'Return: %{{x:.2f}}%<br>ETF Density: %{{y:.3f}}<extra></extra>'
        }},
        {{
            x: d.dot_x,
            y: d.dot_y,
            mode: 'markers',
            marker: {{
                size: d.dot_sizes,
                color: d.dot_colors,
                line: {{ width: 1, color: '#0d1117' }}
            }},
            showlegend: false,
            hoverinfo: 'skip'
        }}
    ];

    const mbadLayout = {{
        paper_bgcolor: '#161b22',
        plot_bgcolor: '#161b22',
        height: 450,
        margin: {{ l: 25, r: 45, t: 15, b: 40 }},
        legend: {{
            x: 0.01,
            y: 0.98,
            bgcolor: 'rgba(0,0,0,0)',
            font: {{ color: '#c9d1d9', size: 11 }}
        }},
        xaxis: {{
            range: [d.x_min, d.x_max],
            ticksuffix: '%',
            gridcolor: '#21262d',
            zerolinecolor: '#30363d',
            tickfont: {{ color: '#8b949e', size: 11 }}
        }},
        yaxis: {{
            side: 'right',
            range: [0, d.y_max],
            gridcolor: '#21262d',
            zerolinecolor: '#30363d',
            tickfont: {{ color: '#8b949e', size: 10 }}
        }},
        shapes: shapes,
        annotations: annotations
    }};

    Plotly.react('mbad-chart', mbadTraces, mbadLayout, {{ displayModeBar: false, responsive: true }});
}}

function renderConstituentTable() {{
    const d = MBAD_DATA[currentScope][currentTf];
    if (!d) return;

    document.getElementById('th-ret').textContent = `${{currentTf}} % Chg`;
    document.getElementById('th-wt').textContent = `${{d.etf}} Weight %`;

    let rows = [...d.constituents];

    if (currentFilter === 'ADV') {{
        rows = rows.filter(r => r.r >= 0);
    }} else if (currentFilter === 'DEC') {{
        rows = rows.filter(r => r.r < 0);
    }}

    if (searchQuery.trim() !== '') {{
        const q = searchQuery.trim().toLowerCase();
        rows = rows.filter(r =>
            r.t.toLowerCase().includes(q) ||
            r.n.toLowerCase().includes(q) ||
            r.s.toLowerCase().includes(q)
        );
    }}

    rows.sort((a, b) => {{
        const valA = a[sortCol];
        const valB = b[sortCol];
        if (typeof valA === 'string') {{
            return sortAsc ? valA.localeCompare(valB) : valB.localeCompare(valA);
        }}
        return sortAsc ? valA - valB : valB - valA;
    }});

    const pinNote = pinnedTicker ? ` | Pinned: ${{pinnedTicker}} (click row again to unpin)` : ' | Click row to pin on curve';
    document.getElementById('table-title').textContent =
        `${{currentScope}} Constituents (${{rows.length}} shown, ${{currentTf}})${{pinNote}}`;

    const tbody = document.getElementById('constituents-tbody');
    tbody.innerHTML = rows.map(r => {{
        const retColor = r.r >= 0 ? '#2ea043' : '#e05a2b';
        const contribColor = r.c >= 0 ? '#2ea043' : '#e05a2b';
        const selectedClass = pinnedTicker === r.t ? 'selected-row' : '';
        return `
            <tr class="${{selectedClass}}" data-ticker="${{r.t}}">
                <td>${{r.t}}</td>
                <td>${{r.n}}</td>
                <td><span class="sector-link" data-sector="${{r.s}}">${{r.s}}</span></td>
                <td>$${{r.p.toFixed(2)}}</td>
                <td style="color:${{retColor}}; font-weight:600;">${{r.r >= 0 ? '+' : ''}}${{r.r.toFixed(2)}}%</td>
                <td>${{r.w.toFixed(2)}}%</td>
                <td style="color:${{contribColor}};">${{r.c >= 0 ? '+' : ''}}${{r.c.toFixed(3)}}%</td>
            </tr>
        `;
    }}).join('');
}}

function refreshAll() {{
    renderChartAndSummary();
    renderConstituentTable();
}}

document.getElementById('scope-selector').addEventListener('change', (e) => {{
    currentScope = e.target.value;
    pinnedTicker = null;
    refreshAll();
}});

document.getElementById('tf-selector').addEventListener('click', (e) => {{
    const btn = e.target.closest('.tf-pill');
    if (btn && btn.dataset.tf) {{
        currentTf = btn.dataset.tf;
        refreshAll();
    }}
}});

document.getElementById('breadth-filter').addEventListener('click', (e) => {{
    const btn = e.target.closest('.filter-btn');
    if (btn && btn.dataset.filter) {{
        currentFilter = btn.dataset.filter;
        document.querySelectorAll('.filter-btn').forEach(b => b.classList.toggle('active', b === btn));
        renderConstituentTable();
    }}
}});

document.getElementById('ticker-search').addEventListener('input', (e) => {{
    searchQuery = e.target.value;
    renderConstituentTable();
}});

document.querySelectorAll('thead th[data-sort]').forEach(th => {{
    th.addEventListener('click', () => {{
        const col = th.dataset.sort;
        if (sortCol === col) {{
            sortAsc = !sortAsc;
        }} else {{
            sortCol = col;
            sortAsc = (col === 't' || col === 'n' || col === 's');
        }}
        renderConstituentTable();
    }});
}});

document.getElementById('constituents-tbody').addEventListener('click', (e) => {{
    const secLink = e.target.closest('.sector-link');
    if (secLink && secLink.dataset.sector) {{
        e.stopPropagation();
        const targetSector = secLink.dataset.sector;
        if (MBAD_DATA[targetSector]) {{
            currentScope = targetSector;
            pinnedTicker = null;
            refreshAll();
        }}
        return;
    }}

    const tr = e.target.closest('tr[data-ticker]');
    if (tr) {{
        const ticker = tr.dataset.ticker;
        pinnedTicker = (pinnedTicker === ticker) ? null : ticker;
        refreshAll();
    }}
}});

refreshAll();
</script>
</body>
</html>
"""
    output_file = "index.html"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(html)
    print(
        f"Interactive ETF-Holdings Weighted MBAD dashboard saved to {output_file} (Updated:"
        f" {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')})"
    )


if __name__ == "__main__":
    generate_interactive_sector_dashboard()








