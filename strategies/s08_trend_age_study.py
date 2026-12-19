"""
Strategy 08 — Trend-Age Study (step zero for an early-entry strategy)
=====================================================================
This is a RESEARCH run, not a new strategy yet.

  * rank_fn is the baseline SMA21/SMA200 ratio with s03 settings, so the
    portfolio backtest that runs alongside is a control: it should match
    s03 / s07 `n0a0_s1_mo` (≈38.3% CAGR monthly). If it doesn't, distrust
    the study too.
  * diagnostics() does the real work: a universe-wide study of whether
    YOUNG uptrends have more forward return left in them than old,
    stretched ones. Nothing here changes the simulation.

Question
--------
Live entries have usually run up 150–200% before they qualify. Do stocks
earlier in their uptrend (younger trend age, less extension) earn more
over the next 1 / 3 / 6 months than late-stage ones?

Trend-age definitions (all use only data up to the sample date)
---------------------------------------------------------------
  gc    Golden-cross age: trading days since SMA50 crossed above SMA200.
        Hysteresis: the regime only ends after SMA50 stays below SMA200
        for `ta_hysteresis` consecutive days, so one wobble doesn't reset it.
  turn  200DMA turn age: days since SMA200's 20-day change turned positive
        (same hysteresis).
  bo    Breakout age: days since the first new 52-week high that came after
        ≥ `ta_base_days` sessions without one (a fresh breakout from a base).
        Only counted while ≤ 504 days old.

  Left-censoring: a regime already in progress when a stock's data begins
  has an unknown start, so its age is set to NaN (never mistaken for young).

Sample
------
Monthly sample dates = the backtest's rebalance dates. On each date the
population is: ADV ≥ min_adv, ann. vol ≤ max_volatility, SMA200 available,
close > SMA200 (in an uptrend — the only place an early-entry strategy
would look).

Forward return h ∈ {21, 63, 126} sessions, as EXCESS over the median
forward return of all liquid stocks that date (removes market moves).
Stocks with no price h sessions later are dropped (survivorship: the
universe is today's tickers, so failures are under-represented — this
FLATTERS young trends; read results relatively).

Output
------
diagnostic_output/s08_trend_age_study__grid.json — full tables:
  age buckets × horizon (per definition, full period and both halves),
  age × extension (close/SMA200) grid, run-up from 52W low buckets,
  rank-IC of −age vs forward excess return.
A few headline scalars are also merged into the run's performance stats.

Tunable via BT_PARAMS (optional):
  ta_hysteresis  days below before a regime ends   (default 10)
  ta_base_days   base length for a fresh breakout  (default 126)
  ta_split_date  date splitting the two halves     (default 2022-07-01)
"""

import json
import os

import numpy as np
import pandas as pd

STRATEGY_ID   = "s08_trend_age_study"
STRATEGY_NAME = "Trend-Age Study (control: SMA ratio)"

P = {
    "ta_hysteresis": 10,
    "ta_base_days": 126,
    "ta_split_date": "2022-07-01",
}

HORIZONS  = {"1m": 21, "3m": 63, "6m": 126}
AGE_EDGES = [0, 20, 40, 80, 160, 320, np.inf]
AGE_LBL   = ["0-20", "20-40", "40-80", "80-160", "160-320", "320+"]
EXT_EDGES = [0, 1.10, 1.25, 1.50, 2.00, np.inf]
EXT_LBL   = ["<1.10", "1.10-1.25", "1.25-1.50", "1.50-2.00", "2.00+"]
RUN_EDGES = [-np.inf, 0.5, 1.0, 1.5, 2.0, np.inf]
RUN_LBL   = ["<50%", "50-100%", "100-150%", "150-200%", "200%+"]
AGE_DEFS  = ["gc", "turn", "bo"]


def get_config_overrides():
    o = {
        "max_volatility": 0.80,   # same as s03 / s07 control
        "cmf_threshold" : 0.05,
        "hold_zone_size": 25,
        "retention_rank": 0,
    }
    o.update({k: v for k, v in P.items() if k != "ta_split_date"})
    return o


def configure(config):
    for k in ("ta_hysteresis", "ta_base_days"):
        if k in config and config[k] is not None:
            P[k] = int(config[k])
    P["_min_adv"] = float(config["min_adv"])
    P["_max_vol"] = float(config["max_volatility"])
    print(f"   s08 study: hysteresis={P['ta_hysteresis']}d base={P['ta_base_days']}d "
          f"min_adv={P['_min_adv']} max_vol={P['_max_vol']}")


def rank_fn(ind, idx, tickers):
    """Control: SMA21/SMA200 ratio, identical to s03 / the live screener."""
    sma_s = ind["sma_short"].iloc[idx]
    sma_l = ind["sma_long"].iloc[idx].replace(0, float("nan"))
    return (sma_s / sma_l).reindex(tickers)


# ── Trend-age features ──────────────────────────────────────────────────────
def regime_age(cond, valid, hysteresis):
    """Days since the current regime began, where a regime starts on the first
    day `cond` is True and ends only after `hysteresis` consecutive False days.
    NaN outside a regime, on invalid days, and for regimes whose start was not
    observed (already running when the stock's valid data began)."""
    c = cond.values.astype(bool)
    v = valid.values.astype(bool)
    n, m = c.shape
    out = np.full((n, m), np.nan)
    active = np.zeros(m, bool)
    known = np.zeros(m, bool)       # current regime's start was observed
    seen_off = np.zeros(m, bool)    # observed at least one valid non-regime day
    age = np.zeros(m)
    off = np.zeros(m)
    for i in range(n):
        ci = c[i] & v[i]
        vi = v[i]
        # end regimes after a long enough break
        off = np.where(active & vi & ~ci, off + 1, np.where(active & ci, 0, off))
        ended = active & (off >= hysteresis)
        active &= ~ended
        age[ended] = 0
        seen_off |= vi & ~ci & ~active
        # start new regimes
        start = ~active & ci
        known = np.where(start, seen_off, known)
        active |= start
        age[start] = 0
        off[start] = 0
        age = np.where(active & vi, age + 1, age)
        row = np.where(active & known & vi, age, np.nan)
        out[i] = row
    return pd.DataFrame(out, index=cond.index, columns=cond.columns)


def breakout_age(close, high, base_days, max_age=504):
    """Days since the last fresh 52W-high breakout (new high after ≥ base_days
    sessions without one)."""
    prior_high = high.rolling(252, min_periods=252).max().shift(1)
    new_high = (close >= prior_high).values
    ok = prior_high.notna().values
    n, m = close.shape
    out = np.full((n, m), np.nan)
    since_high = np.full(m, np.nan)   # sessions since last new high (NaN = unknown)
    since_bo = np.full(m, np.nan)     # sessions since last fresh breakout
    for i in range(n):
        nh = new_high[i] & ok[i]
        fresh = nh & (since_high >= base_days)          # NaN >= x is False
        since_bo = np.where(fresh, 0, since_bo + 1)
        since_high = np.where(nh, 0, since_high + 1)
        # first observed new high initialises the counter
        since_high = np.where(np.isnan(since_high) & nh, 0, since_high)
        out[i] = np.where(since_bo <= max_age, since_bo, np.nan)
    return pd.DataFrame(out, index=close.index, columns=close.columns)


def _features(ind):
    close, high = ind["close"], ind["high"]
    sma200 = ind["sma_long"]
    sma50 = close.rolling(50, min_periods=50).mean()
    valid_gc = sma50.notna() & sma200.notna()
    gc = regime_age(sma50 > sma200, valid_gc, P["ta_hysteresis"])
    valid_turn = sma200.notna() & sma200.shift(20).notna()
    turn = regime_age(sma200 > sma200.shift(20), valid_turn, P["ta_hysteresis"])
    bo = breakout_age(close, high, P["ta_base_days"])
    low_252 = ind["low"].rolling(252, min_periods=200).min()
    return {
        "gc": gc, "turn": turn, "bo": bo,
        "ext": close / sma200.replace(0, np.nan),
        "runup": close / low_252.replace(0, np.nan) - 1,
    }


# ── Sample assembly ─────────────────────────────────────────────────────────
def _panel(ind, dates, feats):
    close = ind["close"]
    rows = []
    for d in dates:
        i = close.index.get_indexer([d], method="ffill")[0]
        if i < 0:
            continue
        c0 = close.iloc[i]
        liquid = (ind["adv"].iloc[i] >= P["_min_adv"]) & c0.notna() \
                 & ind["sma_long"].iloc[i].notna() & (ind["ann_vol"].iloc[i] <= P["_max_vol"])
        if liquid.sum() < 50:
            continue
        df = pd.DataFrame({"ticker": c0.index, "date": close.index[i]})
        df = df.set_index("ticker")
        for k in ("gc", "turn", "bo", "ext", "runup"):
            df[k] = feats[k].iloc[i]
        df["sma_ratio"] = ind["rank_score"].iloc[i]
        for h, n in HORIZONS.items():
            if i + n < len(close):
                fwd = close.iloc[i + n] / c0 - 1
                mkt = fwd[liquid].median()
                df[f"x_{h}"] = fwd - mkt
            else:
                df[f"x_{h}"] = np.nan
        df["uptrend"] = (c0 > ind["sma_long"].iloc[i])
        rows.append(df[liquid & df["uptrend"]])
    return pd.concat(rows).reset_index() if rows else pd.DataFrame()


def _f(x):
    x = float(x)
    return None if (np.isnan(x) or np.isinf(x)) else round(x, 5)


def _cell(s, clip):
    s = s.dropna()
    if len(s) < 30:
        return {"n": int(len(s))}
    w = s.clip(*clip)
    return {"n": int(len(s)), "mean": _f(w.mean()), "median": _f(s.median()),
            "hit": _f((s > 0).mean())}


def _bucket_table(df, col, edges, labels, clips):
    b = pd.cut(df[col], edges, labels=labels, right=False)
    out = {}
    for lbl in labels:
        sub = df[b == lbl]
        out[lbl] = {h: _cell(sub[f"x_{h}"], clips[h]) for h in HORIZONS}
    out["_all"] = {h: _cell(df[f"x_{h}"], clips[h]) for h in HORIZONS}
    out["_no_regime"] = {h: _cell(df[df[col].isna()][f"x_{h}"], clips[h]) for h in HORIZONS}
    return out


def _grid(df, age_col, clips, h="3m"):
    a = pd.cut(df[age_col], AGE_EDGES, labels=AGE_LBL, right=False)
    e = pd.cut(df["ext"], EXT_EDGES, labels=EXT_LBL, right=False)
    out = {}
    for al in AGE_LBL:
        out[al] = {el: _cell(df[(a == al) & (e == el)][f"x_{h}"], clips[h]) for el in EXT_LBL}
    return out


def _rank_ic(df, col, h):
    """Mean per-date Spearman of −age vs forward excess return, with t-stat."""
    ics = []
    for _, g in df.groupby("date"):
        g = g[[col, f"x_{h}"]].dropna()
        if len(g) < 30:
            continue
        ics.append(g[col].rank().corr(g[f"x_{h}"].rank()) * -1)
    if len(ics) < 5:
        return {"n_dates": len(ics)}
    ics = np.array(ics)
    return {"n_dates": len(ics), "mean": _f(ics.mean()),
            "t": _f(ics.mean() / (ics.std(ddof=1) / np.sqrt(len(ics))))}


def diagnostics(ind, dates):
    print("\n── s08 trend-age study ──")
    feats = _features(ind)
    df = _panel(ind, dates, feats)
    if df.empty:
        raise RuntimeError("s08 study: empty sample panel — check dates/filters")
    print(f"   panel: {len(df)} stock-dates, {df['date'].nunique()} dates")

    clips = {h: tuple(df[f"x_{h}"].quantile([0.01, 0.99]).values) for h in HORIZONS}
    split = pd.Timestamp(P["ta_split_date"])
    halves = {"h1": df[df["date"] < split], "h2": df[df["date"] >= split]}

    result = {
        "params": {k: v for k, v in P.items() if not k.startswith("_")},
        "sample": {"stock_dates": int(len(df)), "dates": int(df["date"].nunique()),
                   "first": str(df["date"].min().date()), "last": str(df["date"].max().date())},
        "winsor_clip": {h: [_f(a), _f(b)] for h, (a, b) in clips.items()},
        "age_buckets": {}, "age_buckets_halves": {}, "age_x_extension_3m": {},
        "rank_ic_young": {}, "runup_buckets": {}, "extension_buckets": {},
        "spearman_age_vs_sma_ratio": {},
    }
    for col in AGE_DEFS:
        result["age_buckets"][col] = _bucket_table(df, col, AGE_EDGES, AGE_LBL, clips)
        result["age_buckets_halves"][col] = {
            k: _bucket_table(v, col, AGE_EDGES, AGE_LBL, clips) for k, v in halves.items()}
        result["age_x_extension_3m"][col] = _grid(df, col, clips)
        result["rank_ic_young"][col] = {h: _rank_ic(df, col, h) for h in HORIZONS}
        rhos = [g[col].rank().corr(g["sma_ratio"].rank())
                for _, g in df.groupby("date") if g[col].notna().sum() >= 30]
        result["spearman_age_vs_sma_ratio"][col] = _f(np.nanmean(rhos)) if rhos else None
    result["runup_buckets"] = _bucket_table(df, "runup", RUN_EDGES, RUN_LBL, clips)
    result["extension_buckets"] = _bucket_table(df, "ext", EXT_EDGES, EXT_LBL, clips)

    os.makedirs("diagnostic_output", exist_ok=True)
    path = "diagnostic_output/s08_trend_age_study__grid.json"
    with open(path, "w") as f:
        json.dump(result, f, indent=1, allow_nan=False)
    print(f"   wrote {path}")
    print("##S08_GRID## " + json.dumps(result, allow_nan=False))

    head = {"ta_panel_rows": int(len(df))}
    for col in AGE_DEFS:
        ic = result["rank_ic_young"][col]["3m"]
        head[f"ta_ic3m_{col}"] = ic.get("mean")
        head[f"ta_ic3m_{col}_t"] = ic.get("t")
    return head
