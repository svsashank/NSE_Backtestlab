"""
Strategy 09 — Sector / Industry Tilt
====================================
Same filter funnel + near-miss/hold-zone logic as Strategy 03 (the live
screener). Only the RANK changes: it is tilted toward stocks whose
industry is strong, using the same industry score as the live
Sector Rotation tab.

Question: does favouring stocks in strong industries (industry momentum,
Moskowitz & Grinblatt 1999) add return on top of stock-level momentum?

Industry score, computed point-in-time at each screen date:
    stock_pct  = percentile of SMA21/SMA200 among ALL valid stocks (0–1)
    ind_score  = mean stock_pct of the industry's stocks
    Groups with fewer than `sec_min_n` stocks get no score (too noisy).

    signal 0 "level":  use ind_score as is      (strong industries)
    signal 1 "change": ind_score now − ind_score `sec_change_days` sessions ago
                       (industries gaining strength / rotating in)

Two ways to apply it:
    mode 0 "blend":  score = (1 − w)·stock_pct + w·pct(industry signal)
                     w = 0 reproduces s03 exactly (control).
                     Stocks with no industry score get a neutral 0.5.
    mode 1 "filter": only stocks in the top `sec_top_frac` of industries
                     (by signal) rank normally; every other stock (including
                     unclassified / small groups) ranks below all of them,
                     keeping its own order.

Classification: industry_map.json (Yahoo sector/industry, copied from
NSE_1000Cr_Momentum). Caveat — today's classification is applied to the
whole history (small look-ahead: a company that changed business, e.g.
Raymond, is grouped by what it is now).

Tunable via BT_PARAMS (numeric only — run_backtest casts params to float):
    sec_weight       blend weight w                     (default 0.30)
    sec_mode         0 = blend, 1 = filter              (default 0)
    sec_level        0 = industry (~125), 1 = sector (12) (default 0)
    sec_signal       0 = level, 1 = change              (default 0)
    sec_top_frac     filter: share of industries kept   (default 0.50)
    sec_min_n        min stocks for a group score       (default 3)
    sec_change_days  lookback for signal 1, sessions    (default 20)
    run_label        tag for diagnostic_output filename
"""

import json
import os

import numpy as np
import pandas as pd

STRATEGY_ID   = "s09_sector_tilt"
STRATEGY_NAME = "Sector / Industry Tilt"

P = {
    "sec_weight": 0.30,
    "sec_mode": 0,
    "sec_level": 0,
    "sec_signal": 0,
    "sec_top_frac": 0.50,
    "sec_min_n": 3,
    "sec_change_days": 20,
}

_MAP_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "industry_map.json")
_GROUPS = {}   # level -> {SYMBOL: group}


def _load_groups():
    with open(_MAP_FILE) as f:
        tick = json.load(f)["tickers"]
    for lvl in ("industry", "sector"):
        _GROUPS[lvl] = {s: (v.get(lvl) or None) for s, v in tick.items()}


def get_config_overrides():
    o = {
        "max_volatility": 0.80,   # same as s03 / s07 baseline
        "cmf_threshold" : 0.05,
        "hold_zone_size": 25,
        "retention_rank": 0,
    }
    o.update(P)
    return o


def configure(config):
    for k in P:
        if k in config and config[k] is not None:
            P[k] = config[k]
    for k in ("sec_mode", "sec_level", "sec_signal", "sec_min_n", "sec_change_days"):
        P[k] = int(P[k])
    for k in ("sec_weight", "sec_top_frac"):
        P[k] = float(P[k])
    if not 0 <= P["sec_weight"] <= 1:
        raise ValueError(f"sec_weight must be in [0,1], got {P['sec_weight']}")
    if not 0 < P["sec_top_frac"] <= 1:
        raise ValueError(f"sec_top_frac must be in (0,1], got {P['sec_top_frac']}")
    _load_groups()
    lvl = "sector" if P["sec_level"] else "industry"
    n_cls = sum(1 for g in _GROUPS[lvl].values() if g)
    print(f"   s09: mode={'filter' if P['sec_mode'] else 'blend'} w={P['sec_weight']:.2f} "
          f"level={lvl} signal={'change' if P['sec_signal'] else 'level'} "
          f"top_frac={P['sec_top_frac']:.2f} min_n={P['sec_min_n']} | {n_cls} tickers classified")


def _sym(t):
    return t.replace(".NS", "").replace(".BO", "").upper()


def _ratio(ind, idx, tickers):
    sma_s = ind["sma_short"].iloc[idx]
    sma_l = ind["sma_long"].iloc[idx].replace(0, np.nan)
    return (sma_s / sma_l).reindex(tickers)


def _industry_score(stock_pct, groups, min_n):
    """Mean stock percentile per group; groups smaller than min_n → NaN."""
    df = pd.DataFrame({"p": stock_pct, "g": groups}).dropna()
    agg = df.groupby("g")["p"].agg(["mean", "count"])
    return agg["mean"].where(agg["count"] >= min_n)


def group_signal(ind, idx, tickers):
    """Per-group signal Series at idx (exposed for diagnostics)."""
    if not _GROUPS:
        _load_groups()
    gmap = _GROUPS["sector" if P["sec_level"] else "industry"]
    groups = pd.Series({t: gmap.get(_sym(t)) for t in tickers})

    pct_now = _ratio(ind, idx, tickers).rank(pct=True)
    sig = _industry_score(pct_now, groups, P["sec_min_n"])
    if P["sec_signal"] == 1:
        j = idx - P["sec_change_days"]
        if j < 0:
            return pd.Series(dtype=float), groups, pct_now
        pct_then = _ratio(ind, j, tickers).rank(pct=True)
        then = _industry_score(pct_then, groups, P["sec_min_n"])
        sig = (sig - then).dropna()
    return sig.dropna(), groups, pct_now


def rank_fn(ind, idx, tickers):
    w = P["sec_weight"]
    sig, groups, stock_pct = group_signal(ind, idx, tickers)
    stock_sig = groups.map(sig)                     # NaN = unclassified / small group / no history

    if P["sec_mode"] == 1:
        # Filter: keep top fraction of scored groups
        if len(sig):
            k = max(1, int(round(len(sig) * P["sec_top_frac"])))
            keep = set(sig.sort_values(ascending=False).index[:k])
            in_top = groups.isin(keep)
        else:
            in_top = pd.Series(True, index=groups.index)   # no signal yet → no tilt
        score = stock_pct.where(in_top, stock_pct - 1.0)
    else:
        if w == 0:
            score = stock_pct                        # control: identical order to s03
        else:
            g_pct = stock_sig.rank(pct=True).fillna(0.5)
            score = (1 - w) * stock_pct + w * g_pct

    return score.where(stock_pct.notna()).reindex(tickers)


def diagnostics(ind, dates):
    """How concentrated are top-ranked stocks in strong industries?
    Share of the base top-15 (by SMA ratio) sitting in the top half of
    industries, averaged across rebalance dates."""
    shares = []
    for d in dates:
        idx = ind["close"].index.get_indexer([d], method="ffill")[0]
        if idx < 0:
            continue
        valid = ind["close"].iloc[idx].notna() & ind["sma_long"].iloc[idx].notna()
        tick = valid[valid].index.tolist()
        if len(tick) < 50:
            continue
        sig, groups, pct = group_signal(ind, idx, tick)
        if not len(sig):
            continue
        top_half = set(sig.sort_values(ascending=False).index[: max(1, len(sig) // 2)])
        top15 = pct.sort_values(ascending=False).index[:15]
        shares.append(float(groups.reindex(top15).isin(top_half).mean()))
    return {"base_top15_share_in_top_half_groups": float(np.mean(shares)) if shares else None,
            "diag_dates": len(shares)}
