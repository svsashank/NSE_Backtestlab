"""
Strategy 10 — Industry Overlays (ranking unchanged)
===================================================
s09 showed that tilting the RANK toward strong industries costs 6–12 pts
CAGR. This strategy keeps the s03 rank exactly (SMA21/SMA200) and instead
uses industry information in the portfolio DECISIONS:

  mode 0  control      — no overlay; must reproduce s03 exactly
  mode 1  cap          — at most `ov_cap` stocks per industry (or sector).
                         Applies to NEW buys only (no forced sells). Skipped
                         candidates are replaced from further down the hold
                         zone (top-25 eligible).
  mode 2  exit_weak    — a held stock whose industry is Lagging (score < 50
                         and falling over 20 sessions) is sold once it ranks
                         outside the top `ov_weak_rank` of the hold zone,
                         instead of the normal top 25.
  mode 3  hold_strong  — a held stock whose industry is Leading (score ≥ 50
                         and rising) is kept while it still passes all filters
                         and ranks within the top `ov_strong_rank` passers,
                         even if it has left the top-25 hold zone.
  mode 4  regime       — industry breadth: share of industries (≥ min_n
                         stocks) whose median stock is above its SMA200
                         (SMA21/SMA200 > 1). If below `ov_breadth`, the
                         equity sleeve runs at `ov_low_exposure` (rest cash).
                         This is ABSOLUTE strength — relative scores always
                         average 50, so they can't time the market.

Industry score (same as the Sector Rotation tab): mean percentile of the
SMA ratio of the industry's stocks among all valid stocks, point-in-time.

Caveats: today's Yahoo classification applied to all history; TOPUP lots
(regime mode) inherit the original entry date for holding-period / tax.

BT_PARAMS (numeric):
    ov_mode 0..4 · ov_cap (3) · ov_cap_level 0=industry 1=sector
    ov_weak_rank (15) · ov_strong_rank (40)
    ov_breadth (0.40) · ov_low_exposure (0.50)
    ov_min_n (3) · ov_change_days (20) · run_label
"""

import json
import os

import numpy as np
import pandas as pd

STRATEGY_ID   = "s10_industry_overlay"
STRATEGY_NAME = "Industry Overlays (rank unchanged)"

P = {
    "ov_mode": 0,
    "ov_cap": 3,
    "ov_cap_level": 0,
    "ov_weak_rank": 15,
    "ov_strong_rank": 40,
    "ov_breadth": 0.40,
    "ov_low_exposure": 0.50,
    "ov_min_n": 3,
    "ov_change_days": 20,
}
_INT = ("ov_mode", "ov_cap", "ov_cap_level", "ov_weak_rank", "ov_strong_rank", "ov_min_n", "ov_change_days")

_MAP_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "industry_map.json")
_GROUPS = {}
_LOG = {"regime_low": 0, "regime_total": 0, "cap_skips": 0, "weak_exits": 0, "strong_holds": 0}


def _load_groups():
    with open(_MAP_FILE) as f:
        tick = json.load(f)["tickers"]
    for lvl in ("industry", "sector"):
        _GROUPS[lvl] = {s: (v.get(lvl) or None) for s, v in tick.items()}


def get_config_overrides():
    o = {"max_volatility": 0.80, "cmf_threshold": 0.05, "hold_zone_size": 25, "retention_rank": 0}
    o.update(P)
    return o


def configure(config):
    for k in P:
        if k in config and config[k] is not None:
            P[k] = config[k]
    for k in _INT:
        P[k] = int(P[k])
    for k in ("ov_breadth", "ov_low_exposure"):
        P[k] = float(P[k])
    _load_groups()
    print(f"   s10 overlay: " + " ".join(f"{k}={v}" for k, v in P.items()))


def _sym(t):
    return t.replace(".NS", "").replace(".BO", "").upper()


def _grp(t, level="industry"):
    return _GROUPS[level].get(_sym(t))


def rank_fn(ind, idx, tickers):
    """Identical to s03 / live screener."""
    sma_s = ind["sma_short"].iloc[idx]
    sma_l = ind["sma_long"].iloc[idx].replace(0, np.nan)
    return (sma_s / sma_l).reindex(tickers)


def _ratio_row(ind, idx):
    r = ind["sma_short"].iloc[idx] / ind["sma_long"].iloc[idx].replace(0, np.nan)
    ok = ind["close"].iloc[idx].notna() & r.notna()
    return r[ok]


def industry_state(ind, idx):
    """Return (score_now, score_change, breadth_share) at idx, industry level."""
    if not _GROUPS:
        _load_groups()
    mn = P["ov_min_n"]

    def scores(j):
        r = _ratio_row(ind, j)
        df = pd.DataFrame({"p": r.rank(pct=True), "r": r,
                           "g": [_grp(t) for t in r.index]}).dropna(subset=["g"])
        agg = df.groupby("g").agg(p=("p", "mean"), med=("r", "median"), n=("p", "size"))
        return agg[agg["n"] >= mn]

    now = scores(idx)
    j = idx - P["ov_change_days"]
    change = (now["p"] - scores(j)["p"]).dropna() if j >= 0 else pd.Series(dtype=float)
    breadth = float((now["med"] > 1.0).mean()) if len(now) else np.nan
    return now["p"], change, breadth


def select_fn(ind, screen_date, held, top_n, hold_zone, all_passing, default_target):
    mode = P["ov_mode"]
    if mode == 0:
        return default_target, 1.0

    idx = ind["close"].index.get_indexer([screen_date], method="ffill")[0]
    hz = hold_zone["ticker"].tolist() if not hold_zone.empty else []
    tn = top_n["ticker"].tolist() if not top_n.empty else []
    ap = all_passing["ticker"].tolist() if not all_passing.empty else []
    hz_pos = {t: i + 1 for i, t in enumerate(hz)}
    size = len(tn) if len(tn) else 15
    size = max(size, len(default_target))

    if mode == 4:
        _, _, breadth = industry_state(ind, idx)
        _LOG["regime_total"] += 1
        if pd.notna(breadth) and breadth < P["ov_breadth"]:
            _LOG["regime_low"] += 1
            return default_target, P["ov_low_exposure"]
        return default_target, 1.0

    if mode == 1:
        level = "sector" if P["ov_cap_level"] else "industry"
        kept = [t for t in held if t in hz_pos]
        counts = {}
        for t in kept:
            g = _grp(t, level)
            if g:
                counts[g] = counts.get(g, 0) + 1
        target = list(kept)
        skips = 0
        for t in hz:                                  # rank order, top-25 eligible
            if len(target) >= 15:
                break
            # Baseline buys only from top-15; going deeper is allowed only to
            # replace candidates skipped for the cap on THIS date.
            if hz_pos[t] > len(tn) + skips:
                break
            if t in target:
                continue
            g = _grp(t, level)
            if g and counts.get(g, 0) >= P["ov_cap"]:
                skips += 1
                _LOG["cap_skips"] += 1
                continue
            target.append(t)
            if g:
                counts[g] = counts.get(g, 0) + 1
        return target, 1.0

    score, change, _ = industry_state(ind, idx)

    def phase(t):
        g = _grp(t)
        if g is None or g not in score.index or g not in change.index:
            return None
        s, c = score[g], change[g]
        if s >= 0.5 and c >= 0:
            return "leading"
        if s < 0.5 and c < 0:
            return "lagging"
        return "other"

    if mode == 2:
        kept = []
        for t in held:
            if t not in hz_pos:
                continue
            if phase(t) == "lagging" and hz_pos[t] > P["ov_weak_rank"]:
                _LOG["weak_exits"] += 1
                continue
            kept.append(t)
        buys = [t for t in tn if t not in held]
        return (kept + buys)[:15], 1.0

    if mode == 3:
        ap_pos = {t: i + 1 for i, t in enumerate(ap)}
        kept = []
        for t in held:
            if t in hz_pos:
                kept.append(t)
            elif phase(t) == "leading" and ap_pos.get(t, 999) <= P["ov_strong_rank"]:
                _LOG["strong_holds"] += 1
                kept.append(t)
        buys = [t for t in tn if t not in held]
        return (kept + buys)[:15], 1.0

    return default_target, 1.0


def diagnostics(ind, dates):
    out = dict(_LOG)
    if out["regime_total"]:
        out["regime_low_share"] = out["regime_low"] / out["regime_total"]
    return out
