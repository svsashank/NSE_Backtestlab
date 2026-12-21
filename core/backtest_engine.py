"""
core/backtest_engine.py — Universal momentum strategy backtester.

Built on core/screener_engine.run_screen() so the backtest funnel is
IDENTICAL to the live screeners (same filters, same CMF, same ranking).
Portfolio mechanics (share counts, cash modes, transaction costs, retention
buffer) follow Momentum_Backtest_Universal_v3.ipynb, generalized to be
config-driven for both US and India.

Required config keys (in addition to the screener_engine keys):
    cost_buy            fractional transaction cost on buys (e.g. 0.0008)
    cost_sell           fractional transaction cost on sells
    cash_mode           'partial' or 'full_or_cash'
    min_stocks_to_invest  only used when cash_mode == 'full_or_cash'
    retention_rank      HOLD if a held stock passes funnel and rank <=
                         retention_rank (set to 0 to disable — i.e. sell
                         anything not in the fresh top-N, matching the
                         original notebook's behaviour)
    risk_free_rate      annual %, used to accrue returns on uninvested cash
    trim_band           optional (default 0). Overweight positions are only
                         trimmed back to equal weight when they exceed the
                         slot value by more than this fraction (e.g. 0.25 =
                         trim only above 125% of slot). Cuts churn on frequent
                         rebalances. 0 = original behaviour (trim any excess).

Daily mark-to-market: portfolio_df.attrs['daily'] holds a daily equity Series
(holdings frozen between rebalances, cash accruing at risk_free_rate) so
drawdown/volatility are comparable across rebalance frequencies.

Optional gold sleeve (static asset allocation overlay):
    gold_allocation      fraction of portfolio (0-1) permanently held in a
                         gold ETF, rebalanced back to target weight at every
                         rebalance date alongside the equity sleeve. Default 0
                         (no gold sleeve — fully backward compatible).
    gold_ticker          ticker string, informational only (the actual price
                         series is passed in via the `gold_prices` arg to
                         run_backtest(), not read from config).
"""

import pandas as pd
import numpy as np

from core.screener_engine import run_screen


# ── Rebalance dates ─────────────────────────────────────────────────────────
def get_rebalance_dates(start, end, price_index, rebalance_type='monthly'):
    """
    Return a DatetimeIndex of rebalance dates (first trading day of each
    month, or first trading day of each quarter) within [start, end].
    """
    in_range = price_index[(price_index >= start) & (price_index <= end)]

    if rebalance_type == 'quarterly':
        grouped = in_range.to_frame().groupby([in_range.year, in_range.month]).first()
        starts  = grouped[grouped.index.get_level_values(1).isin([1, 4, 7, 10])].values.flatten()
    elif rebalance_type in ('weekly', 'biweekly'):
        # First trading day of each ISO week; biweekly keeps every other one
        iso = in_range.isocalendar()
        starts = in_range.to_frame().groupby([iso.year.values, iso.week.values]).first().values.flatten()
        starts = np.sort(starts)
        if rebalance_type == 'biweekly':
            starts = starts[::2]
    else:
        starts = in_range.to_frame().groupby([in_range.year, in_range.month]).first().values.flatten()

    return pd.DatetimeIndex(starts)


def _ind_slice_up_to(ind, date):
    """Slice every indicator DataFrame to data up to and including `date` —
    prevents lookahead bias when screening at a historical rebalance date."""
    return {k: v.loc[:date] for k, v in ind.items()}


def _gold_price_on(gold_prices, date):
    """ffill lookup of gold price at/before `date`. Returns np.nan if no data."""
    if gold_prices is None or gold_prices.empty:
        return np.nan
    idx = gold_prices.index.get_indexer([date], method='ffill')[0]
    if idx == -1:
        return np.nan
    return gold_prices.iloc[idx]


# ── Main backtest loop ───────────────────────────────────────────────────────
def run_backtest(ind, config, rebalance_dates, initial_capital,
                 verbose=True, gold_prices=None):
    """
    Walk through `rebalance_dates`, applying core.screener_engine.run_screen
    at each date (no lookahead — only data up to that date is visible), and
    simulating a real portfolio with share counts, transaction costs, and
    configurable cash handling.

    ind: full-history indicator dict from core.indicators.compute_indicators,
         computed once over the entire backtest period
    config: same config dict used by the live screener, plus the backtest
            keys listed in the module docstring
    rebalance_dates: DatetimeIndex, output of get_rebalance_dates()
    initial_capital: starting portfolio value (in the market's currency)
    gold_prices: optional pd.Series of gold ETF close prices, indexed by
                 date, covering the backtest period. Required only if
                 config['gold_allocation'] > 0.

    Returns (portfolio_df, trades_df, snapshots_df):
        portfolio_df: DataFrame indexed by date, column 'value'
                      (plus 'equity_value', 'gold_value' when gold sleeve active)
        trades_df:    DataFrame of all BUY/SELL/SELL_CASH/SELL_CAP/TRIM/
                      GOLD_BUY/GOLD_SELL/GOLD_REBALANCE trades
        snapshots_df: DataFrame indexed by date with per-period detail
                      (stocks_screened, slots_used, cash_slots, in_cash,
                      cash_balance, top_picks, rejection counts)
    """
    portfolio_size       = config['portfolio_size']
    cost_buy             = config.get('cost_buy', 0.0)
    cost_sell            = config.get('cost_sell', 0.0)
    cash_mode            = config.get('cash_mode', 'partial')
    min_stocks_to_invest = config.get('min_stocks_to_invest', portfolio_size)
    # Optional selection hook (strategy-supplied). None → original behaviour,
    # unchanged. Signature: select_fn(ind_slice, screen_date, held, top_n,
    # hold_zone, all_passing, default_target) -> (target_list, exposure 0..1)
    select_fn            = config.get('select_fn', None)
    prev_exposure        = 1.0
    retention_rank       = config.get('retention_rank', 0)
    risk_free_rate       = config.get('risk_free_rate', 0.0)
    no_trim              = config.get('no_trim', False)   # if True, winners are never trimmed back to equal weight
    trim_band            = float(config.get('trim_band', 0.0) or 0.0)

    gold_allocation = float(config.get('gold_allocation', 0.0) or 0.0)
    gold_allocation = min(max(gold_allocation, 0.0), 1.0)  # clamp to [0, 1]
    gold_active = gold_allocation > 0.0 and gold_prices is not None and not gold_prices.empty

    if config.get('gold_allocation', 0.0) and not gold_active:
        if verbose:
            print(f"⚠ gold_allocation={config.get('gold_allocation')} requested but no gold price "
                  f"series available — running without gold sleeve.")

    daily_cash_return = (1 + risk_free_rate / 100) ** (1 / 252) - 1

    capital          = float(initial_capital)
    holdings         = {}   # ticker -> {'shares': int, 'cost_price': float}
    gold_shares      = 0.0  # fractional shares allowed for gold sleeve (ETF, smaller notional)
    prev_rebal_date  = None
    cash_periods     = 0

    portfolio_values, snapshots, trade_log = [], [], []
    daily_states = []   # (rebal_date, capital, {ticker: shares}, gold_shares) after each rebalance
    all_trading_days = ind['close'].index

    for i, rebal_date in enumerate(rebalance_dates):
        label = rebal_date.strftime('%d %b %Y')

        # Accrue cash return on uninvested capital since last rebalance
        if prev_rebal_date is not None and capital > 0:
            days = all_trading_days[(all_trading_days > prev_rebal_date) &
                                     (all_trading_days <= rebal_date)]
            capital *= (1 + daily_cash_return) ** len(days)

        # Value current holdings at today's prices
        idx = ind['close'].index.get_indexer([rebal_date], method='ffill')[0]
        price_row = ind['close'].iloc[idx]

        gold_price = _gold_price_on(gold_prices, rebal_date) if gold_active else np.nan
        gold_value = gold_shares * gold_price if (gold_active and pd.notna(gold_price)) else 0.0

        portfolio_value = capital + gold_value
        for ticker, pos in holdings.items():
            p = price_row.get(ticker, np.nan)
            if pd.notna(p):
                portfolio_value += pos['shares'] * p

        # Target gold sleeve value at this rebalance, and the equity-sleeve
        # budget the screener/sizing logic below should treat as "portfolio value"
        target_gold_value = portfolio_value * gold_allocation if gold_active else 0.0
        equity_budget      = portfolio_value - target_gold_value

        # Rebalance gold sleeve back to target weight (if active and price available)
        if gold_active and pd.notna(gold_price) and gold_price > 0:
            gold_diff_value = target_gold_value - gold_value
            if abs(gold_diff_value) > gold_price * 0.01:   # ignore dust-sized rebalances
                if gold_diff_value > 0:
                    # Buy more gold
                    buy_shares = (gold_diff_value * (1 - cost_buy)) / gold_price
                    cost = buy_shares * gold_price * (1 + cost_buy)
                    if cost <= capital:
                        capital -= cost
                        gold_shares += buy_shares
                        trade_log.append({'date': rebal_date, 'ticker': config.get('gold_ticker', 'GOLD'),
                                           'action': 'GOLD_BUY', 'price': gold_price, 'shares': round(buy_shares, 4)})
                else:
                    # Sell down gold
                    sell_shares = min(gold_shares, -gold_diff_value / gold_price)
                    if sell_shares > 0:
                        capital += sell_shares * gold_price * (1 - cost_sell)
                        gold_shares -= sell_shares
                        trade_log.append({'date': rebal_date, 'ticker': config.get('gold_ticker', 'GOLD'),
                                           'action': 'GOLD_SELL', 'price': gold_price, 'shares': round(sell_shares, 4)})

        # Screen using only data up to this date — no lookahead
        ind_slice = _ind_slice_up_to(ind, rebal_date)
        top_n, all_passing, hold_zone, rejections, screen_date = run_screen(ind_slice, config)
        n_passed = len(all_passing)
        hold_zone_set = set(hold_zone['ticker'].tolist()) if not hold_zone.empty else set()

        passing_tickers = set(all_passing['ticker']) if not all_passing.empty else set()
        rank_map = {r['ticker']: idx_ for idx_, r in all_passing.reset_index().iterrows()} \
            if not all_passing.empty else {}

        # ── CASH MODE: full_or_cash -> liquidate everything if too few pass ──
        if cash_mode == 'full_or_cash' and n_passed < min_stocks_to_invest:
            status = f'FULL CASH ({n_passed}/{min_stocks_to_invest})'
            for ticker in list(holdings.keys()):
                p = price_row.get(ticker, np.nan)
                if pd.notna(p):
                    capital += holdings[ticker]['shares'] * p * (1 - cost_sell)
                    trade_log.append({'date': rebal_date, 'ticker': ticker,
                                       'action': 'SELL_CASH', 'price': p,
                                       'shares': holdings[ticker]['shares']})
            holdings   = {}
            in_cash    = True
            slots_used = 0
            cash_periods += 1
            if verbose:
                print(f'{label} [{i+1}/{len(rebalance_dates)}] {status}')

        else:
            # ── Determine target tickers using hold-zone anti-whipsaw logic ──
            if retention_rank > 0:
                # Legacy mode: use retention_rank if explicitly set
                passing_tickers = set(all_passing['ticker']) if not all_passing.empty else set()
                rank_map = {r['ticker']: idx_ for idx_, r in all_passing.reset_index().iterrows()}                     if not all_passing.empty else {}
                retained = [t for t in holdings
                            if t in passing_tickers and rank_map.get(t, 999) <= retention_rank]
                slots_remaining = portfolio_size - len(retained)
                fill_candidates = top_n['ticker'].tolist() if not top_n.empty else []
                fill = [t for t in fill_candidates if t not in retained][:max(slots_remaining, 0)]
                target = retained + fill
            else:
                # Hold-zone mode: sell only if out of top 25, buy from top 15
                held_kept      = [t for t in holdings if t in hold_zone_set]
                buy_candidates = [t for t in (top_n['ticker'].tolist() if not top_n.empty else [])
                                  if t not in holdings]
                target = (held_kept + buy_candidates)[:portfolio_size]

            exposure = 1.0
            if select_fn is not None and retention_rank <= 0:
                target, exposure = select_fn(ind_slice, screen_date, list(holdings.keys()),
                                             top_n, hold_zone, all_passing, target)
                target = list(target)[:portfolio_size]
                exposure = min(max(float(exposure), 0.0), 1.0)

            slots_used = len(target)
            cash_slots = portfolio_size - slots_used
            in_cash    = False

            status = (f'{n_passed} passed -> {slots_used} stocks + {cash_slots} cash slots'
                      if cash_slots > 0 else f'{n_passed} passed -> {slots_used} selected')
            if verbose:
                gold_tag = f' | gold={target_gold_value/portfolio_value*100:.0f}%' if gold_active else ''
                print(f'{label} [{i+1}/{len(rebalance_dates)}] {status} | '
                      f'adv={rejections["adv"]:2d} vol={rejections["volatility"]:2d} '
                      f'rsi={rejections["rsi"]:2d} cmf={rejections.get("cmf", 0):2d} hz={len(hold_zone_set)}{gold_tag}')

            # Sell exits -- holdings no longer in target
            for ticker in [t for t in list(holdings.keys()) if t not in target]:
                p = price_row.get(ticker, np.nan)
                if pd.notna(p):
                    capital += holdings[ticker]['shares'] * p * (1 - cost_sell)
                    trade_log.append({'date': rebal_date, 'ticker': ticker,
                                       'action': 'SELL', 'price': p,
                                       'shares': holdings[ticker]['shares']})
                del holdings[ticker]

            # Equal allocation per slot; unfilled slots remain as cash.
            # value_per_slot is sized off the equity sleeve budget (post gold
            # carve-out) so the gold allocation isn't diluted by stock buys.
            value_per_slot = equity_budget * exposure / portfolio_size

            # Trim overweight existing positions back to value_per_slot
            # Skipped when config['no_trim'] = True — winners run freely until exit
            if not no_trim:
                for ticker in [t for t in target if t in holdings]:
                    p = price_row.get(ticker, np.nan)
                    if pd.isna(p):
                        continue
                    excess = holdings[ticker]['shares'] * p - value_per_slot
                    if excess > max(p, value_per_slot * trim_band):
                        trim = int(excess / p)
                        if trim > 0:
                            capital += trim * p * (1 - cost_sell)
                            holdings[ticker]['shares'] -= trim
                            trade_log.append({'date': rebal_date, 'ticker': ticker,
                                               'action': 'TRIM', 'price': p, 'shares': trim})

            # Top up held positions ONLY at the rebalance where exposure rises
            # back after a cut (selection hook). Never runs otherwise.
            topup_now = select_fn is not None and exposure > prev_exposure + 1e-9
            prev_exposure = exposure
            if topup_now:
                for ticker in [t for t in target if t in holdings]:
                    p = price_row.get(ticker, np.nan)
                    if pd.isna(p) or p <= 0:
                        continue
                    gap = value_per_slot - holdings[ticker]['shares'] * p
                    if gap > value_per_slot * 0.20:
                        add = int(gap * (1 - cost_buy) / p)
                        cost = add * p * (1 + cost_buy)
                        if add > 0 and cost <= capital:
                            capital -= cost
                            holdings[ticker]['shares'] += add
                            trade_log.append({'date': rebal_date, 'ticker': ticker,
                                               'action': 'TOPUP', 'price': p, 'shares': add})

            # Buy new entrants
            for ticker in [t for t in target if t not in holdings]:
                p = price_row.get(ticker, np.nan)
                if pd.isna(p):
                    continue
                alloc = value_per_slot * (1 - cost_buy)
                shares_to_buy = int(alloc / p)
                if shares_to_buy > 0:
                    cost = shares_to_buy * p * (1 + cost_buy)
                    if cost <= capital:
                        capital -= cost
                        holdings[ticker] = {'shares': shares_to_buy, 'cost_price': p}
                        trade_log.append({'date': rebal_date, 'ticker': ticker,
                                           'action': 'BUY', 'price': p,
                                           'shares': shares_to_buy})

        # Recompute gold value after any gold trades above (price unchanged within this date)
        gold_value_final = gold_shares * gold_price if (gold_active and pd.notna(gold_price)) else 0.0

        # Recompute equity sleeve value cleanly post-trades for reporting
        equity_only_value = sum(
            holdings[t]['shares'] * price_row.get(t, np.nan)
            for t in holdings if pd.notna(price_row.get(t, np.nan))
        )
        final_portfolio_value = capital + gold_value_final + equity_only_value

        row = {'date': rebal_date, 'value': final_portfolio_value}
        if gold_active:
            row['equity_value'] = equity_only_value
            row['gold_value']   = gold_value_final
        portfolio_values.append(row)

        snapshots.append({
            'date'           : rebal_date,
            'portfolio_value': final_portfolio_value,
            'stocks_screened': n_passed,
            'slots_used'     : slots_used,
            'cash_slots'     : portfolio_size - slots_used,
            'in_cash'        : in_cash,
            'cash_balance'   : capital,
            'gold_value'     : gold_value_final if gold_active else 0.0,
            'gold_pct'       : (gold_value_final / final_portfolio_value) if (gold_active and final_portfolio_value > 0) else 0.0,
            'top_picks'      : list(holdings.keys()),
            'rej_adv'        : rejections.get('adv', 0),
            'rej_vol'        : rejections.get('volatility', 0),
            'rej_rsi'        : rejections.get('rsi', 0),
            'rej_mcap'       : rejections.get('mcap', 0),
            'rej_cmf'        : rejections.get('cmf', 0),
        })
        prev_rebal_date = rebal_date
        daily_states.append((rebal_date, capital,
                             {t: h['shares'] for t, h in holdings.items()}, gold_shares))

    portfolio_df = pd.DataFrame(portfolio_values).set_index('date')
    portfolio_df.attrs['daily'] = _daily_equity(ind['close'], daily_states, daily_cash_return,
                                                gold_prices if gold_active else None)
    trades_df    = pd.DataFrame(trade_log)
    snapshots_df = pd.DataFrame(snapshots).set_index('date')

    if verbose:
        total = len(snapshots_df)
        full_cash = cash_periods
        partial   = int(((snapshots_df['cash_slots'] > 0) & (~snapshots_df['in_cash'])).sum())
        fully_inv = total - full_cash - partial
        gold_note = f' | gold sleeve {gold_allocation*100:.0f}%' if gold_active else ''
        print(f'\nBacktest complete: {total} periods | '
              f'fully invested {fully_inv} ({fully_inv/total*100:.0f}%) | '
              f'partial cash {partial} ({partial/total*100:.0f}%) | '
              f'full cash {full_cash} ({full_cash/total*100:.0f}%){gold_note}')

    return portfolio_df, trades_df, snapshots_df


def _daily_equity(close, states, daily_cash_return, gold_prices=None):
    """Mark the portfolio to market every trading day between rebalances.
    Holdings are frozen at their post-rebalance share counts; cash accrues
    at the risk-free rate. Prices are ffilled (suspended stocks hold value)."""
    if not states:
        return pd.Series(dtype=float)
    close_ff = close.ffill()
    days = close.index[(close.index >= states[0][0])]
    out = []
    for k, (d0, cash, shares, g_sh) in enumerate(states):
        if k + 1 < len(states):
            seg = days[(days >= d0) & (days < states[k + 1][0])]
        else:
            seg = days[days >= d0]
        if len(seg) == 0:
            continue
        tick = [t for t in shares if t in close.columns]
        px = close_ff.loc[seg, tick]
        eq = (px * pd.Series(shares)[tick]).sum(axis=1, min_count=0) if tick else pd.Series(0.0, index=seg)
        cash_path = cash * (1 + daily_cash_return) ** np.arange(len(seg))
        val = eq.values + cash_path
        if gold_prices is not None and g_sh:
            gp = gold_prices.reindex(seg, method='ffill').fillna(0.0).values
            val = val + g_sh * gp
        out.append(pd.Series(val, index=seg))
    return pd.concat(out) if out else pd.Series(dtype=float)


# ── Performance metrics ──────────────────────────────────────────────────────
def compute_performance_stats(portfolio_df, rebalance_type='monthly', risk_free_rate=0.0):
    """
    Compute CAGR, total return, annualised volatility, Sharpe, max drawdown,
    and win rate from a backtest's portfolio_df (output of run_backtest()).
    """
    values  = portfolio_df['value']
    returns = values.pct_change().dropna()

    n_years = (values.index[-1] - values.index[0]).days / 365.25
    total_return = values.iloc[-1] / values.iloc[0] - 1
    cagr = (values.iloc[-1] / values.iloc[0]) ** (1 / n_years) - 1 if n_years > 0 else np.nan

    periods_per_year = {'monthly': 12, 'quarterly': 4, 'weekly': 52, 'biweekly': 26}.get(rebalance_type, 12)
    ann_vol = returns.std() * np.sqrt(periods_per_year)
    sharpe  = (cagr - risk_free_rate / 100) / ann_vol if ann_vol > 0 else np.nan

    drawdown = (values - values.cummax()) / values.cummax()
    max_drawdown = drawdown.min()
    win_rate = (returns > 0).sum() / len(returns) if len(returns) > 0 else np.nan

    return {
        'cagr': cagr,
        'total_return': total_return,
        'ann_volatility': ann_vol,
        'sharpe': sharpe,
        'max_drawdown': max_drawdown,
        'win_rate': win_rate,
        'years': n_years,
    }
