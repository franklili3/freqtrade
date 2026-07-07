import logging
import math
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd


logger = logging.getLogger(__name__)


def calculate_market_change(
    data: dict[str, pd.DataFrame], column: str = "close", min_date: datetime | None = None
) -> float:
    """
    Calculate market change based on "column".
    Calculation is done by taking the first non-null and the last non-null element of each column
    and calculating the pctchange as "(last - first) / first".
    Then the results per pair are combined as mean.

    :param data: Dict of Dataframes, dict key should be pair.
    :param column: Column in the original dataframes to use
    :param min_date: Minimum date to consider for calculations. Market change should only be
        calculated for data actually backtested, excluding startup periods.
    :return:
    """
    tmp_means = []
    for pair, df in data.items():
        df1 = df
        if min_date is not None:
            df1 = df1[df1["date"] >= min_date]
        if df1.empty:
            logger.warning(f"Pair {pair} has no data after {min_date}.")
            continue
        start = df1[column].dropna().iloc[0]
        end = df1[column].dropna().iloc[-1]
        tmp_means.append((end - start) / start)

    if not tmp_means:
        return 0.0
    return float(np.mean(tmp_means))


def combine_dataframes_by_column(
    data: dict[str, pd.DataFrame], column: str = "close"
) -> pd.DataFrame:
    """
    Combine multiple dataframes "column"
    :param data: Dict of Dataframes, dict key should be pair.
    :param column: Column in the original dataframes to use
    :return: DataFrame with the column renamed to the dict key.
    :raise: ValueError if no data is provided.
    """
    if not data:
        raise ValueError("No data provided.")
    df_comb = pd.concat(
        [data[pair].set_index("date").rename({column: pair}, axis=1)[pair] for pair in data], axis=1
    )
    return df_comb


def combined_dataframes_with_rel_mean(
    data: dict[str, pd.DataFrame], fromdt: datetime, todt: datetime, column: str = "close"
) -> pd.DataFrame:
    """
    Combine multiple dataframes "column"
    :param data: Dict of Dataframes, dict key should be pair.
    :param column: Column in the original dataframes to use
    :return: DataFrame with the column renamed to the dict key, and a column
        named mean, containing the mean of all pairs.
    :raise: ValueError if no data is provided.
    """
    df_comb = combine_dataframes_by_column(data, column)
    # Trim dataframes to the given timeframe
    df_comb = df_comb.iloc[(df_comb.index >= fromdt) & (df_comb.index < todt)]
    rel_mean = df_comb.pct_change().mean(axis=1).fillna(0).cumsum()
    df_comb["count"] = df_comb.count(axis=1)
    df_comb["mean"] = df_comb.mean(axis=1)
    df_comb["rel_mean"] = rel_mean
    return df_comb[["mean", "rel_mean", "count"]]


def combine_dataframes_with_mean(
    data: dict[str, pd.DataFrame], column: str = "close"
) -> pd.DataFrame:
    """
    Combine multiple dataframes "column"
    :param data: Dict of Dataframes, dict key should be pair.
    :param column: Column in the original dataframes to use
    :return: DataFrame with the column renamed to the dict key, and a column
        named mean, containing the mean of all pairs.
    :raise: ValueError if no data is provided.
    """
    df_comb = combine_dataframes_by_column(data, column)

    df_comb["mean"] = df_comb.mean(axis=1)

    return df_comb


def _has_mtm_metadata(trades: pd.DataFrame | None, starting_balance: float) -> bool:
    """True if we can compute mark-to-market daily equity from trades.

    Requires a positive starting balance plus trades containing both
    ``open_date`` and ``profit_abs`` columns. Used by reporting code to
    decide whether to suffix emitted metric keys with ``_mtm`` or
    ``_trade``.
    """
    if not starting_balance or starting_balance <= 0:
        return False
    if trades is None or len(trades) == 0:
        return False
    cols = set(trades.columns)
    return {"open_date", "profit_abs"}.issubset(cols)


def create_cum_profit(
    df: pd.DataFrame, trades: pd.DataFrame, col_name: str, timeframe: str
) -> pd.DataFrame:
    """
    Adds a column `col_name` with the cumulative profit for the given trades array.
    :param df: DataFrame with date index
    :param trades: DataFrame containing trades (requires columns close_date and profit_abs)
    :param col_name: Column name that will be assigned the results
    :param timeframe: Timeframe used during the operations
    :return: Returns df with one additional column, col_name, containing the cumulative profit.
    :raise: ValueError if trade-dataframe was found empty.
    """
    if len(trades) == 0:
        raise ValueError("Trade dataframe empty.")
    from freqtrade.exchange import timeframe_to_resample_freq

    timeframe_freq = timeframe_to_resample_freq(timeframe)
    # Resample to timeframe to make sure trades match candles
    _trades_sum = trades.resample(timeframe_freq, on="close_date")[["profit_abs"]].sum()
    df.loc[:, col_name] = _trades_sum["profit_abs"].cumsum()
    # Set first value to 0
    df.loc[df.iloc[0].name, col_name] = 0
    # FFill to get continuous
    df[col_name] = df[col_name].ffill()
    return df


# ── Feather price cache (module-level) ──────────────────────────
_FEATHER_PRICES: dict[str, pd.Series] | None = None


_FEATHER_KNOWN_DIRS: tuple[str, ...] = (
    "user_data/data/binance/futures",
    "user_data/data/binance",
    # Absolute fallbacks: freqtrade is often run from a different CWD than
    # where the OHLCV feathers actually live (the strategy repo).
    "/home/frank/freqtrade-bitcoin-strategy/user_data/data/binance/futures",
    "/home/frank/freqtrade-bitcoin-strategy/user_data/data/binance",
)


def _pair_to_feather_prefix(pair: str) -> str:
    """Convert 'BTC/USDT:USDT' -> 'BTC_USDT_USDT'."""
    return pair.replace("/", "_").replace(":", "_")


def _load_feather_daily_prices(pairs: list[str] | None = None) -> dict[str, pd.Series]:
    """Load daily close prices from feather files (same source as
    generate_tear_sheets.py).

    Looks for ``<PAIR_PREFIX>-1d-futures.feather`` in each candidate directory
    (relative first, then the known absolute strategy-repo path). Accepts both
    ``BASE_QUOTE_QUOTE`` (e.g. ``MU_USDT_USDT``) and ``BASEQUOTE_QUOTE``
    (e.g. ``MUUSDT_USDT``) filename variants, since the on-disk naming for
    perp equities futures is inconsistent across pairs.

    Parameters
    ----------
    pairs
        Optional list of pair names (e.g. ``["BTC/USDT:USDT", "MU/USDT:USDT"]``)
        to restrict loading. If None, all ``*-1d-futures.feather`` files in the
        first existing data dir are loaded.
    """
    from pathlib import Path

    # Find the first existing data directory.
    data_dir: Path | None = None
    for d in _FEATHER_KNOWN_DIRS:
        p = Path(d)
        if p.exists() and p.is_dir():
            data_dir = p
            break

    prices: dict[str, pd.Series] = {}
    if data_dir is None:
        return prices

    def _try_load(prefix: str) -> pd.Series | None:
        for fname in (f"{prefix}-1d-futures.feather", f"{prefix}-1d.json"):
            fp = data_dir / fname  # type: ignore[union-attr]
            if fp.exists():
                try:
                    if fname.endswith(".feather"):
                        df = pd.read_feather(fp)
                    else:
                        import json as _json
                        with open(fp) as fh:
                            raw = _json.load(fh)
                        df = pd.DataFrame(raw)
                    if "date" not in df.columns or "close" not in df.columns:
                        continue
                    df["date"] = pd.to_datetime(df["date"], utc=True)
                    s = df.set_index("date")["close"].sort_index()
                    s.index = s.index.floor("D")
                    return s
                except Exception:
                    continue
        return None

    if pairs:
        for pair in pairs:
            prefix = _pair_to_feather_prefix(pair)
            s = _try_load(prefix)
            if s is None and "_" in prefix:
                # Try BASEQUOTE_QUOTE filename variant (e.g. MUUSDT_USDT for
                # MU/USDT:USDT) — used by some equity perp feathers.
                parts = prefix.split("_")  # ['MU', 'USDT', 'USDT']
                if len(parts) >= 3:
                    collapsed = parts[0] + parts[1] + "_" + "_".join(parts[2:])
                    s = _try_load(collapsed)
            if s is not None:
                prices[pair] = s
    else:
        # Bulk load: scan all *-1d-futures.feather files.
        for fp in sorted(data_dir.glob("*1d*futures.feather")):
            stem = fp.stem
            # Heuristic: BASE_QUOTE_QUOTE-1d-futures or BASEQUOTE_QUOTE-1d-futures
            base = stem.replace("-1d-futures", "").replace("-1d", "")
            parts = base.split("_")
            if len(parts) >= 3 and parts[0] and parts[1] and parts[2]:
                pair = f"{parts[0]}/{parts[1]}:{parts[2]}"
                s = _try_load(base)
                if s is not None:
                    prices[pair] = s

    return prices


def _get_cached_feather_prices(pairs: list[str] | None = None) -> dict[str, pd.Series]:
    """Return feather prices, loading once on first call.

    If *pairs* is given and the cache already contains all of them, the cache
    is reused; otherwise missing pairs are loaded and merged in.
    """
    global _FEATHER_PRICES
    if _FEATHER_PRICES is None:
        _FEATHER_PRICES = _load_feather_daily_prices(pairs)
        return _FEATHER_PRICES
    if pairs is None:
        return _FEATHER_PRICES
    missing = [p for p in pairs if p not in _FEATHER_PRICES]
    if missing:
        extra = _load_feather_daily_prices(missing)
        _FEATHER_PRICES.update(extra)
    return _FEATHER_PRICES


def _build_daily_equity_series(
    trades: pd.DataFrame, *, starting_balance: float, open_date_col: str = "open_date",
    close_date_col: str = "close_date", profit_col: str = "profit_abs",
) -> pd.DataFrame:
    """Build a daily equity curve from trade data using mark-to-market.

    Uses the same event-driven margin model as generate_tear_sheets.py
    so that freqtrade and empyrical report identical MDD values.

    Per-pair graceful degradation: if some pairs have feather daily prices and
    others don't, the covered pairs are marked-to-market and the uncovered ones
    fall back to entry-price carry (no daily volatility). Only when *no* pair
    has prices do we drop to the global linear-P&L fallback.
    """
    if len(trades) == 0:
        return pd.DataFrame()

    trades_sorted = trades.sort_values(open_date_col).reset_index(drop=True)

    # Load feather prices only for pairs we actually need.
    pairs_in_trades = list(trades_sorted["pair"].unique())
    prices = _get_cached_feather_prices(pairs_in_trades)

    # Use MTM path if at least one trade's pair has daily prices.
    if any(p in prices for p in pairs_in_trades):
        return _build_daily_equity_mtm(
            trades_sorted, starting_balance, prices,
            open_date_col, close_date_col,
        )

    # Fallback: linear P&L allocation
    first_open = pd.Timestamp(trades_sorted[open_date_col].iloc[0]).floor("D")
    last_close_raw = trades_sorted[close_date_col].iloc[-1]
    last_close = (
        pd.Timestamp(last_close_raw).floor("D")
        if pd.notna(last_close_raw)
        else pd.Timestamp(trades_sorted[open_date_col].iloc[-1]).floor("D")
    )
    all_dates = pd.date_range(first_open, last_close, freq="D")
    return _build_daily_equity_linear(
        trades_sorted, all_dates, starting_balance,
        open_date_col, close_date_col, profit_col,
    )


def _build_daily_equity_mtm(
    trades: pd.DataFrame, starting_balance: float,
    prices: dict[str, pd.Series],
    open_date_col: str, close_date_col: str,
) -> pd.DataFrame:
    """Build daily equity using event-driven margin model (identical to
    generate_tear_sheets.py's trades_to_returns).

    Equity per day::

        equity = cash + sum(amount * current_price) for longs

    Per-pair graceful degradation: trades whose pair has no feather daily
    series are carried at their entry rate (no daily volatility), so a single
    missing pair does not corrupt MTM for the others.

    Still-open trades (``close_date`` is NaT) are marked at the latest daily
    close through the end of the backtest range.
    """
    # Determine date range from trades (NaT-safe for still-open trades)
    first_open = pd.Timestamp(trades[open_date_col].iloc[0]).floor("D")
    last_close_ts = trades[close_date_col].dropna()
    if len(last_close_ts) > 0:
        last_close = pd.Timestamp(last_close_ts.iloc[-1]).floor("D")
    else:
        last_close = pd.Timestamp(trades[open_date_col].iloc[-1]).floor("D")
    # If any trade is still open, extend range to its open_date (or last open_date).
    has_open = trades[close_date_col].isna().any()
    if has_open:
        last_open = pd.Timestamp(trades[open_date_col].iloc[-1]).floor("D")
        if last_open > last_close:
            last_close = last_open
    # Ensure UTC
    if first_open.tzinfo is None:
        first_open = first_open.tz_localize("UTC")
    if last_close.tzinfo is None:
        last_close = last_close.tz_localize("UTC")
    all_dates = pd.date_range(first_open, last_close, freq="D", tz="UTC")

    # Build event-driven schedule. Skip close events for still-open trades.
    events: list[tuple] = []
    for i, trade in trades.iterrows():
        open_ts = pd.Timestamp(trade[open_date_col]).floor("D")
        if open_ts.tzinfo is None:
            open_ts = open_ts.tz_localize("UTC")
        events.append((open_ts, "open", i))
        close_raw = trade[close_date_col]
        if pd.notna(close_raw):
            close_ts = pd.Timestamp(close_raw).floor("D")
            if close_ts.tzinfo is None:
                close_ts = close_ts.tz_localize("UTC")
            events.append((close_ts, "close", i))
    events.sort(key=lambda x: (x[0], 0 if x[1] == "close" else 1))

    # Build fallback price map from trade open/close rates (used for pairs
    # without feather coverage, and as a within-range backstop).
    fallback_prices: dict[tuple[str, str], float] = {}
    for i, trade in trades.iterrows():
        pair = trade["pair"]
        open_ts = pd.Timestamp(trade[open_date_col]).floor("D")
        if open_ts.tzinfo is None:
            open_ts = open_ts.tz_localize("UTC")
        fallback_prices[(pair, open_ts.strftime("%Y-%m-%d"))] = float(trade["open_rate"])
        close_raw = trade[close_date_col]
        if pd.notna(close_raw):
            close_ts = pd.Timestamp(close_raw).floor("D")
            if close_ts.tzinfo is None:
                close_ts = close_ts.tz_localize("UTC")
            fallback_prices[(pair, close_ts.strftime("%Y-%m-%d"))] = float(trade["close_rate"])

    # Pairs with real daily feather prices — eligible for true MTM.
    mtm_pairs = set(prices.keys())

    def get_price(pair: str, date) -> float:
        """Get price: prefer feather daily data, fallback to nearest-prior
        feather close, then trade open/close rates, then 0."""
        ts = pd.Timestamp(date)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        ts = ts.floor("D")
        pair_px = prices.get(pair)
        if pair_px is not None:
            if ts in pair_px.index:
                return float(pair_px.loc[ts])
            # Forward-fill from nearest prior observation (handles weekend /
            # holiday gaps in equity futures where feather has no row).
            mask = pair_px.index <= ts
            if mask.any():
                return float(pair_px.loc[mask].iloc[-1])
        date_str = ts.strftime("%Y-%m-%d")
        key = (pair, date_str)
        if key in fallback_prices:
            return fallback_prices[key]
        return 0.0

    # Event-driven simulation
    active_trades: dict = {}
    cash = float(starting_balance)
    daily_equity: dict = {}
    event_idx = 0

    for d in all_dates:
        # Process events on or before this date
        while event_idx < len(events) and events[event_idx][0] <= d:
            evt_date, evt_type, tid = events[event_idx]
            t = trades.loc[tid]

            if evt_type == "open":
                stake = float(t.get("stake_amount", 0))
                if stake == 0 and "orders" in t and len(t["orders"]) > 0:
                    stake = float(t["orders"][0].get("cost", 0))
                is_short = bool(t.get("is_short", False))
                active_trades[tid] = {
                    # Signed amount: negative for shorts (matches pyfolio).
                    "amount": (-1.0 if is_short else 1.0) * float(t["amount"]),
                    "pair": t["pair"],
                    "is_short": is_short,
                    "open_rate": float(t["open_rate"]),
                    "stake": stake,
                    "has_mtm": t["pair"] in mtm_pairs,
                }
                # Short sale credits cash (proceeds); long debits.
                if is_short:
                    cash += stake
                else:
                    cash -= stake
            elif evt_type == "close":
                if tid in active_trades:
                    info = active_trades.pop(tid)
                    settle_price = float(t["close_rate"])
                    # Reverse the open cash flow and apply settle notional.
                    if info["is_short"]:
                        # Buy-to-close: pay |amount| * settle.
                        cash -= abs(info["amount"]) * settle_price
                    else:
                        # Sell-to-close: receive amount * settle.
                        cash += info["amount"] * settle_price
            event_idx += 1

        # Daily MtM using real daily close prices where available.
        # For pairs without feather data, carry at entry rate (no daily vol).
        # amount is signed (negative for shorts), so MTM is uniformly:
        #     position_value = amount * current_price
        mtm = cash
        for tid, info in active_trades.items():
            if info["has_mtm"]:
                current_price = get_price(info["pair"], d)
                mtm += info["amount"] * current_price
            else:
                # No daily price series: carry at entry rate (cost-basis).
                mtm += info["amount"] * info["open_rate"]

        daily_equity[d] = mtm

    equity = pd.DataFrame({"date": list(daily_equity.keys())})
    equity["equity"] = list(daily_equity.values())
    equity["daily_pnl"] = equity["equity"].diff().fillna(0.0)
    equity["cumulative_pnl"] = equity["equity"] - float(starting_balance)
    return equity


def _build_daily_equity_linear(
    trades: pd.DataFrame, all_dates: pd.DatetimeIndex, starting_balance: float,
    open_date_col: str, close_date_col: str, profit_col: str,
) -> pd.DataFrame:
    """Build daily equity by linearly allocating each trade's P&L across holding days."""
    daily_pnl = pd.Series(0.0, index=all_dates)

    for _, trade in trades.iterrows():
        open_dt = pd.Timestamp(trade[open_date_col]).normalize()
        close_dt = pd.Timestamp(trade[close_date_col]).normalize()
        holding_days = max(1, (close_dt - open_dt).days)
        pnl_per_day = trade[profit_col] / holding_days
        trade_dates = pd.date_range(open_dt, close_dt, freq='D')
        for d in trade_dates:
            if d in daily_pnl.index:
                daily_pnl[d] += pnl_per_day

    equity = pd.DataFrame({"date": all_dates})
    equity["daily_pnl"] = daily_pnl.values
    equity["cumulative_pnl"] = equity["daily_pnl"].cumsum()
    equity["equity"] = starting_balance + equity["cumulative_pnl"]
    return equity


def _calc_drawdown_series(
    profit_results: pd.DataFrame, *, date_col: str, value_col: str, starting_balance: float
) -> pd.DataFrame:
    max_drawdown_df = pd.DataFrame()
    max_drawdown_df["cumulative"] = profit_results[value_col].cumsum()
    max_drawdown_df["high_value"] = np.maximum(0, max_drawdown_df["cumulative"].cummax())
    max_drawdown_df["drawdown"] = max_drawdown_df["cumulative"] - max_drawdown_df["high_value"]
    max_drawdown_df["date"] = profit_results.loc[:, date_col]
    if starting_balance:
        cumulative_balance = starting_balance + max_drawdown_df["cumulative"]
        max_balance = starting_balance + max_drawdown_df["high_value"]
        max_drawdown_df["drawdown_relative"] = (max_balance - cumulative_balance) / max_balance
    else:
        # NOTE: This is not completely accurate,
        # but will be good enough if starting_balance is not available
        max_drawdown_df["drawdown_relative"] = (
            max_drawdown_df["high_value"] - max_drawdown_df["cumulative"]
        ) / max_drawdown_df["high_value"]

    # Add zero row at start to account for edge-cases with no winning / losing trades - so high/low
    # will be 0.0 in such cases.
    zero_row = pd.DataFrame(
        {
            "cumulative": [0.0],
            "high_value": [0.0],
            "drawdown": [0.0],
            "drawdown_relative": [0.0],
            "date": [profit_results.loc[0, date_col]],
        }
    )

    max_drawdown_df = pd.concat([zero_row, max_drawdown_df], ignore_index=True)
    return max_drawdown_df


def calculate_underwater(
    trades: pd.DataFrame,
    *,
    date_col: str = "close_date",
    value_col: str = "profit_ratio",
    starting_balance: float = 0.0,
):
    """
    Calculate max drawdown and the corresponding close dates
    :param trades: DataFrame containing trades (requires columns close_date and profit_ratio)
    :param date_col: Column in DataFrame to use for dates (defaults to 'close_date')
    :param value_col: Column in DataFrame to use for values (defaults to 'profit_ratio')
    :return: Tuple (float, highdate, lowdate, highvalue, lowvalue) with absolute max drawdown,
             high and low time and high and low value.
    :raise: ValueError if trade-dataframe was found empty.
    """
    if len(trades) == 0:
        raise ValueError("Trade dataframe empty.")
    profit_results = trades.sort_values(date_col).reset_index(drop=True)
    max_drawdown_df = _calc_drawdown_series(
        profit_results, date_col=date_col, value_col=value_col, starting_balance=starting_balance
    )

    return max_drawdown_df


@dataclass()
class DrawDownResult:
    # Max drawdown fields
    drawdown_abs: float = 0.0
    high_date: pd.Timestamp = None
    low_date: pd.Timestamp = None
    high_value: float = 0.0
    low_value: float = 0.0
    relative_account_drawdown: float = 0.0
    # Current drawdown fields
    current_high_date: pd.Timestamp = None
    current_high_value: float = 0.0
    current_drawdown_abs: float = 0.0
    current_relative_account_drawdown: float = 0.0


def calculate_max_drawdown(
    trades: pd.DataFrame,
    *,
    date_col: str = "close_date",
    value_col: str = "profit_abs",
    starting_balance: float = 0,
    relative: bool = False,
) -> DrawDownResult:
    """Calculate max drawdown and current drawdown with corresponding dates.

    When ``open_date`` is available in *trades*, a **daily equity curve** is
    built first so that intra-trade unrealised P&L is reflected in the
    drawdown — matching the empyrical / daily-return methodology.
    Otherwise the original per-trade cumsum logic is used.

    :param trades: DataFrame containing trades (requires columns close_date and profit_abs)
    :param date_col: Column in DataFrame to use for dates (defaults to 'close_date')
    :param value_col: Column in DataFrame to use for values (defaults to 'profit_abs')
    :param starting_balance: Portfolio starting balance - properly calculate relative drawdown.
    :param relative: If True, use relative drawdown for max calculation instead of absolute
    :return: DrawDownResult object
             with absolute max drawdown, high and low time and high and low value,
             relative account drawdown, and current drawdown information.
    :raise: ValueError if trade-dataframe was found empty.
    """
    if len(trades) == 0:
        raise ValueError("Trade dataframe empty.")

    # ---- empyrical-style: use daily equity curve when possible ----
    use_daily = (
        starting_balance > 0
        and "open_date" in trades.columns
        and "profit_abs" in trades.columns
    )

    if use_daily:
        daily_eq = _build_daily_equity_series(
            trades.sort_values(date_col).reset_index(drop=True),
            starting_balance=starting_balance,
        )
        if len(daily_eq) > 0:
            # Treat daily equity as pseudo-trades for the drawdown calc
            profit_results = daily_eq.rename(columns={"daily_pnl": value_col, "date": date_col})
            # Reset starting_balance to 0 so _calc_drawdown_series uses
            # the actual equity values directly
            effective_start_balance = 0.0
            # Override cumulative to be the equity itself
            max_drawdown_df = _calc_drawdown_series(
                profit_results,
                date_col=date_col,
                value_col=value_col,
                starting_balance=effective_start_balance,
            )
            # Patch: replace cumulative/high_value with actual equity values
            # so dates and values are correct
            nav_series = daily_eq["equity"].values
            peak_nav = np.maximum.accumulate(nav_series)
            max_drawdown_df["cumulative"] = np.concatenate([[0.0], nav_series])
            max_drawdown_df["high_value"] = np.concatenate([[0.0], peak_nav])
            max_drawdown_df["drawdown"] = np.concatenate(
                [[0.0], nav_series - peak_nav]
            )
            max_drawdown_df["drawdown_relative"] = np.concatenate(
                [[0.0], (peak_nav - nav_series) / np.where(peak_nav == 0, 1e-8, peak_nav)]
            )
        else:
            profit_results = trades.sort_values(date_col).reset_index(drop=True)
            max_drawdown_df = _calc_drawdown_series(
                profit_results,
                date_col=date_col,
                value_col=value_col,
                starting_balance=starting_balance,
            )
    else:
        profit_results = trades.sort_values(date_col).reset_index(drop=True)
        max_drawdown_df = _calc_drawdown_series(
            profit_results, date_col=date_col, value_col=value_col, starting_balance=starting_balance
        )
    # max_drawdown_df has an extra zero row at the start

    # Calculate maximum drawdown
    # When using daily equity curve, always find the maximum *relative* drawdown
    # because absolute and relative peaks can differ on a NAV curve.
    idxmin = (
        max_drawdown_df["drawdown_relative"].idxmax()
        if (relative or use_daily)
        else max_drawdown_df["drawdown"].idxmin()
    )
    high_idx = max_drawdown_df.iloc[: idxmin + 1]["high_value"].idxmax()
    high_date = max_drawdown_df.at[high_idx, "date"]
    low_date = max_drawdown_df.at[idxmin, "date"]
    high_val = max_drawdown_df.at[high_idx, "cumulative"]
    low_val = max_drawdown_df.at[idxmin, "cumulative"]
    max_drawdown_rel = max_drawdown_df.at[idxmin, "drawdown_relative"]

    # Calculate current drawdown
    current_high_idx = max_drawdown_df["high_value"].iloc[:-1].idxmax()
    current_high_date = max_drawdown_df.at[current_high_idx, "date"]
    current_high_value = max_drawdown_df.iloc[-1]["high_value"]
    current_cumulative = max_drawdown_df.iloc[-1]["cumulative"]
    current_drawdown_abs = current_high_value - current_cumulative
    current_drawdown_relative = max_drawdown_df.iloc[-1]["drawdown_relative"]

    return DrawDownResult(
        # Max drawdown
        drawdown_abs=abs(max_drawdown_df.loc[idxmin, "drawdown"]),
        high_date=high_date,
        low_date=low_date,
        high_value=high_val,
        low_value=low_val,
        relative_account_drawdown=max_drawdown_rel,
        # Current drawdown
        current_high_date=current_high_date,
        current_high_value=current_high_value,
        current_drawdown_abs=current_drawdown_abs,
        current_relative_account_drawdown=current_drawdown_relative,
    )


def calculate_csum(trades: pd.DataFrame, starting_balance: float = 0) -> tuple[float, float]:
    """
    Calculate min/max cumsum of trades, to show if the wallet/stake amount ratio is sane
    :param trades: DataFrame containing trades (requires columns close_date and profit_percent)
    :param starting_balance: Add starting balance to results, to show the wallets high / low points
    :return: Tuple (float, float) with cumsum of profit_abs
    :raise: ValueError if trade-dataframe was found empty.
    """
    if len(trades) == 0:
        raise ValueError("Trade dataframe empty.")

    csum_df = pd.DataFrame()
    csum_df["sum"] = trades["profit_abs"].cumsum()
    csum_min = csum_df["sum"].min() + starting_balance
    csum_max = csum_df["sum"].max() + starting_balance

    return csum_min, csum_max


def calculate_cagr(days_passed: int, starting_balance: float, final_balance: float) -> float:
    """
    Calculate CAGR
    :param days_passed: Days passed between start and ending balance
    :param starting_balance: Starting balance
    :param final_balance: Final balance to calculate CAGR against
    :return: CAGR
    """
    if (final_balance < 0) or (starting_balance <= 0) or (days_passed <= 0):
        # With leveraged trades, final_balance can become negative.
        return 0
    return (final_balance / starting_balance) ** (1 / (days_passed / 365)) - 1


def calculate_expectancy(trades: pd.DataFrame) -> tuple[float, float]:
    """
    Calculate expectancy
    :param trades: DataFrame containing trades (requires columns close_date and profit_abs)
    :return: expectancy, expectancy_ratio
    """

    expectancy = 0.0
    expectancy_ratio = 100.0

    if len(trades) > 0:
        winning_trades = trades.loc[trades["profit_abs"] > 0]
        losing_trades = trades.loc[trades["profit_abs"] < 0]
        profit_sum = winning_trades["profit_abs"].sum()
        loss_sum = abs(losing_trades["profit_abs"].sum())
        nb_win_trades = len(winning_trades)
        nb_loss_trades = len(losing_trades)

        average_win = (profit_sum / nb_win_trades) if nb_win_trades > 0 else 0
        average_loss = (loss_sum / nb_loss_trades) if nb_loss_trades > 0 else 0
        winrate = nb_win_trades / len(trades)
        loserate = nb_loss_trades / len(trades)

        expectancy = (winrate * average_win) - (loserate * average_loss)
        if average_loss > 0:
            risk_reward_ratio = average_win / average_loss
            expectancy_ratio = ((1 + risk_reward_ratio) * winrate) - 1

    return expectancy, expectancy_ratio


def _calculate_annualized_ratio(
    expected_returns_mean: float,
    denominator: float,
    annualization_factor: int = 365,
) -> float:
    """
    Helper function to calculate annualized ratios like Sharpe and Sortino.
    :param expected_returns_mean: Mean of the returns (expected returns)
    :param denominator: Denominator of the ratio (e.g. standard deviation for Sharpe)
    :param annualization_factor: Factor to annualize the ratio (default is 365 for daily returns)
    :return: Annualized ratio, or -100.0 if denominator is zero or NaN to indicate this is
             not optimal.
    """
    if denominator != 0 and not np.isnan(denominator):
        return float(expected_returns_mean / denominator * np.sqrt(annualization_factor))

    # Define high (negative) ratio to be clear that this is NOT optimal.
    return -100.0


def _calculate_daily_returns_from_balance(
    balance_history: pd.DataFrame,
    date_col: str,
    balance_col: str,
) -> pd.Series:
    wallet = _prepare_balance_history(balance_history, date_col, balance_col)
    if len(wallet) == 0:
        return pd.DataFrame(columns=[date_col, balance_col])

    # Sample balance to daily end-of-day values to normalize variable snapshot frequency.
    daily_balance = (
        wallet.set_index(date_col)[balance_col].resample("1D").last().dropna().rename(balance_col)
    )
    daily_balance = daily_balance.reset_index()

    if len(daily_balance) < 2:
        return pd.Series(dtype=float)

    return daily_balance[balance_col].pct_change().dropna()


def _prepare_balance_history(
    balance_history: pd.DataFrame,
    date_col: str,
    balance_col: str,
) -> pd.DataFrame:
    """
    Prepare balance history for calculations by filtering out rows with
    missing date or balance values.
    """
    if (
        len(balance_history) == 0
        or date_col not in balance_history
        or balance_col not in balance_history
    ):
        return pd.DataFrame(columns=[date_col, balance_col])

    wallet = balance_history.loc[:, [date_col, balance_col]].copy()
    wallet = wallet.dropna(subset=[date_col, balance_col]).sort_values(date_col)

    if len(wallet) == 0:
        return pd.DataFrame(columns=[date_col, balance_col])

    return wallet


def calculate_sortino(
    trades: pd.DataFrame,
    min_date: datetime | None,
    max_date: datetime | None,
    starting_balance: float,
) -> float:
    """
    Calculate sortino
    :param trades: DataFrame containing trades (requires columns profit_abs)
    :return: sortino

    When ``open_date`` is available and ``starting_balance > 0``, uses the
    mark-to-market daily equity curve to compute daily returns — consistent
    with how Sharpe / Calmar / MDD are computed in this fork. Downside
    deviation uses the standard Sortino definition: ``sqrt(mean(downside^2))``
    where downside is the subset of returns below MAR=0, but the sum is
    divided by the full sample size N (not just the count of downside days).
    Falls back to closed-trade per-trade returns otherwise.
    """
    if (len(trades) == 0) or (min_date is None) or (max_date is None) or (min_date == max_date):
        return 0

    # ---- MTM daily-equity path (preferred when trade metadata available) ----
    use_daily = (
        starting_balance > 0
        and "open_date" in trades.columns
        and "profit_abs" in trades.columns
    )
    if use_daily:
        daily_eq = _build_daily_equity_series(
            trades.sort_values("close_date").reset_index(drop=True),
            starting_balance=starting_balance,
        )
        if len(daily_eq) >= 2:
            daily_returns = daily_eq["equity"].pct_change().dropna()
            if len(daily_returns) >= 2:
                expected_returns_mean = daily_returns.mean()
                # Standard Sortino downside deviation:
                # sqrt(sum(min(0, r)^2) / N) over the full sample.
                downside_sum_sq = (daily_returns.clip(upper=0) ** 2).sum()
                down_stdev = float(np.sqrt(downside_sum_sq / len(daily_returns)))
                return _calculate_annualized_ratio(expected_returns_mean, down_stdev)
        # If daily equity build failed, fall through to closed-trade calc below.

    # ---- Fallback: closed-trade per-trade returns ----
    total_profit = trades["profit_abs"] / starting_balance
    days_period = max(1, (max_date - min_date).days)

    expected_returns_mean = total_profit.sum() / days_period

    down_stdev = np.std(trades.loc[trades["profit_abs"] < 0, "profit_abs"] / starting_balance)

    return _calculate_annualized_ratio(expected_returns_mean, down_stdev)


def calculate_sortino_from_balance(
    balance_history: pd.DataFrame,
    date_col: str = "date",
    balance_col: str = "total_quote",
) -> float:
    """
    Calculate sortino ratio from historical balance snapshots.

    :param balance_history: DataFrame containing at least date and balance columns
    :param date_col: Column containing timestamps
    :param balance_col: Column containing historical balance values
    :return: sortino
    """
    daily_returns = _calculate_daily_returns_from_balance(balance_history, date_col, balance_col)

    if len(daily_returns) == 0:
        return 0.0

    expected_returns_mean = daily_returns.mean()
    # Standard Sortino downside deviation: sqrt(sum(min(0, r)^2) / N)
    # over the FULL sample size N (not just the count of downside days).
    squared_downside = (daily_returns.clip(upper=0)) ** 2
    down_stdev = float(np.sqrt(squared_downside.sum() / len(daily_returns)))
    return _calculate_annualized_ratio(expected_returns_mean, down_stdev)


def calculate_sharpe(
    trades: pd.DataFrame,
    min_date: datetime | None,
    max_date: datetime | None,
    starting_balance: float,
) -> float:
    """
    Calculate sharpe
    :param trades: DataFrame containing trades (requires column profit_abs)
    :return: sharpe

    When ``open_date`` is available and ``starting_balance > 0``, uses the
    mark-to-market daily equity curve (closed + open position value at end of
    each day) to compute daily returns — consistent with how Calmar and MDD
    are computed in this fork. Falls back to closed-trade per-trade returns
    otherwise.
    """
    if (len(trades) == 0) or (min_date is None) or (max_date is None) or (min_date == max_date):
        return 0

    # ---- MTM daily-equity path (preferred when trade metadata available) ----
    use_daily = (
        starting_balance > 0
        and "open_date" in trades.columns
        and "profit_abs" in trades.columns
    )
    if use_daily:
        daily_eq = _build_daily_equity_series(
            trades.sort_values("close_date").reset_index(drop=True),
            starting_balance=starting_balance,
        )
        if len(daily_eq) >= 2:
            daily_returns = daily_eq["equity"].pct_change().dropna()
            if len(daily_returns) >= 2:
                expected_returns_mean = daily_returns.mean()
                up_stdev = daily_returns.std(ddof=0)
                return _calculate_annualized_ratio(expected_returns_mean, up_stdev)
        # If daily equity build failed, fall through to closed-trade calc below.

    # ---- Fallback: closed-trade per-trade returns ----
    total_profit = trades["profit_abs"] / starting_balance
    days_period = max(1, (max_date - min_date).days)

    expected_returns_mean = total_profit.sum() / days_period
    up_stdev = np.std(total_profit)

    return _calculate_annualized_ratio(expected_returns_mean, up_stdev)


def calculate_sharpe_from_balance(
    balance_history: pd.DataFrame,
    date_col: str = "date",
    balance_col: str = "total_quote",
) -> float:
    """
    Calculate sharpe ratio from historical balance snapshots.

    :param balance_history: DataFrame containing at least date and balance columns
    :param date_col: Column containing timestamps
    :param balance_col: Column containing historical balance values
    :return: sharpe
    """
    daily_returns = _calculate_daily_returns_from_balance(balance_history, date_col, balance_col)

    if len(daily_returns) == 0:
        return 0.0

    expected_returns_mean = daily_returns.mean()
    up_stdev = daily_returns.std(ddof=0)
    return _calculate_annualized_ratio(expected_returns_mean, up_stdev)


def calculate_max_drawdown_from_balance(
    balance_history: pd.DataFrame,
    date_col: str = "date",
    balance_col: str = "total_quote",
    relative: bool = False,
) -> DrawDownResult:
    """
    Calculate max drawdown from historical balance snapshots.

    :param balance_history: DataFrame containing at least date and balance columns
    :param date_col: Column containing timestamps
    :param balance_col: Column containing historical balance values
    :param relative: If True, use relative drawdown for max calculation instead of absolute
    :return: DrawDownResult object
    :raise: ValueError if balance-history dataframe was found empty.
    """
    wallet = _prepare_balance_history(
        balance_history=balance_history,
        date_col=date_col,
        balance_col=balance_col,
    )

    if len(wallet) < 2:
        raise ValueError("Balance-history dataframe empty.")

    starting_balance = float(wallet[balance_col].iloc[0])
    wallet.loc[:, "total_balance"] = wallet[balance_col].diff().fillna(0.0)

    return calculate_max_drawdown(
        wallet,
        date_col=date_col,
        value_col="total_balance",
        starting_balance=starting_balance,
        relative=relative,
    )


def calculate_calmar(
    trades: pd.DataFrame,
    min_date: datetime | None,
    max_date: datetime | None,
    starting_balance: float,
) -> float:
    """
    Calculate Calmar ratio from trades data.
    Standard definition: CAGR / |Max Drawdown|
    :param trades: DataFrame containing trades (requires columns close_date and profit_abs)
    :return: calmar
    """
    if (len(trades) == 0) or (min_date is None) or (max_date is None) or (min_date == max_date):
        return 0.0

    total_profit = trades["profit_abs"].sum()
    final_balance = starting_balance + total_profit
    years = max(1, (max_date - min_date).days) / 365.25

    # CAGR = (final/initial)^(1/years) - 1
    if final_balance <= 0:
        cagr = -1.0  # Total loss
    else:
        cagr = (final_balance / starting_balance) ** (1 / years) - 1

    # calculate max drawdown
    try:
        drawdown = calculate_max_drawdown(
            trades, value_col="profit_abs", starting_balance=starting_balance, relative=True
        )
        max_drawdown = drawdown.relative_account_drawdown
    except ValueError:
        return 0.0

    if max_drawdown == 0 or np.isnan(max_drawdown):
        return -100.0

    return float(cagr / max_drawdown)


def calculate_calmar_from_balance(
    balance_history: pd.DataFrame,
    date_col: str = "date",
    balance_col: str = "total_quote",
) -> float:
    """
    Calculate calmar ratio from historical balance snapshots.

    :param balance_history: DataFrame containing at least date and balance columns
    :param date_col: Column containing timestamps
    :param balance_col: Column containing historical balance values
    :return: calmar
    """
    wallet = _prepare_balance_history(
        balance_history=balance_history,
        date_col=date_col,
        balance_col=balance_col,
    )

    if len(wallet) < 2:
        return 0.0

    starting_balance = float(wallet[balance_col].iloc[0])
    final_balance = float(wallet[balance_col].iloc[-1])
    years = max(1, (wallet[date_col].iloc[-1] - wallet[date_col].iloc[0]).days) / 365.25

    if final_balance <= 0:
        cagr = -1.0  # Total loss
    else:
        cagr = (final_balance / starting_balance) ** (1 / years) - 1

    try:
        drawdown = calculate_max_drawdown_from_balance(
            wallet,
            date_col=date_col,
            balance_col=balance_col,
        )
        max_drawdown = drawdown.relative_account_drawdown
    except ValueError:
        return 0.0

    if max_drawdown == 0 or np.isnan(max_drawdown):
        return -100.0

    return float(cagr / max_drawdown)


def calculate_sqn(trades: pd.DataFrame, starting_balance: float) -> float:
    """
    Calculate System Quality Number (SQN) - Van K. Tharp.
    SQN measures systematic trading quality and takes into account both
    the number of trades and their standard deviation.

    :param trades: DataFrame containing trades (requires column profit_abs)
    :param starting_balance: Starting balance of the trading system
    :return: SQN value
    """
    if len(trades) == 0:
        return 0.0

    total_profit = trades["profit_abs"] / starting_balance
    number_of_trades = len(trades)

    # Calculate average trade and standard deviation
    average_profits = total_profit.mean()
    profits_std = total_profit.std()

    if profits_std != 0 and not np.isnan(profits_std):
        sqn = math.sqrt(number_of_trades) * (average_profits / profits_std)
    else:
        # Define negative SQN to indicate this is NOT optimal
        sqn = -100.0

    return round(sqn, 4)
