"""
Multi-Stock Range Trading Strategy
===================================
Enhances the single-stock range strategy to:
  1. Download & preprocess N tickers
  2. At each "re-entry" point, score every stock on range-trading quality
     and pick the best candidate
  3. Hold one position at a time; on exit, repeat the selection process
  4. Return per-stock DataFrames that are compatible with the original plot_backtest()

Usage
-----
    results = run_multi_stock_backtest(TICKERS, "2018-01-01", "2026-03-01")

    # Plot the equity curve for the whole portfolio
    plot_portfolio_equity(results["portfolio"])

    # Re-use the original plot_backtest on any individual stock's slice
    ticker_df = results["stock_data"]["INTC"]
    plot_backtest(ticker_df, "20_day_SMA", "20_day_STD")
"""

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# ── 0.  Constants you can tweak ──────────────────────────────────────────────
MA_COL          = "20_day_SMA"
STD_COL         = "20_day_STD"
R2_WINDOW       = 20
R2_THRESHOLD    = 0.4          # below → range-bound
K_BUY           = 1.0          # entry: price < SMA - k_buy * std
K_SELL          = 0.75       # exit : price > SMA + k_sell * std
STOP_LOSS_SPREAD= 0.5         # stop : price < SMA - (k_buy + spread) * std
RISK_FREE_RATE  = 0.04

TICKERS = [
    "MSFT", "AAPL", "AMZN", "GOOG", "META","INTC", "AVGO", "CSCO", "ADBE", "NFLX",
    "NVDA", "PYPL", "AMD", "QCOM", "TXN", "CRM", "ORCL", "IBM", "INTU", "UBER", "LYFT",
    "SHOP", "SNAP", "DOCU", "ROKU", "SPOT"
]


# ── 1.  Data helpers ──────────────────────────────────────────────────────────

def rolling_r2(prices: pd.Series, window: int = R2_WINDOW) -> pd.Series:
    """Rolling R² of price vs. a linear trend (low R² → range-bound)."""
    r2_values = []
    for i in range(len(prices)):
        if i < window:
            r2_values.append(np.nan)
            continue
        y = prices.iloc[i - window:i].values.reshape(-1, 1)
        X = np.arange(window).reshape(-1, 1)
        model = LinearRegression().fit(X, y)
        r2_values.append(model.score(X, y))
    return pd.Series(r2_values, index=prices.index)


def download_and_prepare(ticker: str, start: str, end: str) -> pd.DataFrame | None:
    """Download OHLCV, add all indicators. Returns None on failure."""
    try:
        raw = yf.download(ticker, start=start, end=end, progress=False)
        if raw.empty:
            return None
        df = raw.copy()
        df.columns = df.columns.get_level_values(0)

        df["20_day_SMA"] = df["Close"].rolling(20).mean()
        df["30_day_SMA"] = df["Close"].rolling(30).mean()
        df["20_day_EMA"] = df["Close"].ewm(span=20, adjust=False).mean()
        df["30_day_EMA"] = df["Close"].ewm(span=30, adjust=False).mean()
        df["20_day_STD"] = df["Close"].rolling(20).std()
        df["30_day_STD"] = df["Close"].rolling(30).std()
        df["r2"]         = rolling_r2(df["Close"], R2_WINDOW)
        df["is_range"]   = df["r2"] < R2_THRESHOLD

        df.dropna(inplace=True)
        return df
    except Exception as e:
        print(f"  [warn] {ticker}: {e}")
        return None


# ── 2.  Per-stock band columns (needed by scorer & plot_backtest) ─────────────

def add_bands(df: pd.DataFrame,
              ma_col=MA_COL, std_col=STD_COL,
              k_buy=K_BUY, k_sell=K_SELL,
              stop_loss_spread=STOP_LOSS_SPREAD) -> pd.DataFrame:
    df = df.copy()
    df["upper_band"]     = df[ma_col] + k_sell  * df[std_col]
    df["lower_band"]     = df[ma_col] - k_buy   * df[std_col]
    df["stop_loss_band"] = df[ma_col] - (k_buy + stop_loss_spread) * df[std_col]
    df["range_band_upper"] = df[ma_col] + 2 * df[std_col]
    df["range_band_lower"] = df[ma_col] - 2 * df[std_col]
    return df


# ── 3.  Stock scorer ──────────────────────────────────────────────────────────

def score_stocks(stock_data: dict[str, pd.DataFrame], date: pd.Timestamp) -> pd.Series:
    """
    For a given date, score every stock on how attractive it is to enter a
    range-mean-reversion trade RIGHT NOW.

    Score components (all normalised 0-1, higher = more attractive):
      a) Range-bound quality  : 1 - r2            (want low r2)
      b) Proximity to entry   : how far below lower_band the price is
                                (capped and normalised)
      c) Relative volatility  : std / price        (want decent vol so
                                there is room to profit)

    Returns a Series  ticker → score  (only tickers where entry is possible).
    """
    scores = {}

    for ticker, df in stock_data.items():
        if date not in df.index:
            continue

        row = df.loc[date]
        close     = float(row["Close"])
        lower     = float(row["lower_band"])
        r2        = float(row["r2"])
        is_range  = bool(row["is_range"])
        std       = float(row[STD_COL])
        ma        = float(row[MA_COL])

        # Entry condition must be met
        if not is_range or close >= lower:
            continue

        # a) range quality
        range_score = 1 - r2                         # 0–1

        # b) proximity – how many σ below lower_band?
        #    lower_band = ma - k_buy*std
        #    distance below lower_band (normalised by std, capped at 1σ)
        dist_below  = (lower - close) / std           # positive when below
        prox_score  = min(dist_below, 1.0)            # cap at 1.0

        # c) relative volatility (annualised approx.)
        rel_vol     = std / ma if ma > 0 else 0
        # normalise: assume 0–5% daily vol range; cap at 1
        vol_score   = min(rel_vol / 0.05, 1.0)

        composite   = 0.5 * range_score + 0.3 * prox_score + 0.2 * vol_score
        scores[ticker] = composite

    return pd.Series(scores).sort_values(ascending=False)


# ── 4.  Portfolio backtest ────────────────────────────────────────────────────

def run_multi_stock_backtest(
    tickers: list,
    start_date: str,
    end_date: str,
    ma_col: str             = MA_COL,
    std_col: str            = STD_COL,
    k_buy: float            = K_BUY,
    k_sell: float           = K_SELL,
    stop_loss_spread: float = STOP_LOSS_SPREAD,
    risk_free_rate: float   = RISK_FREE_RATE,
) -> dict:
    """
    Walk-forward backtest, one position at a time.
 
    State machine per day
    ─────────────────────
    FLAT:
      - Record strategy_return = 0
      - Scan for entry signal on today's close
      - If signal found: set current_ticker + entry_price = today's close,
        set entered_today = True. P&L starts the NEXT bar.
 
    HOLDING (entered_today = False):
      - Compute close-to-close return from prev_close
      - Check exit conditions (target / stop-loss)
      - Record strategy_return; log trade on exit
 
    HOLDING (entered_today = True):
      - First bar after entry — record strategy_return = 0
        (entry_price == prev_close so there is no return yet)
      - Flip entered_today = False for subsequent bars
      - Still check exits in case price moves sharply on entry day
 
    This guarantees:
      - entry_price is always the close of the signal bar
      - The first P&L day is the bar AFTER entry (close_T+1 - close_T)
      - Exactly one portfolio row per trading day, no free returns
    """
 
    # ── Download ──────────────────────────────────────────────────────────
    print("Downloading data...")
    stock_data: dict = {}
    for t in tickers:
        print(f"  {t}", end="", flush=True)
        df = download_and_prepare(t, start_date, end_date)
        if df is not None and len(df) > 40:
            stock_data[t] = add_bands(df, ma_col, std_col, k_buy, k_sell, stop_loss_spread)
            print(" v")
        else:
            print(" x (skipped)")
 
    if not stock_data:
        raise ValueError("No valid stock data downloaded.")
 
    all_dates = pd.DatetimeIndex(
        sorted(set().union(*[set(df.index) for df in stock_data.values()]))
    )
 
    # ── State ─────────────────────────────────────────────────────────────
    current_ticker: str | None = None
    entry_price:    float      = 0.0
    entry_date:     pd.Timestamp = pd.NaT
    entered_today:  bool       = False   # True only on the bar we just entered
 
    trade_log:      list = []
    portfolio_rows: list = []
    daily_rf = risk_free_rate / 252
 
    for date in all_dates:
 
        # ── HOLDING ───────────────────────────────────────────────────────
        if current_ticker is not None:
            df = stock_data[current_ticker]
 
            # Holiday / data gap — stay in position, no P&L
            if date not in df.index:
                portfolio_rows.append({
                    "date": date, "ticker": current_ticker,
                    "position": 1, "strategy_return": 0.0,
                })
                entered_today = False
                continue
 
            loc        = df.index.get_loc(date)
            close      = float(df["Close"].iloc[loc])
            prev_close = float(df["Close"].iloc[loc - 1])
            open       = float(df["Open"].iloc[loc])
 
            if entered_today:
                # Entry bar: entry_price == prev_close, so return is 0.
                # Still check exits in case of a sharp same-day move.
                strategy_return = 0.0
                entered_today   = False
            else:
                strategy_return = (close - prev_close) / prev_close
 
            upper = float(df["upper_band"].iloc[loc - 1])
            stop_loss_lvl = float(df["stop_loss_band"].iloc[loc - 1])
 
            if close >= upper:
                exit_price      = close
                exit_reason     = "target"
                exiting         = True
            elif open < stop_loss_lvl:
                exit_price      = open
                strategy_return = (open - prev_close) / prev_close
                exit_reason     = "stop_loss_gap"
                exiting         = True
            elif close < stop_loss_lvl:
                # Cap at stop band — simulates intraday trigger, not gap-through
                exit_price      = stop_loss_lvl
                strategy_return = (stop_loss_lvl - prev_close) / prev_close
                exit_reason     = "stop_loss"
                exiting         = True
            else:
                exit_price  = close
                exit_reason = None
                exiting     = False
 
            portfolio_rows.append({
                "date": date, "ticker": current_ticker,
                "position": 1, "strategy_return": strategy_return,
            })
 
            if exiting:
                trade_log.append({
                    "ticker":      current_ticker,
                    "entry_date":  entry_date,
                    "exit_date":   date,
                    "entry_price": entry_price,
                    "exit_price":  exit_price,
                    "exit_reason": exit_reason,
                    # pnl_pct: full trade return from entry_price to exit_price
                    "pnl_pct":     (exit_price - entry_price) / entry_price * 100,
                })
                current_ticker = None
                entered_today  = False
 
        # ── FLAT ──────────────────────────────────────────────────────────
        else:
            portfolio_rows.append({
                "date": date, "ticker": None,
                "position": 0, "strategy_return": 0.0,
            })
 
            # Scan today's close for the best entry candidate.
            # Position opens at today's close; first P&L is tomorrow's bar.
            scores = score_stocks(stock_data, date)
            if not scores.empty:
                best = scores.index[0]
                if date in stock_data[best].index:
                    current_ticker = best
                    entry_price    = float(stock_data[best].loc[date, "Close"])
                    entry_date     = date
                    entered_today  = True   # suppress P&L on next bar
 
    # ── Build portfolio DataFrame ──────────────────────────────────────────
    portfolio = pd.DataFrame(portfolio_rows).set_index("date")
    assert not portfolio.index.duplicated().any(), "Duplicate dates detected!"
 
    portfolio["cumulative_return"] = (1 + portfolio["strategy_return"]).cumprod()
 
    # ── Metrics ───────────────────────────────────────────────────────────
    sr     = portfolio["strategy_return"]
    sharpe = np.sqrt(252) * (sr.mean() - daily_rf) / sr.std() if sr.std() > 0 else np.nan
 
    total_return = portfolio["cumulative_return"].iloc[-1]
    n_trades     = len(trade_log)
    winners      = [t for t in trade_log if t["pnl_pct"] > 0]
    win_rate     = len(winners) / n_trades if n_trades else np.nan
    avg_pnl      = np.mean([t["pnl_pct"] for t in trade_log]) if trade_log else np.nan
 
    metrics = {
        "cumulative_return": total_return,
        "sharpe_ratio":      sharpe,
        "n_trades":          n_trades,
        "win_rate":          win_rate,
        "avg_pnl_pct":       avg_pnl,
    }

    daily_num_wins = (sr > 0).sum()
    daily_num_losses = (sr < 0).sum()

    avg_win = sr[sr > 0].mean()
    avg_loss = sr[sr < 0].mean()
    win_rate = daily_num_wins / (daily_num_wins + daily_num_losses)
    profit_factor = sr[sr > 0].sum() / abs(sr[sr < 0].sum())
 
    print("\n── Portfolio Metrics ──────────────────────────")
    print(f"  Cumulative Return : {total_return:.2f}x")
    print(f"  Sharpe Ratio      : {sharpe:.2f}")
    print(f"  # Trades          : {n_trades}")
    print(f"  Win Rate          : {win_rate:.1%}" if not np.isnan(win_rate) else "  Win Rate : n/a")
    print(f"  Avg P&L / trade   : {avg_pnl:.2f}%" if not np.isnan(avg_pnl) else "  Avg P&L : n/a")
    print(f"Daily Num Wins: {daily_num_wins}, Avg Win: {avg_win:.4f}")
    print(f"Daily Num Losses: {daily_num_losses}, Avg Loss: {avg_loss:.4f}")
    print(f"Win Rate: {win_rate:.2f}")
    print(f"Profit Factor: {profit_factor:.2f}")
 
    return {
        "stock_data": stock_data,
        "portfolio":  portfolio,
        "trade_log":  trade_log,
        "metrics":    metrics,
    }


def plot_portfolio_equity(portfolio: pd.DataFrame, stock_data: dict, title: str = "Multi-Stock Portfolio Equity Curve"):
    """
    Plots the overall portfolio equity curve and a heatmap of which stock
    was held on each day.
    """
    fig, axes = plt.subplots(2, 1, figsize=(16, 9), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]})

    # Equity curve
    ax1 = axes[0]
    ax1.plot(portfolio.index, portfolio["cumulative_return"],
             color="steelblue", linewidth=1.5, label="Portfolio")
    for ticker, df in stock_data.items():
        if ticker in portfolio["ticker"].values:
            ax1.plot(df.index, df["Close"] / df["Close"].iloc[0], label=ticker, alpha=0.5, linewidth=0.8)
    ax1.axhline(1.0, color="black", linewidth=0.5, linestyle=":")
    ax1.set_title(title, fontsize=14)
    ax1.set_ylabel("Growth of $1")
    ax1.legend()

    # Ticker held over time (categorical colour)
    tickers_held = portfolio["ticker"].fillna("FLAT")
    unique = sorted(set(tickers_held.unique()))
    cmap   = plt.cm.get_cmap("tab20", len(unique))
    colour_map = {t: i for i, t in enumerate(unique)}

    bar_colours = [cmap(colour_map[t]) for t in tickers_held]

    ax2 = axes[1]
    ax2.bar(portfolio.index, [1] * len(portfolio),
            color=bar_colours, width=1.5, align="center")
    ax2.set_yticks([])
    ax2.set_title("Stock Held Each Day", fontsize=10)

    # Legend (top 10 most-held + FLAT)
    from matplotlib.patches import Patch
    counts = tickers_held.value_counts()
    legend_tickers = list(counts.index[:10])
    if "FLAT" in unique and "FLAT" not in legend_tickers:
        legend_tickers.append("FLAT")
    handles = [Patch(color=cmap(colour_map[t]), label=t) for t in legend_tickers]
    ax2.legend(handles=handles, loc="upper left", fontsize=7,
               ncol=5, framealpha=0.7)

    plt.tight_layout()
    plt.show()


def plot_trade_summary(trade_log: list[dict]):
    """Bar chart of per-trade P&L % sorted chronologically."""
    if not trade_log:
        print("No trades to plot.")
        return

    df = pd.DataFrame(trade_log).sort_values("entry_date")
    colours = ["green" if p > 0 else "red" for p in df["pnl_pct"]]

    fig, ax = plt.subplots(figsize=(14, 5))
    bars = ax.bar(range(len(df)), df["pnl_pct"], color=colours, edgecolor="white", linewidth=0.5)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(
        [f"{row['ticker']}\n{row['entry_date'].strftime('%Y-%m')}" for _, row in df.iterrows()],
        rotation=90, fontsize=6,
    )
    ax.set_title("Per-Trade P&L (%)")
    ax.set_ylabel("P&L %")
    plt.tight_layout()
    plt.show()


# ── 6.  Entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    results = run_multi_stock_backtest(
        tickers    = TICKERS,
        start_date = "2018-01-01",
        end_date   = "2026-03-01",
    )

    # Portfolio-level plots
    plot_portfolio_equity(results["portfolio"], results["stock_data"])
    plot_trade_summary(results["trade_log"])

    port = results["portfolio"]
    flat_days = (port["position"] == 0).sum()
    total_days = len(port)
    print(f"Flat: {flat_days}/{total_days} days ({flat_days/total_days:.1%})")
    # If this is very low, you're almost always in a trade which could signal
    # the entry condition is too loose

    # Sum of daily strategy_return should roughly equal log of cumulative return
    sr = results["portfolio"]["strategy_return"]
    print(f"Daily return sum:       {sr.sum():.3f}")
    print(f"Log of cumulative ret:  {np.log(results['metrics']['cumulative_return']):.3f}")
    # These won't be identical (arithmetic vs geometric) but should be in the same ballpark

    active = results["portfolio"][results["portfolio"]["position"] == 1]["strategy_return"]
    sharpe_active = np.sqrt(252) * (active.mean() - RISK_FREE_RATE/252) / active.std()
    print(f"Sharpe (active days only): {sharpe_active:.2f}")

    trade_df = pd.DataFrame(results["trade_log"])
    trade_df.to_csv("trade_log.csv", index=False)