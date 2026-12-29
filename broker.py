import pandas as pd
import numpy as np

def generate_synthetic_data(n_bars=200, seed=42):
    np.random.seed(seed)
    dates = pd.date_range("2026-01-01", periods=n_bars, freq="1h")
    returns = np.random.normal(0.0003, 0.012, n_bars)
    close = 100.0 * np.exp(np.cumsum(returns))
    df = pd.DataFrame({
        "timestamp": dates,
        "open": close * (1 + np.random.normal(0, 0.002, n_bars)),
        "high": close * (1 + np.abs(np.random.normal(0, 0.005, n_bars))),
        "low": close * (1 - np.abs(np.random.normal(0, 0.005, n_bars))),
        "close": close,
        "volume": np.random.randint(100, 1000, n_bars),
    })
    return df

def run_paper_backtest(df, strategy, risk_limits, initial_cash=10000.0):
    data = df.copy()
    data["fast_ma"] = data["close"].rolling(strategy["fast_ma"]).mean()
    data["slow_ma"] = data["close"].rolling(strategy["slow_ma"]).mean()

    cash = initial_cash
    position = 0.0
    entry_price = 0.0
    peak_equity = initial_cash
    equity_curve = []
    trades = []
    rejected = []

    for i in range(1, len(data)):
        prev_row = data.iloc[i - 1]
        row = data.iloc[i]
        price = row["open"]  # Next-bar open execution (no look-ahead)
        equity = cash + position * price
        peak_equity = max(peak_equity, equity)
        drawdown = (peak_equity - equity) / peak_equity
        equity_curve.append({"timestamp": row["timestamp"], "equity": equity})

        if pd.isna(prev_row["slow_ma"]):
            continue

        # Simple crossover signal
        buy_signal = prev_row["fast_ma"] > prev_row["slow_ma"] and position == 0
        sell_signal = prev_row["fast_ma"] < prev_row["slow_ma"] and position > 0

        if buy_signal:
            # Deterministic Risk Check
            if drawdown >= risk_limits["max_drawdown_pct"]:
                rejected.append({
                    "timestamp": row["timestamp"],
                    "reason": f"Drawdown limit hit ({drawdown:.1%})"
                })
                continue

            alloc = equity * risk_limits["max_position_pct"]
            exec_price = price * (1 + risk_limits["slippage_pct"])
            qty = alloc / exec_price
            fee = alloc * risk_limits["fee_pct"]
            if cash >= (alloc + fee):
                cash -= (alloc + fee)
                position = qty
                entry_price = exec_price

        elif sell_signal:
            exec_price = price * (1 - risk_limits["slippage_pct"])
            proceeds = position * exec_price
            fee = proceeds * risk_limits["fee_pct"]
            pnl = (exec_price - entry_price) * position - fee
            cash += (proceeds - fee)
            trades.append({
                "timestamp": row["timestamp"],
                "entry": round(entry_price, 2),
                "exit": round(exec_price, 2),
                "pnl": round(pnl, 2),
            })
            position = 0.0

    eq_df = pd.DataFrame(equity_curve)
    final_equity = eq_df["equity"].iloc[-1] if not eq_df.empty else initial_cash
    total_return = (final_equity - initial_cash) / initial_cash
    max_dd = ((eq_df["equity"].cummax() - eq_df["equity"]) / eq_df["equity"].cummax()).max() if not eq_df.empty else 0.0

    return {
        "equity_curve": eq_df,
        "trades": pd.DataFrame(trades),
        "rejected": pd.DataFrame(rejected),
        "total_return_pct": round(total_return * 100, 2),
        "max_drawdown_pct": round(max_dd * 100, 2),
        "final_equity": round(final_equity, 2),
    }
