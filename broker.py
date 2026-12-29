import numpy as np
import pandas as pd


def generate_synthetic_ohlcv(seed: int = 42, bars: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    returns = rng.normal(loc=0.0006, scale=0.012, size=bars)
    close = 100.0 * np.cumprod(1.0 + returns)

    open_px = np.concatenate([[100.0], close[:-1]])
    spread = np.abs(rng.normal(0.006, 0.004, size=bars))
    high = np.maximum(open_px, close) * (1.0 + spread)
    low = np.minimum(open_px, close) * (1.0 - spread)

    timestamps = pd.date_range("2026-01-01 00:00:00", periods=bars, freq="6h")
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": np.round(open_px, 2),
            "high": np.round(high, 2),
            "low": np.round(low, 2),
            "close": np.round(close, 2),
        }
    )


def backtest_ma_crossover(
    df: pd.DataFrame,
    fast_ma: int,
    slow_ma: int,
    initial_capital: float = 10000.0,
    max_drawdown_pct: float = 0.10,
) -> dict:
    data = df.copy()
    data["fast"] = data["close"].rolling(fast_ma).mean()
    data["slow"] = data["close"].rolling(slow_ma).mean()

    signal = (data["fast"] > data["slow"]).astype(int).shift(1).fillna(0)

    equity = initial_capital
    position_qty = 0.0
    entry_price = 0.0
    entry_time = None

    equity_curve = []
    trades = []
    peak_equity = initial_capital
    rejected_orders = 0
    trading_halted = False

    for i in range(1, len(data)):
        px = float(data["close"].iloc[i])
        ts = data["timestamp"].iloc[i]
        desired_long = int(signal.iloc[i]) == 1

        if not trading_halted:
            if desired_long and position_qty == 0.0:
                alloc = equity * 0.95
                position_qty = alloc / px
                entry_price = px
                entry_time = ts
            elif (not desired_long) and position_qty > 0.0:
                exit_val = position_qty * px
                entry_val = position_qty * entry_price
                pnl = exit_val - entry_val
                equity += pnl
                trades.append(
                    {
                        "timestamp": entry_time,
                        "entry": round(entry_price, 2),
                        "exit": round(px, 2),
                        "pnl": round(pnl, 2),
                    }
                )
                position_qty = 0.0
                entry_price = 0.0
                entry_time = None
        else:
            if desired_long and position_qty == 0.0:
                rejected_orders += 1

        mark_equity = (
            equity if position_qty == 0.0 else equity + position_qty * (px - entry_price)
        )
        peak_equity = max(peak_equity, mark_equity)
        dd_pct = ((peak_equity - mark_equity) / peak_equity) * 100.0 if peak_equity > 0 else 0.0

        if dd_pct > max_drawdown_pct * 100.0:
            if position_qty > 0.0:
                pnl = position_qty * (px - entry_price)
                equity += pnl
                trades.append(
                    {
                        "timestamp": entry_time,
                        "entry": round(entry_price, 2),
                        "exit": round(px, 2),
                        "pnl": round(pnl, 2),
                    }
                )
                position_qty = 0.0
                entry_price = 0.0
                entry_time = None
            trading_halted = True

        equity_curve.append({"timestamp": ts, "equity": round(mark_equity, 2)})

    eq_df = pd.DataFrame(equity_curve)
    trades_df = pd.DataFrame(trades)

    final_equity = float(eq_df["equity"].iloc[-1]) if not eq_df.empty else initial_capital
    total_return_pct = ((final_equity - initial_capital) / initial_capital) * 100.0

    if not eq_df.empty:
        running_max = eq_df["equity"].cummax()
        dd_series = ((running_max - eq_df["equity"]) / running_max) * 100.0
        max_dd_pct = float(dd_series.max())
    else:
        max_dd_pct = 0.0

    return {
        "equity_curve": eq_df,
        "trades": trades_df,
        "final_equity": final_equity,
        "total_return_pct": total_return_pct,
        "max_drawdown_pct": max_dd_pct,
        "rejected_orders": rejected_orders,
    }
