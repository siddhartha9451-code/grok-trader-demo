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


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(period).mean()
    loss = (-delta.clip(upper=0.0)).rolling(period).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def _summarize_metrics(
    eq_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    initial_capital: float,
    rejected_orders: int,
    halted_bars: int,
) -> dict:
    final_equity = float(eq_df["equity"].iloc[-1]) if not eq_df.empty else initial_capital
    total_return_pct = ((final_equity - initial_capital) / initial_capital) * 100.0

    if not eq_df.empty:
        running_max = eq_df["equity"].cummax()
        dd_series = ((running_max - eq_df["equity"]) / running_max) * 100.0
        max_dd_pct = float(dd_series.max())
    else:
        max_dd_pct = 0.0

    trade_count = int(len(trades_df))
    if trade_count > 0:
        pnl = trades_df["pnl"].astype(float)
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]
        gross_profit = float(wins.sum()) if not wins.empty else 0.0
        gross_loss = float(abs(losses.sum())) if not losses.empty else 0.0
        win_rate_pct = float((len(wins) / trade_count) * 100.0)
        expectancy = float(pnl.mean())
        if gross_loss > 0:
            profit_factor = float(gross_profit / gross_loss)
        else:
            profit_factor = float("inf") if gross_profit > 0 else 0.0
    else:
        win_rate_pct = 0.0
        expectancy = 0.0
        profit_factor = 0.0

    return {
        "equity_curve": eq_df,
        "trades": trades_df,
        "final_equity": final_equity,
        "total_return_pct": total_return_pct,
        "max_drawdown_pct": max_dd_pct,
        "rejected_orders": rejected_orders,
        "halted_bars": halted_bars,
        "trades_count": trade_count,
        "win_rate_pct": win_rate_pct,
        "expectancy": expectancy,
        "profit_factor": profit_factor,
    }


def backtest_ema_rsi(
    df: pd.DataFrame,
    fast_ema: int = 9,
    slow_ema: int = 21,
    rsi_period: int = 14,
    rsi_min: float = 55.0,
    rsi_exit: float = 75.0,
    initial_capital: float = 10000.0,
    max_drawdown_pct: float = 0.10,
    max_position_pct: float = 0.25,
    fee_bps: float = 5.0,
) -> dict:
    data = df.copy()
    ema_fast = data["close"].ewm(span=int(fast_ema), adjust=False).mean()
    ema_slow = data["close"].ewm(span=int(slow_ema), adjust=False).mean()
    rsi = _compute_rsi(data["close"], period=int(rsi_period))

    long_cond = ((ema_fast > ema_slow) & (rsi >= float(rsi_min))).shift(1).fillna(False)
    exit_cond = ((ema_fast < ema_slow) | (rsi >= float(rsi_exit))).shift(1).fillna(False)

    fee_rate = float(fee_bps) / 10000.0
    alloc_ratio = min(max(float(max_position_pct), 0.05), 0.95)

    cash = initial_capital
    position_qty = 0.0
    entry_price = 0.0
    entry_time = None

    equity_curve = []
    trades = []
    peak_equity = initial_capital
    rejected_orders = 0
    halted_bars = 0
    trading_halted = False

    for i in range(1, len(data)):
        px = float(data["close"].iloc[i])
        ts = data["timestamp"].iloc[i]
        want_long = bool(long_cond.iloc[i])
        want_exit = bool(exit_cond.iloc[i])

        if not trading_halted:
            if want_long and position_qty == 0.0:
                alloc = cash * alloc_ratio
                fee = alloc * fee_rate
                net_alloc = max(alloc - fee, 0.0)
                if net_alloc > 0 and px > 0:
                    position_qty = net_alloc / px
                    cash -= alloc
                    entry_price = px
                    entry_time = ts
            elif position_qty > 0.0 and want_exit:
                gross_val = position_qty * px
                fee = gross_val * fee_rate
                net_val = gross_val - fee
                entry_cost = position_qty * entry_price * (1.0 + fee_rate)
                pnl = net_val - entry_cost
                cash += net_val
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
            halted_bars += 1
            if want_long and position_qty == 0.0:
                rejected_orders += 1

        mark_equity = cash + (position_qty * px if position_qty > 0.0 else 0.0)
        peak_equity = max(peak_equity, mark_equity)
        dd_pct = ((peak_equity - mark_equity) / peak_equity) * 100.0 if peak_equity > 0 else 0.0

        if dd_pct > max_drawdown_pct * 100.0:
            if position_qty > 0.0:
                gross_val = position_qty * px
                fee = gross_val * fee_rate
                net_val = gross_val - fee
                entry_cost = position_qty * entry_price * (1.0 + fee_rate)
                pnl = net_val - entry_cost
                cash += net_val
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
                mark_equity = cash
            trading_halted = True

        equity_curve.append({"timestamp": ts, "equity": round(mark_equity, 2)})

    return _summarize_metrics(
        pd.DataFrame(equity_curve),
        pd.DataFrame(trades),
        initial_capital,
        rejected_orders,
        halted_bars,
    )

