def scout_agent(df):
    if df.isnull().any().any():
        return {"status": "WARN", "msg": "Missing values detected in market data."}
    return {"status": "OK", "msg": f"Validated {len(df)} OHLCV candles. Ready for setup."}

def trader_agent(strategy):
    return {
        "status": "ACTIVE",
        "msg": f"Monitoring MA({strategy['fast_ma']}/{strategy['slow_ma']}) crossover."
    }

def risk_agent(risk_limits, rejected_count):
    return {
        "status": "GUARDING",
        "msg": f"Max DD: {risk_limits['max_drawdown_pct']*100:.0f}% | Blocked orders: {rejected_count}"
    }

def critic_agent(trades_df):
    if trades_df.empty:
        return {"status": "WAITING", "msg": "No completed trades yet to review."}
    win_rate = (trades_df["pnl"] > 0).mean() * 100
    avg_pnl = trades_df["pnl"].mean()
    return {
        "status": "REVIEWED",
        "msg": f"{len(trades_df)} trades | Win rate: {win_rate:.1f}% | Avg PnL: ${avg_pnl:.2f}"
    }

def evolver_agent(strategy):
    # Proposes ONE bounded change to strategy parameters (never risk limits)
    candidate = strategy.copy()
    candidate["version"] = "V1.1"
    candidate["fast_ma"] = min(strategy["fast_ma"] + 2, 12)
    return candidate, f"Propose fast_ma {strategy['fast_ma']} -> {candidate['fast_ma']} to reduce whipsaw trades."

def validator_agent(base_res, cand_res):
    passed = (cand_res["total_return_pct"] > base_res["total_return_pct"]) and (
        cand_res["max_drawdown_pct"] <= base_res["max_drawdown_pct"] + 2.0
    )
    verdict = "PASS (Ready for Human Approval)" if passed else "REJECT (Keep Baseline)"
    return {"passed": passed, "verdict": verdict}
