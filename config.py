# Ye limits koi agent change nahi kar sakta
RISK_LIMITS = {
    "max_position_pct": 0.25,     # Ek trade mein max 25% capital
    "max_drawdown_pct": 0.10,     # 10% drawdown par naye trades block
    "fee_pct": 0.001,             # 0.1% brokerage/fee
    "slippage_pct": 0.0005,       # 0.05% slippage
}

# Initial strategy (V1.0 Baseline)
BASELINE_STRATEGY = {
    "version": "V1.0",
    "fast_ma": 5,
    "slow_ma": 15,
    "rsi_filter": 70,
}
