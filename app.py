import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from agents import (
    critic_agent,
    evolver_agent,
    risk_agent,
    scout_agent,
    trader_agent,
    validator_agent,
)
from broker import backtest_ema_rsi, generate_synthetic_ohlcv
from config import BASELINE_STRATEGY, RISK_LIMITS

st.set_page_config(page_title="6-Agent AI Trader (Demo)", layout="wide")

if "active_strategy" not in st.session_state:
    st.session_state.active_strategy = BASELINE_STRATEGY.copy()

if "ai_cache" not in st.session_state:
    st.session_state.ai_cache = {}


def _fmt_pf(pf: float) -> str:
    return "∞" if pf == float("inf") else f"{pf:.2f}"


st.title("6-Agent AI Trader (Paper Research Desk)")
st.caption("Synthetic data • Free-tier Gemini API (cached per run) • Paper trading only • No live capital")

with st.sidebar:
    st.header("Operator Controls")
    seed = st.number_input("Synthetic Data Seed", min_value=1, max_value=9999, value=42, step=1)
    fee_bps = st.number_input("Fee / Slippage (bps)", min_value=0.0, max_value=50.0, value=5.0, step=1.0)
    run_ai_now = st.button("Run AI Critic & Evolver", width="stretch")
    if st.button("Reset to V1.0 Baseline", width="stretch"):
        st.session_state.active_strategy = BASELINE_STRATEGY.copy()
        st.session_state.ai_cache = {}
        st.rerun()

df = generate_synthetic_ohlcv(seed=int(seed), bars=200)
active = st.session_state.active_strategy

base_res = backtest_ema_rsi(
    df,
    fast_ema=active["fast_ma"],
    slow_ema=active["slow_ma"],
    max_drawdown_pct=RISK_LIMITS["max_drawdown_pct"],
    max_position_pct=RISK_LIMITS["max_position_pct"],
    fee_bps=float(fee_bps),
)

cache_key = f"{int(seed)}|{float(fee_bps)}|{active['version']}|{active['fast_ma']}|{active['slow_ma']}"
if run_ai_now or cache_key not in st.session_state.ai_cache:
    critic_out = critic_agent(base_res["trades"])
    cand_strategy, evo_note = evolver_agent(active, base_res["trades"])
    st.session_state.ai_cache[cache_key] = {
        "critic": critic_out,
        "candidate": cand_strategy,
        "evo_note": evo_note,
    }

cached = st.session_state.ai_cache[cache_key]
critic_out = cached["critic"]
cand_strategy = cached["candidate"]
evo_note = cached["evo_note"]

cand_res = backtest_ema_rsi(
    df,
    fast_ema=cand_strategy["fast_ma"],
    slow_ema=cand_strategy["slow_ma"],
    max_drawdown_pct=RISK_LIMITS["max_drawdown_pct"],
    max_position_pct=RISK_LIMITS["max_position_pct"],
    fee_bps=float(fee_bps),
)

scout_out = scout_agent(df)
trader_out = trader_agent(active)
risk_out = risk_agent(RISK_LIMITS, base_res["rejected_orders"])
validator_out = validator_agent(base_res, cand_res)

st.subheader("The Six Agents")
row1 = st.columns(3)
row1[0].info(f"**SCOUT**\n\n{scout_out['msg']}")
row1[1].info(f"**TRADER**\n\n{trader_out['msg']}")
row1[2].info(f"**RISK**\n\n{risk_out['msg']}")

row2 = st.columns(3)
row2[0].info(f"**CRITIC**\n\n{critic_out['msg']}")
row2[1].info(f"**EVOLVER**\n\n{evo_note}")
row2[2].info(f"**VALIDATOR**\n\n{validator_out['verdict']}")

st.subheader(f"Paper Equity Curve — Active: {active['version']}")
m1, m2, m3 = st.columns(3)
m1.metric("Final Equity", f"${base_res['final_equity']:,.2f}")
m2.metric("Net Return", f"{base_res['total_return_pct']:.2f}%")
m3.metric("Max Drawdown", f"{base_res['max_drawdown_pct']:.2f}%")

if not base_res["equity_curve"].empty:
    eq_chart_df = base_res["equity_curve"].copy()
    eq_chart_df["timestamp"] = eq_chart_df["timestamp"].astype(str)
    y_min = float(eq_chart_df["equity"].min()) * 0.98
    y_max = float(eq_chart_df["equity"].max()) * 1.02

    chart = (
        alt.Chart(eq_chart_df)
        .mark_line()
        .encode(
            x=alt.X("timestamp:N", title="Time", axis=alt.Axis(labelAngle=-25, tickCount=8)),
            y=alt.Y("equity:Q", title="Equity ($)", scale=alt.Scale(domain=[y_min, y_max])),
            tooltip=["timestamp", "equity"],
        )
        .properties(height=300)
    )
    st.altair_chart(chart, width="stretch")

st.subheader("Proof: Baseline (V1.0) vs Candidate (V1.1)")
comp_df = pd.DataFrame(
    [
        {
            "Version": f"Active ({active['version']})",
            "Params": f"EMA({active['fast_ma']}/{active['slow_ma']}) + RSI",
            "Return %": round(base_res["total_return_pct"], 2),
            "Max DD %": round(base_res["max_drawdown_pct"], 2),
            "Profit Factor": _fmt_pf(base_res["profit_factor"]),
            "Expectancy ($)": round(base_res["expectancy"], 2),
            "Trades": base_res["trades_count"],
        },
        {
            "Version": f"Candidate ({cand_strategy['version']})",
            "Params": f"EMA({cand_strategy['fast_ma']}/{cand_strategy['slow_ma']}) + RSI",
            "Return %": round(cand_res["total_return_pct"], 2),
            "Max DD %": round(cand_res["max_drawdown_pct"], 2),
            "Profit Factor": _fmt_pf(cand_res["profit_factor"]),
            "Expectancy ($)": round(cand_res["expectancy"], 2),
            "Trades": cand_res["trades_count"],
        },
    ]
)
st.dataframe(comp_df, width="stretch")

seeds = [42, 101, 202, 777]
base_returns, cand_returns, cand_dds = [], [], []
for s in seeds:
    sdf = generate_synthetic_ohlcv(seed=s, bars=200)
    r_base = backtest_ema_rsi(
        sdf,
        active["fast_ma"],
        active["slow_ma"],
        max_drawdown_pct=RISK_LIMITS["max_drawdown_pct"],
        max_position_pct=RISK_LIMITS["max_position_pct"],
        fee_bps=float(fee_bps),
    )
    r_cand = backtest_ema_rsi(
        sdf,
        cand_strategy["fast_ma"],
        cand_strategy["slow_ma"],
        max_drawdown_pct=RISK_LIMITS["max_drawdown_pct"],
        max_position_pct=RISK_LIMITS["max_position_pct"],
        fee_bps=float(fee_bps),
    )
    base_returns.append(r_base["total_return_pct"])
    cand_returns.append(r_cand["total_return_pct"])
    cand_dds.append(r_cand["max_drawdown_pct"])

st.caption(
    f"Multi-Seed Median Return (42,101,202,777): "
    f"Active {np.median(base_returns):.2f}% vs Candidate {np.median(cand_returns):.2f}% | "
    f"Worst Candidate DD: {max(cand_dds):.2f}%"
)

st.subheader("Strategy Approval Queue")
st.write(
    f"**Candidate ({cand_strategy['version']})** Return: **{cand_res['total_return_pct']:.1f}%** | "
    f"Max DD: **{cand_res['max_drawdown_pct']:.2f}%**"
)
if st.button("Approve & Promote Candidate to Paper Mode"):
    st.session_state.active_strategy = cand_strategy.copy()
    st.rerun()

st.subheader("Simulated Trade Journal")
if base_res["trades"].empty:
    st.write("No completed trades for this seed.")
else:
    st.dataframe(base_res["trades"], width="stretch")

