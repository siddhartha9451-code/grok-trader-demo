 import altair as alt
import streamlit as st
from agents import (
    critic_agent,
    evolver_agent,
    risk_agent,
    scout_agent,
    trader_agent,
    validator_agent,
)
from broker import backtest_ma_crossover, generate_synthetic_ohlcv
from config import BASELINE_STRATEGY, RISK_LIMITS

st.set_page_config(page_title="6-Agent AI Trader (Demo)", layout="wide")

if "active_strategy" not in st.session_state:
    st.session_state.active_strategy = BASELINE_STRATEGY.copy()

if "ai_cache" not in st.session_state:
    st.session_state.ai_cache = {}

st.title("6-Agent AI Trader (Paper Research Desk)")
st.caption("Synthetic data • Free-tier Gemini API (cached per run) • Paper trading only • No live capital")

with st.sidebar:
    st.header("Operator Controls")
    seed = st.number_input("Synthetic Data Seed", min_value=1, max_value=9999, value=42, step=1)
    run_ai_now = st.button("Run AI Critic & Evolver", width="stretch")
    if st.button("Reset to V1.0 Baseline", width="stretch"):
        st.session_state.active_strategy = BASELINE_STRATEGY.copy()
        st.session_state.ai_cache = {}
        st.rerun()

df = generate_synthetic_ohlcv(seed=int(seed), bars=200)
active = st.session_state.active_strategy

base_res = backtest_ma_crossover(
    df,
    fast_ma=active["fast_ma"],
    slow_ma=active["slow_ma"],
    max_drawdown_pct=RISK_LIMITS["max_drawdown_pct"],
)

cache_key = f"{int(seed)}|{active['version']}|{active['fast_ma']}|{active['slow_ma']}"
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

cand_res = backtest_ma_crossover(
    df,
    fast_ma=cand_strategy["fast_ma"],
    slow_ma=cand_strategy["slow_ma"],
    max_drawdown_pct=RISK_LIMITS["max_drawdown_pct"],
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
