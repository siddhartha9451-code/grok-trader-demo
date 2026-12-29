import streamlit as st
from config import RISK_LIMITS, BASELINE_STRATEGY
from broker import generate_synthetic_data, run_paper_backtest
from agents import (
    scout_agent, trader_agent, risk_agent,
    critic_agent, evolver_agent, validator_agent
)

st.set_page_config(page_title="6-Agent AI Trader (Demo)", layout="wide")

# Cream, Black & Orange Theme CSS
st.markdown("""
<style>
.stApp { background-color: #FAF6F0; color: #1A1A1A; }
.card {
    background-color: #FFFFFF;
    border: 2px solid #1A1A1A;
    border-left: 6px solid #FF6B00;
    padding: 12px;
    border-radius: 6px;
    margin-bottom: 10px;
}
</style>
""", unsafe_allow_html=True)

st.title("6-Agent Trading Research Desk (Offline Demo Mode)")
st.caption("Synthetic data • Zero API cost • Paper trading only • No live keys")

if "active_strategy" not in st.session_state:
    st.session_state.active_strategy = BASELINE_STRATEGY.copy()

# Sidebar Controls (Human Operator)
st.sidebar.header("Operator Controls")
seed = st.sidebar.number_input("Synthetic Data Seed", value=42, step=1)
if st.sidebar.button("Reset to V1.0 Baseline"):
    st.session_state.active_strategy = BASELINE_STRATEGY.copy()

df = generate_synthetic_data(seed=int(seed))
base_res = run_paper_backtest(df, st.session_state.active_strategy, RISK_LIMITS)
cand_strategy, evo_note = evolver_agent(st.session_state.active_strategy)
cand_res = run_paper_backtest(df, cand_strategy, RISK_LIMITS)
val_res = validator_agent(base_res, cand_res)

# 6 Agent Cards
st.subheader("The Six Agents")
c1, c2, c3 = st.columns(3)
c4, c5, c6 = st.columns(3)

agents_ui = [
    (c1, "SCOUT", scout_agent(df)["msg"]),
    (c2, "TRADER", trader_agent(st.session_state.active_strategy)["msg"]),
    (c3, "RISK", risk_agent(RISK_LIMITS, len(base_res["rejected"]))["msg"]),
    (c4, "CRITIC", critic_agent(base_res["trades"])["msg"]),
    (c5, "EVOLVER", evo_note),
    (c6, "VALIDATOR", val_res["verdict"]),
]

for col, title, text in agents_ui:
    with col:
        st.markdown(f'<div class="card"><b>{title}</b><br>{text}</div>', unsafe_allow_html=True)

# Metrics & Chart
st.subheader(f"Paper Equity Curve — Active: {st.session_state.active_strategy['version']}")
m1, m2, m3 = st.columns(3)
m1.metric("Final Equity", f"${base_res['final_equity']:,.2f}")
m2.metric("Net Return", f"{base_res['total_return_pct']}%")
m3.metric("Max Drawdown", f"{base_res['max_drawdown_pct']}%")
st.line_chart(base_res["equity_curve"].set_index("timestamp")["equity"])

# Human Approval Gate
st.subheader("Strategy Approval Queue")
st.write(f"**Candidate ({cand_strategy['version']}) Return:** {cand_res['total_return_pct']}% | **Max DD:** {cand_res['max_drawdown_pct']}%")
if val_res["passed"]:
    if st.button("Approve & Promote Candidate to Paper Mode"):
        st.session_state.active_strategy = cand_strategy
        st.success("Candidate promoted to paper mode!")
        st.rerun()
else:
    st.info("Validator rejected the candidate. Keeping current baseline.")

# Trade Journal
st.subheader("Simulated Trade Journal")
if not base_res["trades"].empty:
    st.dataframe(base_res["trades"], use_container_width=True)
else:
    st.write("No completed trades in this window.")
