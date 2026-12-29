import json
import os
import streamlit as st
from google import genai
from google.genai import types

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

def _call_gemini_json(prompt: str, model: str = "gemini-2.5-flash"):
    api_key = (os.getenv("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY", "")).strip()
    if not api_key:
        return None
    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.2,
        ),
    )
    return json.loads(resp.text)

def critic_agent(trades_df):
    if trades_df.empty:
        return {"status": "WAITING", "msg": "No completed trades yet to review."}
    win_rate = float((trades_df["pnl"] > 0).mean() * 100)
    avg_pnl = float(trades_df["pnl"].mean())
    base_msg = f"{len(trades_df)} trades | Win rate: {win_rate:.1f}% | Avg PnL: ${avg_pnl:.2f}"

    prompt = (
        "You are CRITIC in a paper-trading research desk. Summarize risk/whipsaw hypotheses "
        "without assuming causation. Return JSON: {\"hypothesis\": \"short string\"}. "
        f"Stats: {base_msg}. Recent trades: {trades_df.tail(5).to_dict(orient='records')}"
    )
    try:
        data = _call_gemini_json(prompt)
        if data and "hypothesis" in data:
            return {"status": "AI_REVIEWED", "msg": f"{base_msg} | AI: {data['hypothesis']}"}
    except Exception:
        pass
    return {"status": "DEMO_REVIEWED", "msg": base_msg}

def evolver_agent(strategy, trades_df=None):
    candidate = strategy.copy()
    default_fast = min(strategy["fast_ma"] + 2, 12)
    candidate["version"] = "V1.1"
    candidate["fast_ma"] = default_fast
    default_note = f"Propose fast_ma {strategy['fast_ma']} -> {default_fast} (demo fallback)."

    stats = ""
    if trades_df is not None and not trades_df.empty:
        stats = f"Trades: {len(trades_df)}, WinRate: {(trades_df['pnl'] > 0).mean()*100:.1f}%, AvgPnL: {trades_df['pnl'].mean():.2f}"

    prompt = (
        "You are EVOLVER. Propose ONE bounded change to fast_ma (integer between 3 and 12) "
        "and slow_ma (integer between 12 and 30, always > fast_ma). Never touch risk limits. "
        "Return JSON: {\"fast_ma\": int, \"slow_ma\": int, \"reason\": \"short string\"}. "
        f"Current: {strategy}. {stats}"
    )
    try:
        data = _call_gemini_json(prompt)
        if data:
            f_ma = max(3, min(12, int(data.get("fast_ma", default_fast))))
            s_ma = max(f_ma + 3, min(30, int(data.get("slow_ma", strategy["slow_ma"]))))
            candidate["fast_ma"] = f_ma
            candidate["slow_ma"] = s_ma
            reason = str(data.get("reason", "AI bounded MA adjustment"))[:120]
            return candidate, f"AI V1.1: MA({f_ma}/{s_ma}) — {reason}"
    except Exception:
        pass
    return candidate, default_note

def validator_agent(base_res, cand_res):
    passed = (cand_res["total_return_pct"] > base_res["total_return_pct"]) and (
        cand_res["max_drawdown_pct"] <= base_res["max_drawdown_pct"] + 2.0
    )
    verdict = "PASS (Ready for Human Approval)" if passed else "REJECT (Keep Baseline)"
    return {"passed": passed, "verdict": verdict}
