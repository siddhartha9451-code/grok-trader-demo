 import json
import os
import time
import streamlit as st
from google import genai
from google.genai import types


MODEL_CANDIDATES = [
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-1.5-flash",
]


def scout_agent(df):
    if df.isnull().any().any():
        return {"status": "WARN", "msg": "Missing values detected in market data."}
    return {"status": "OK", "msg": f"Validated {len(df)} OHLCV candles. Ready for setup."}


def trader_agent(strategy):
    return {
        "status": "ACTIVE",
        "msg": f"Monitoring MA({strategy['fast_ma']}/{strategy['slow_ma']}) crossover.",
    }


def risk_agent(risk_limits, rejected_count):
    return {
        "status": "GUARDING",
        "msg": f"Max DD: {risk_limits['max_drawdown_pct']*100:.0f}% | Blocked orders: {rejected_count}",
    }


def _get_api_key() -> str:
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        return str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    except Exception:
        return ""


def _discover_gemini_models(client: genai.Client) -> list[str]:
    discovered = []
    try:
        for m in client.models.list():
            name = getattr(m, "name", "") or ""
            clean = name.replace("models/", "").strip()
            if "gemini" in clean.lower() and clean not in discovered:
                discovered.append(clean)
    except Exception:
        pass
    return discovered[:5]


def _is_retryable_err(exc: Exception) -> bool:
    msg = str(exc).upper()
    return any(
        token in msg
        for token in (
            "404",
            "NOT_FOUND",
            "429",
            "RESOURCE_EXHAUSTED",
            "500",
            "502",
            "503",
            "504",
            "UNAVAILABLE",
            "OVERLOADED",
            "DEADLINE_EXCEEDED",
        )
    )


def _call_gemini_json(prompt: str, model: str | None = None):
    api_key = _get_api_key()
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY in env or Streamlit secrets")

    client = genai.Client(api_key=api_key)
    models_to_try = [model] if model else list(MODEL_CANDIDATES)

    for m in _discover_gemini_models(client):
        if m not in models_to_try:
            models_to_try.append(m)

    last_err = None
    for m in models_to_try:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=m,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.2,
                    ),
                )
                raw = (resp.text or "").strip()
                if not raw:
                    raise RuntimeError("Empty response from Gemini API")
                return json.loads(raw)
            except Exception as exc:
                last_err = exc
                if _is_retryable_err(exc):
                    if attempt == 0 and (
                        "503" in str(exc) or "UNAVAILABLE" in str(exc) or "429" in str(exc)
                    ):
                        time.sleep(0.8)
                        continue
                    break
                raise

    raise last_err or RuntimeError("No supported Gemini model responded")


def _short_err(exc: Exception) -> str:
    first_line = str(exc).splitlines()[0] if str(exc) else exc.__class__.__name__
    return first_line[:95]


def _unwrap_hypothesis_text(val) -> str:
    if isinstance(val, dict):
        for k in ("hypothesis", "summary", "analysis", "note", "risk", "review", "observation"):
            if val.get(k):
                return _unwrap_hypothesis_text(val[k])
        return " ".join(str(v).strip() for v in val.values() if v)
    if isinstance(val, list):
        return "; ".join(_unwrap_hypothesis_text(x) for x in val if x)
    s = str(val or "").strip()
    if s.startswith("{") and "hypothesis" in s:
        try:
            parsed = json.loads(s.replace("'", '"'))
            return _unwrap_hypothesis_text(parsed)
        except Exception:
            pass
    return s


def critic_agent(trades_df):
    if trades_df.empty:
        return {"status": "WAITING", "msg": "No completed trades yet to review."}

    win_rate = float((trades_df["pnl"] > 0).mean() * 100)
    avg_pnl = float(trades_df["pnl"].mean())
    base_msg = f"{len(trades_df)} trades | Win rate: {win_rate:.1f}% | Avg PnL: ${avg_pnl:.2f}"

    prompt = (
        "You are CRITIC in a paper-trading research desk. Summarize risk/whipsaw hypotheses "
        'without assuming causation. Return JSON: {"hypothesis": "short string"}. '
        f"Stats: {base_msg}. Recent trades: {trades_df.tail(5).to_dict(orient='records')}"
    )
    try:
        data = _call_gemini_json(prompt)
        hyp = _unwrap_hypothesis_text(data)
        if hyp:
            return {"status": "AI_REVIEWED", "msg": f"{base_msg} | AI: {hyp[:240]}"}
        return {"status": "DEMO_REVIEWED", "msg": f"{base_msg} | err: Invalid JSON schema"}
    except Exception as exc:
        return {"status": "DEMO_REVIEWED", "msg": f"{base_msg} | err: {_short_err(exc)}"}


def evolver_agent(strategy, trades_df=None):
    candidate = strategy.copy()
    default_fast = min(strategy["fast_ma"] + 2, 12)
    candidate["version"] = "V1.1"
    candidate["fast_ma"] = default_fast
    default_note = f"Propose fast_ma {strategy['fast_ma']} -> {default_fast} (demo fallback)."

    stats = ""
    if trades_df is not None and not trades_df.empty:
        win_rate = float((trades_df["pnl"] > 0).mean() * 100)
        avg_pnl = float(trades_df["pnl"].mean())
        stats = f"Trades: {len(trades_df)}, WinRate: {win_rate:.1f}%, AvgPnL: {avg_pnl:.2f}"

    prompt = (
        "You are EVOLVER. Propose ONE bounded change to fast_ma (integer between 3 and 12) "
        "and slow_ma (integer between 12 and 30, always > fast_ma). Never touch risk limits. "
        'Return JSON: {"fast_ma": int, "slow_ma": int, "reason": "short string"}. '
        f"Current: {strategy}. {stats}"
    )
    try:
        data = _call_gemini_json(prompt)
        if isinstance(data, dict):
            f_ma = max(3, min(12, int(data.get("fast_ma", default_fast))))
            s_ma = max(f_ma + 3, min(30, int(data.get("slow_ma", strategy["slow_ma"]))))
            candidate["fast_ma"] = f_ma
            candidate["slow_ma"] = s_ma
            reason = str(data.get("reason", "AI bounded MA adjustment")).strip()[:120]
            return candidate, f"AI V1.1: MA({f_ma}/{s_ma}) — {reason}"
        return candidate, f"{default_note} [Invalid JSON schema]"
    except Exception as exc:
        return candidate, f"{default_note} [{_short_err(exc)}]"


def validator_agent(base_res, cand_res):
    passed = (cand_res["total_return_pct"] > base_res["total_return_pct"]) and (
        cand_res["max_drawdown_pct"] <= base_res["max_drawdown_pct"] + 2.0
    )
    verdict = "PASS (Ready for Human Approval)" if passed else "REJECT (Keep Baseline)"
    return {"passed": passed, "verdict": verdict}
    
