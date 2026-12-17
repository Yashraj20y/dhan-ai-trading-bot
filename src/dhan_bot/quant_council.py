"""7-Agent Quant Council & Liquidity Sweep Intelligence (inspired by Quant Pilot)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping, Sequence


def detect_session_utc(ts: int | None = None) -> str:
    """Return active global trading session for the given UTC timestamp."""
    dt = datetime.fromtimestamp(ts, tz=timezone.utc) if ts else datetime.now(timezone.utc)
    hour = dt.hour
    if 13 <= hour < 21:
        return "NEW_YORK"
    if 7 <= hour < 16:
        return "LONDON"
    if 0 <= hour < 8:
        return "ASIAN"
    return "OFF_HOURS"


def detect_liquidity_sweep(candles: Sequence[Any], atr: float) -> dict[str, Any]:
    """Detect stop-hunt liquidity sweep (wick beyond recent swing followed by close back inside)."""
    if len(candles) < 12 or atr <= 0:
        return {
            "detected": False,
            "side": "NONE",
            "level_name": "N/A",
            "level_price": 0.0,
            "displacement_ratio": 1.0,
        }
    hist = candles[-15:-2]
    recent = candles[-2:]
    prev_hi = max(float(c.high) for c in hist)
    prev_lo = min(float(c.low) for c in hist)
    bodies = [abs(float(c.close) - float(c.open)) for c in candles[-20:-1]]
    avg_body = max(sum(bodies) / max(len(bodies), 1), atr * 0.15)
    last = recent[-1]
    last_body = abs(float(last.close) - float(last.open))
    disp_ratio = round(last_body / max(avg_body, 1e-9), 2)

    # Bearish sweep: price wicked above prior swing high then closed back below it
    swept_high = any(float(c.high) > prev_hi for c in recent) and float(last.close) < prev_hi
    # Bullish sweep: price wicked below prior swing low then closed back above it
    swept_low = any(float(c.low) < prev_lo for c in recent) and float(last.close) > prev_lo

    if swept_low and not swept_high:
        return {
            "detected": True,
            "side": "BUY",
            "level_name": "Swing Low Liquidity",
            "level_price": round(prev_lo, 5),
            "displacement_ratio": disp_ratio,
        }
    if swept_high and not swept_low:
        return {
            "detected": True,
            "side": "SELL",
            "level_name": "Swing High Liquidity",
            "level_price": round(prev_hi, 5),
            "displacement_ratio": disp_ratio,
        }
    return {
        "detected": False,
        "side": "NONE",
        "level_name": "Range Equilibrium",
        "level_price": round((prev_hi + prev_lo) / 2.0, 5),
        "displacement_ratio": disp_ratio,
    }


def evaluate_quant_council(
    signal: Mapping[str, Any],
    candles: Sequence[Any] | None = None,
    protection_status: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run 7-Agent Quant Council evaluation on a scanned signal."""
    action = str(signal.get("action") or "WAIT").upper()
    sym = str(signal.get("symbol") or "")
    tf = str(signal.get("timeframe") or "1m")
    price = float(signal.get("price") or 0.0)
    entry = float(signal.get("entry_price") or price)
    sl = signal.get("stop_loss")
    t1 = signal.get("target_1")
    atr = float(signal.get("atr") or 0.0)
    adx = float(signal.get("adx") or 0.0)
    rsi = float(signal.get("rsi") or 50.0)
    vol_ratio = float(signal.get("volume_ratio") or 1.0)
    confidence = int(signal.get("confidence") or 50)
    htf_trend = str(signal.get("htf_trend") or "NEUTRAL")
    regime = str(signal.get("market_regime") or "Unknown")
    sup = signal.get("support_level")
    res = signal.get("resistance_level")
    setup_cnt = int(signal.get("historical_setup_count") or 0)
    win_rate = signal.get("historical_win_rate")
    tp3_hits = int(signal.get("historical_tp3_hits") or 0)
    sl_hits = int(signal.get("historical_sl_hits") or 0)

    sweep = detect_liquidity_sweep(candles or [], atr)
    session = detect_session_utc()

    rr = 0.0
    if sl is not None and t1 is not None and entry > 0:
        risk = abs(entry - float(sl))
        reward = abs(float(t1) - entry)
        if risk > 0:
            rr = round(reward / risk, 2)

    prot_blocked = bool(protection_status and protection_status.get("blocked"))
    prot_reason = str((protection_status or {}).get("reason") or "All Freqtrade guards clear")

    htf_ok = (
        action == "WAIT"
        or (action == "BUY" and "BEAR" not in htf_trend.upper())
        or (action == "SELL" and "BULL" not in htf_trend.upper())
    )
    rr_ok = action == "WAIT" or rr >= 1.25
    adx_ok = adx >= 16.0 or sweep["detected"]
    session_ok = session in ("LONDON", "NEW_YORK", "ASIAN")

    # 7 Agents
    scout_ok = vol_ratio >= 0.75 and session_ok
    cartographer_ok = sup is not None and res is not None
    hunter_ok = sweep["detected"] or vol_ratio >= 1.2 or abs(sweep["displacement_ratio"]) >= 1.15
    analyst_ok = confidence >= 65 and adx_ok
    guardian_ok = (not prot_blocked) and rr_ok and htf_ok
    executioner_ok = action in ("BUY", "SELL") and sl is not None and t1 is not None and guardian_ok
    chronicler_ok = win_rate is None or float(win_rate) >= 40.0 or setup_cnt == 0

    agents = [
        {
            "name": "Scout",
            "role": "Session & Feed",
            "status": "ok" if scout_ok else "warn",
            "score": 85 if scout_ok else 55,
            "summary": f"{session} | Vol {vol_ratio:.2f}x",
            "detail": f"{sym} ({tf}) active in {session} session.",
        },
        {
            "name": "Cartographer",
            "role": "Liquidity Map",
            "status": "ok" if cartographer_ok else "skip",
            "score": 88 if cartographer_ok else 50,
            "summary": f"S:{sup} / R:{res}",
            "detail": f"Key structure mapped at {sweep['level_name']} ({sweep['level_price']}).",
        },
        {
            "name": "Hunter",
            "role": "Sweep & Break",
            "status": "ok" if hunter_ok else "skip",
            "score": 90 if sweep["detected"] else (76 if hunter_ok else 48),
            "summary": f"{'Sweep ' + sweep['side'] if sweep['detected'] else 'Momentum'} ({sweep['displacement_ratio']}x)",
            "detail": f"Displacement {sweep['displacement_ratio']}x avg body; vol {vol_ratio:.2f}x.",
        },
        {
            "name": "Analyst",
            "role": "Regime & Score",
            "status": "ok" if analyst_ok else ("warn" if confidence >= 55 else "skip"),
            "score": confidence,
            "summary": f"{action} {confidence}% | ADX {adx:.1f}",
            "detail": f"{regime} | RSI {rsi:.1f} | HTF {htf_trend}.",
        },
        {
            "name": "Guardian",
            "role": "AEGIS & Freqtrade",
            "status": "veto" if not guardian_ok else "ok",
            "score": 95 if guardian_ok else 20,
            "summary": "CLEAR" if guardian_ok else "VETO",
            "detail": prot_reason if prot_blocked else (f"RR 1:{rr:.2f} | HTF {'Aligned' if htf_ok else 'Conflict'}"),
        },
        {
            "name": "Executioner",
            "role": "Order Ladder",
            "status": "ok" if executioner_ok else "skip",
            "score": 90 if executioner_ok else 40,
            "summary": f"{action} @ {entry}" if executioner_ok else "Standby",
            "detail": f"SL {sl} | T1 {t1}" if executioner_ok else "Waiting for valid entry setup.",
        },
        {
            "name": "Chronicler",
            "role": "Setup Memory",
            "status": "ok" if chronicler_ok else "warn",
            "score": int(win_rate) if win_rate is not None else 65,
            "summary": f"{setup_cnt}x | WR {win_rate}%" if win_rate is not None else f"{setup_cnt}x setups",
            "detail": f"TP3: {tp3_hits} | SL: {sl_hits}",
        },
    ]

    why_this_trade = [
        {
            "label": "Liquidity / Structure",
            "ok": sweep["detected"] or cartographer_ok,
            "detail": f"{sweep['level_name']} @ {sweep['level_price']}" if sweep["detected"] else f"S:{sup} / R:{res}",
        },
        {
            "label": "Displacement & Volume",
            "ok": hunter_ok,
            "detail": f"{sweep['displacement_ratio']}x body | Vol {vol_ratio:.2f}x",
        },
        {
            "label": "Higher-TF Trend",
            "ok": htf_ok,
            "detail": htf_trend,
        },
        {
            "label": "Session & Regime",
            "ok": scout_ok,
            "detail": f"{session} | {regime}",
        },
        {
            "label": "Risk:Reward >= 1:1.25",
            "ok": rr_ok,
            "detail": f"1:{rr:.2f}" if rr > 0 else "No active trade",
        },
        {
            "label": "Guardian & Protections",
            "ok": guardian_ok,
            "detail": "All AEGIS + Freqtrade checks passed" if guardian_ok else prot_reason,
        },
    ]

    if prot_blocked or (action in ("BUY", "SELL") and not guardian_ok):
        consensus = "VETOED"
    elif action in ("BUY", "SELL") and guardian_ok and analyst_ok:
        consensus = "APPROVED"
    elif action in ("BUY", "SELL"):
        consensus = "CAUTION"
    else:
        consensus = "STANDBY"

    ok_count = sum(1 for a in agents if a["status"] == "ok")
    consensus_score = round((ok_count / len(agents)) * 100.0, 1)

    return {
        "consensus": consensus,
        "consensus_score": consensus_score,
        "session": session,
        "rr": rr,
        "liquidity_sweep": sweep,
        "agents": agents,
        "why_this_trade": why_this_trade,
    }
