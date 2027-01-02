"""QuantBots Mobile Dashboard API routes (markets, derivs, news, orders, agents, AI chat)."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import secrets
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from .deeepr_ai import apply_custom_strategy_signal, apply_yash_v2_strategy_signal, calibrate_custom_levels
from .dhan_client import Candle, PublicNSEFeed, _TIMEFRAME_SECONDS
from .market_intelligence import analyze_market_intelligence
from .scanner import (
    ScanSignal,
    analyze_symbol,
    compute_adx,
    compute_atr,
    compute_ema,
    compute_rsi,
    price_precision,
)

PAIR_MAP: dict[str, tuple[str, str, str, str]] = {
    "BTC/USDT": ("BTC-USD", "Bitcoin", "BTC-USD", "CRYPTO"),
    "ETH/USDT": ("ETH-USD", "Ethereum", "ETH-USD", "CRYPTO"),
    "SOL/USDT": ("SOL-USD", "Solana", "SOL-USD", "CRYPTO"),
    "AVAX/USDT": ("AVAX-USD", "Avalanche", "AVAX-USD", "CRYPTO"),
    "NIFTY 50": ("NIFTY", "NIFTY 50", "^NSEI", "INDEX"),
    "XAU/USD": ("XAUUSD", "Gold", "GC=F", "COMMODITY"),
    "EUR/USD": ("EURUSD", "EUR/USD", "EURUSD=X", "FX"),
    "GBP/USD": ("GBPUSD", "GBP/USD", "GBPUSD=X", "FX"),
    "USD/JPY": ("USDJPY", "USD/JPY", "JPY=X", "FX"),
}

BINANCE_MAP: dict[str, str] = {
    "BTC/USDT": "BTCUSDT",
    "ETH/USDT": "ETHUSDT",
    "SOL/USDT": "SOLUSDT",
    "AVAX/USDT": "AVAXUSDT",
}

DEFAULT_AGENTS: list[dict[str, Any]] = [
    {"id": "yash-custom", "name": "YASH Strategy (Custom)", "pair": "ALL (1m)", "tf": "1m", "condition": "", "active": True, "winRate": 80, "pnl": 640.00, "trades": 18},
    {"id": "yash-2", "name": "Yash Strategy V2", "pair": "ALL (1m)", "tf": "1m", "condition": "Yash V2 Trend Engine: EMA(9,21,50), ADX > 16, MACD, VWAP; Auto Pinpoint Entry/SL/TP1-3, Pullback Immunity", "active": False, "winRate": 78, "pnl": 385.00, "trades": 14},
    {"id": "trend-1", "name": "EMA Trend Follower", "pair": "BTC/USDT", "tf": "1m", "condition": "BUY & SELL when EMA(9,21), RSI < 70, ADX > 18, MACD; SL 1.5x ATR, TP 2.5x ATR", "active": True, "winRate": 68, "pnl": 412.50, "trades": 29},
    {"id": "rev-2", "name": "SMC OrderBlock Sniper", "pair": "ETH/USDT", "tf": "15m", "condition": "BUY & SELL when EMA(9,21), RSI < 72, ADX > 14, order block fvg wyckoff; SL 1.5x ATR, TP 2.5x ATR", "active": True, "winRate": 74, "pnl": 289.10, "trades": 41},
    {"id": "break-3", "name": "ADX Momentum Scalper", "pair": "SOL/USDT", "tf": "1m", "condition": "BUY & SELL when EMA(5,13), RSI < 74, ADX > 20, vwap; SL 1.5x ATR, TP 2.5x ATR", "active": False, "winRate": 61, "pnl": 94.20, "trades": 18},
    {"id": "mean-4", "name": "Bollinger Mean Reversion", "pair": "XAU/USD", "tf": "5m", "condition": "BUY & SELL when EMA(9,21), RSI < 68, ADX > 14, bollinger stoch; SL 1.5x ATR, TP 2.5x ATR", "active": False, "winRate": 66, "pnl": 195.40, "trades": 22},
]


def resolve_qb_pair(pair: str) -> tuple[str, str, str, str]:
    """Map a QuantBots UI pair (e.g. BTC/USDT) to (symbol, display_name, yahoo_symbol, segment)."""
    raw = (pair or "BTC/USDT").strip().upper()
    if raw in PAIR_MAP:
        return PAIR_MAP[raw]
    for k, v in PAIR_MAP.items():
        if v[0] == raw or v[2] == raw:
            return v
    if "/" in raw:
        base = raw.split("/", 1)[0]
        return (f"{base}-USD", base, f"{base}-USD", "CRYPTO")
    return (raw, raw, raw, "CRYPTO")


def _tf_norm(tf: str) -> str:
    t = (tf or "5m").strip().lower()
    return t if t in ("1m", "5m", "15m", "1h") else "5m"


async def fetch_qb_candles(feed: PublicNSEFeed, pair: str, tf: str) -> tuple[tuple[str, str, str, str], list[Candle]]:
    meta = resolve_qb_pair(pair)
    _, _, ysym, _ = meta
    tf_n = _tf_norm(tf)
    bars = await feed.fetch_candles(ysym, timeframe=tf_n)
    if bars:
        try:
            tick = await feed.fetch_live_tick(ysym, timeframe=tf_n)
            if tick is not None and tick.close > 0:
                bars = list(bars)
                last = bars[-1]
                recent = bars[-10:]
                avg_rng = sum(max(1e-9, b.high - b.low) for b in recent) / len(recent)
                pct_cap = 0.0018 if tf_n in ("1m", "1") else 0.006
                wick_cap = 0.0014 if tf_n in ("1m", "1") else 0.0045
                max_jump = max(avg_rng * 3.5, last.close * pct_cap)
                max_wick = max(avg_rng * 3.2, last.close * wick_cap)
                if abs(tick.close - last.close) <= max_jump:
                    if tick.ts == last.ts:
                        use_open = tick.open if (tick.open > 0 and abs(tick.open - last.open) <= last.close * 0.008) else last.open
                        body_hi = max(use_open, tick.close)
                        body_lo = min(use_open, tick.close)
                        safe_hi = tick.high if (tick.high - body_hi) <= max_wick else body_hi
                        safe_lo = tick.low if (body_lo - tick.low) <= max_wick else body_lo
                        bars[-1] = Candle(
                            ts=last.ts,
                            open=use_open,
                            high=max(body_hi, safe_hi, last.high if (last.high - body_hi) <= max_wick else body_hi),
                            low=min(body_lo, safe_lo, last.low if (body_lo - last.low) <= max_wick else body_lo),
                            close=tick.close,
                            volume=max(last.volume, tick.volume),
                        )
                    elif tick.ts > last.ts:
                        use_open = tick.open if (tick.open > 0 and abs(tick.open - last.close) <= max_jump) else last.close
                        body_hi = max(use_open, tick.close)
                        body_lo = min(use_open, tick.close)
                        safe_hi = tick.high if (tick.high - body_hi) <= max_wick else body_hi
                        safe_lo = tick.low if (body_lo - tick.low) <= max_wick else body_lo
                        bars.append(
                            Candle(
                                ts=tick.ts,
                                open=use_open,
                                high=max(body_hi, safe_hi),
                                low=min(body_lo, safe_lo),
                                close=tick.close,
                                volume=tick.volume,
                            )
                        )
        except Exception:
            pass
    return meta, bars


def register_quantbots_routes(
    app: FastAPI,
    *,
    cfg: Any,
    feed: PublicNSEFeed,
    store: Any,
    memory: Any = None,
    notifier: Any = None,
    require_pin: Any,
    sign_session: Any,
    effective_pin: Any,
) -> None:
    """Attach QuantBots mobile dashboard API endpoints onto the FastAPI app."""
    agents_file = Path(getattr(cfg, "data_dir", "data")) / "qb_agents.json"

    def _load_agents() -> list[dict[str, Any]]:
        default_by_id = {str(a["id"]): dict(a) for a in DEFAULT_AGENTS}
        try:
            if agents_file.exists():
                raw = json.loads(agents_file.read_text(encoding="utf-8"))
                if isinstance(raw, list) and raw:
                    seen: set[str] = set()
                    merged: list[dict[str, Any]] = []
                    for item in raw:
                        if not isinstance(item, dict) or not item.get("id"):
                            continue
                        aid = str(item["id"])
                        seen.add(aid)
                        base_def = default_by_id.get(aid)
                        if base_def:
                            if aid == "yash-2":
                                if item.get("name") == "Yash Strategy 2":
                                    item = {**item, "name": base_def["name"]}
                                if "Yash V2 Trend Engine" not in str(item.get("condition") or ""):
                                    item = {**item, "condition": base_def["condition"]}
                            if not str(item.get("condition") or "").strip() and base_def.get("condition"):
                                item = {**item, "condition": base_def["condition"]}
                            if "trades" not in item and "trades" in base_def:
                                item = {**item, "trades": base_def["trades"]}
                        merged.append(item)
                    for a in DEFAULT_AGENTS:
                        if str(a["id"]) not in seen:
                            merged.append(dict(a))
                    return merged
        except Exception:
            pass
        return [dict(a) for a in DEFAULT_AGENTS]

    def _save_agents() -> None:
        try:
            agents_file.parent.mkdir(parents=True, exist_ok=True)
            agents_file.write_text(json.dumps(app.state.qb_agents, indent=2), encoding="utf-8")
        except Exception:
            pass

    if not hasattr(app.state, "qb_agents"):
        app.state.qb_agents = _load_agents()
    signals_file = Path(getattr(cfg, "data_dir", "data")) / "qb_active_signals.json"

    def _load_active_signals() -> dict[tuple[str, str], dict[str, Any]]:
        try:
            if signals_file.exists():
                raw = json.loads(signals_file.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    out: dict[tuple[str, str], dict[str, Any]] = {}
                    for k, v in raw.items():
                        if "|" in k and isinstance(v, dict):
                            p, t = k.split("|", 1)
                            out[(p, t)] = v
                    return out
        except Exception:
            pass
        return {}

    def _save_active_signals() -> None:
        try:
            signals_file.parent.mkdir(parents=True, exist_ok=True)
            ser = {f"{k[0]}|{k[1]}": v for k, v in active_signals.items()}
            signals_file.write_text(json.dumps(ser, indent=2), encoding="utf-8")
        except Exception:
            pass

    news_cache: dict[str, Any] = {"ts": 0.0, "items": []}
    unlock_failures: dict[str, tuple[int, float]] = {}
    pending_otp: dict[str, tuple[str, float]] = {}
    active_signals: dict[tuple[str, str], dict[str, Any]] = _load_active_signals()
    sl_cooldown_until: dict[tuple[str, str], int] = {}
    last_scan_state: dict[tuple[str, str], tuple[str, int]] = {
        k: ("BUY" if v.get("side") == "LONG" else "SELL", int(v.get("last_bar_ts") or 0))
        for k, v in active_signals.items()
        if v.get("side") in ("LONG", "SHORT")
    }
    watch_file = Path(getattr(cfg, "data_dir", "data")) / "qb_auto_watch.json"

    def _load_watch() -> dict[str, Any]:
        try:
            if watch_file.exists():
                raw = json.loads(watch_file.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    return {
                        "active": bool(raw.get("active", False)),
                        "pair": str(raw.get("pair") or "BTC/USDT"),
                        "tf": _tf_norm(str(raw.get("tf") or "1m")),
                    }
        except Exception:
            pass
        return {"active": False, "pair": "BTC/USDT", "tf": _tf_norm(getattr(cfg, "scan_timeframe", "1m"))}

    def _save_watch() -> None:
        try:
            watch_file.parent.mkdir(parents=True, exist_ok=True)
            watch_file.write_text(json.dumps(app.state.qb_watch_state, indent=2), encoding="utf-8")
        except Exception:
            pass

    app.state.qb_watch_state = _load_watch()
    _tg_tasks: set[asyncio.Task[Any]] = set()

    def _fire_telegram(text: str) -> None:
        if notifier is not None and getattr(notifier, "is_configured", False):
            async def _deliver() -> None:
                try:
                    await notifier.send_message(text)
                except Exception:
                    pass

            task = asyncio.create_task(_deliver())
            _tg_tasks.add(task)
            task.add_done_callback(_tg_tasks.discard)

    alert_feed: list[dict[str, str]] = []
    app.state.qb_active_signals = active_signals

    def _reset_qb_signals(sym_u: str | None = None) -> None:
        if sym_u:
            target = sym_u.strip().upper()
            for ak in [k for k in active_signals if k[0].replace("/", "").upper() == target or k[0].upper() == target]:
                active_signals.pop(ak, None)
            for lk in [k for k in last_scan_state if k[0].replace("/", "").upper() == target or k[0].upper() == target]:
                last_scan_state.pop(lk, None)
            for ck in [k for k in sl_cooldown_until if k[0].replace("/", "").upper() == target or k[0].upper() == target]:
                sl_cooldown_until.pop(ck, None)
        else:
            active_signals.clear()
            last_scan_state.clear()
            sl_cooldown_until.clear()
        _save_active_signals()

    app.state.qb_reset_signals = _reset_qb_signals

    def _push_alert(title: str, detail: str, kind: str = "info") -> None:
        alert_feed.insert(0, {
            "time": datetime.now().strftime("%H:%M:%S"),
            "title": title,
            "detail": detail,
            "kind": kind,
        })
        if len(alert_feed) > 25:
            alert_feed.pop()

    @app.post("/api/dashboard/unlock")
    async def dashboard_unlock(request: Request) -> JSONResponse:
        client_ip = request.client.host if request.client else "unknown"
        now = time.time()
        fails, blocked_until = unlock_failures.get(client_ip, (0, 0.0))
        if blocked_until > now:
            wait_s = int(blocked_until - now) + 1
            raise HTTPException(status_code=429, detail=f"Too many failed attempts. Try again in {wait_s}s.")
        body = await request.json()
        password = str(body.get("password") or "").strip()
        otp = str(body.get("otp") or "").strip()
        expected = (effective_pin() or os.getenv("QUANTBOTS_PASSWORD", "")).strip()
        if not expected or not hmac.compare_digest(password.encode("utf-8"), expected.encode("utf-8")):
            fails += 1
            unlock_failures[client_ip] = (fails, now + 300.0 if fails >= 5 else 0.0)
            raise HTTPException(status_code=401, detail="Invalid terminal password.")

        verify_tok = (getattr(cfg, "telegram_verify_bot_token", "") or os.getenv("TELEGRAM_VERIFY_BOT_TOKEN", "")).strip()
        verify_chat = (getattr(cfg, "telegram_verify_chat_id", "") or os.getenv("TELEGRAM_VERIFY_CHAT_ID", "")).strip()
        if verify_tok:
            tg_token, tg_chat = verify_tok, verify_chat
        else:
            tg_token = (getattr(cfg, "telegram_bot_token", "") or os.getenv("TELEGRAM_BOT_TOKEN", "")).strip()
            tg_chat = (getattr(cfg, "telegram_chat_id", "") or os.getenv("TELEGRAM_CHAT_ID", "")).strip()
        if tg_token and tg_chat:
            if not otp:
                code = f"{secrets.randbelow(900000) + 100000}"
                pending_otp[client_ip] = (hashlib.sha256(code.encode("utf-8")).hexdigest(), now + 300.0)
                try:
                    async with httpx.AsyncClient(timeout=6.0) as client:
                        msg_text = f"🔐 QuantBots Verification Code: {code}\nValid for 5 minutes."
                        tg_res = await client.post(
                            f"https://api.telegram.org/bot{tg_token}/sendMessage",
                            json={"chat_id": tg_chat, "text": msg_text},
                        )
                        if tg_res.status_code != 200:
                            upd = await client.get(f"https://api.telegram.org/bot{tg_token}/getUpdates")
                            found_cid = None
                            if upd.status_code == 200:
                                for u in reversed(upd.json().get("result") or []):
                                    c_obj = (u.get("message") or u.get("edited_message") or u.get("my_chat_member") or {}).get("chat")
                                    if c_obj and c_obj.get("id"):
                                        found_cid = str(c_obj["id"])
                                        break
                            if found_cid:
                                tg_res2 = await client.post(
                                    f"https://api.telegram.org/bot{tg_token}/sendMessage",
                                    json={"chat_id": found_cid, "text": msg_text},
                                )
                                if tg_res2.status_code == 200:
                                    cfg.telegram_chat_id = found_cid
                                    tg_res = tg_res2
                        if tg_res.status_code != 200:
                            me_res = await client.get(f"https://api.telegram.org/bot{tg_token}/getMe")
                            uname = ((me_res.json().get("result") or {}).get("username") or "your_bot") if me_res.status_code == 200 else "your_bot"
                            raise HTTPException(
                                status_code=400,
                                detail=f"Open @{uname} on Telegram and press Start (/start) first, then try again.",
                            )
                except HTTPException:
                    raise
                except Exception as exc:
                    raise HTTPException(status_code=502, detail=f"Telegram OTP error: {exc}") from exc
                return JSONResponse({"unlocked": False, "otp_required": True, "message": "Verification code sent to Telegram."})

            stored = pending_otp.get(client_ip)
            otp_hash = hashlib.sha256(otp.encode("utf-8")).hexdigest()
            if not stored or stored[1] <= now or not hmac.compare_digest(otp_hash, stored[0]):
                fails += 1
                unlock_failures[client_ip] = (fails, now + 300.0 if fails >= 5 else 0.0)
                raise HTTPException(status_code=401, detail="Invalid or expired Telegram verification code.")
            pending_otp.pop(client_ip, None)

        unlock_failures.pop(client_ip, None)
        resp = JSONResponse({"unlocked": True, "paper_mode": cfg.trading_mode != "live"})
        resp.set_cookie("dhan_session", sign_session("quantbots-user"), httponly=True, samesite="lax", max_age=86400 * 7)
        return resp

    @app.get("/api/markets", dependencies=[Depends(require_pin)])
    async def qb_markets() -> dict[str, Any]:
        pairs = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "XAU/USD", "EUR/USD", "GBP/USD", "USD/JPY", "AVAX/USDT", "NIFTY 50"]

        async def _load_one(p: str) -> tuple[str, dict[str, Any]]:
            try:
                _, bars = await fetch_qb_candles(feed, p, "5m")
                if bars:
                    op = bars[0].open
                    px = bars[-1].close
                    chg = ((px - op) / op * 100.0) if op else 0.0
                    meta = resolve_qb_pair(p)
                    m_closed = PublicNSEFeed._is_market_closed(meta[2], bars, 300)
                    return p, {"price": px, "open": op, "change_pct": round(chg, 2), "volBase": 0.0025, "market_closed": m_closed}
            except Exception:
                pass
            return p, {"price": 0.0, "open": 0.0, "change_pct": 0.0, "volBase": 0.0025}

        results = await asyncio.gather(*(_load_one(p) for p in pairs))
        return {"markets": dict(results), "paper_mode": cfg.trading_mode != "live"}

    @app.get("/api/qb/candles", dependencies=[Depends(require_pin)])
    async def qb_candles(pair: str = Query(default="BTC/USDT"), tf: str = Query(default="5m")) -> dict[str, Any]:
        meta, bars = await fetch_qb_candles(feed, pair, tf)
        if not bars:
            raise HTTPException(status_code=503, detail=f"Candles unavailable for {pair}")
        tail = bars[-180:]
        ohlcv = [
            {
                "t": datetime.fromtimestamp(c.ts).strftime("%H:%M"),
                "ts": c.ts,
                "o": c.open,
                "h": c.high,
                "l": c.low,
                "c": c.close,
                "v": c.volume,
            }
            for c in tail
        ]
        tf_n = _tf_norm(tf)
        step = _TIMEFRAME_SECONDS.get(tf_n, 300)
        m_closed = PublicNSEFeed._is_market_closed(meta[2], tail, step)
        return {
            "pair": pair,
            "symbol": meta[0],
            "tf": tf_n,
            "price": tail[-1].close,
            "open": tail[0].open,
            "market_closed": m_closed,
            "market_status": "CLOSED" if m_closed else "OPEN",
            "ohlcv": ohlcv,
        }

    async def _safe_micro(ysym: str, tf_n: str) -> dict[str, Any]:
        if hasattr(feed, "fetch_market_microstructure"):
            try:
                return await asyncio.wait_for(feed.fetch_market_microstructure(ysym, timeframe=tf_n), timeout=3.5)
            except Exception:
                pass
        return {}

    async def _scan_one_pair(pair: str, tf: str = "1m", track_only: bool = False) -> dict[str, Any]:
        meta, bars = await fetch_qb_candles(feed, pair, tf)
        if len(bars) < 35:
            raise HTTPException(status_code=503, detail=f"Insufficient bars for {pair}")
        sym, name, ysym, seg = meta
        tf_n = _tf_norm(tf)
        act_key = (pair, tf_n)
        if track_only and active_signals.get(act_key) is None:
            return {
                "pair": pair,
                "tf": tf_n,
                "action": "WAIT",
                "side": "WAIT",
                "trend_alert": "",
                "entry": None,
                "sl": None,
                "tp": None,
                "tp1": None,
                "tp2": None,
                "tp3": None,
                "recent_alerts": alert_feed[:8],
                "reason": "Auto-Scan OFF — waiting for manual scan",
            }
        eval_bars = bars[:-1] if len(bars) >= 36 else bars
        sig: ScanSignal = analyze_symbol(sym, name, tf_n, eval_bars, source="nse_public", dhan_segment=seg)
        micro = await _safe_micro(ysym, tf_n)
        intel = analyze_market_intelligence(sym, tf_n, eval_bars, base_reason=sig.reason, dhan_segment=seg, micro=micro)
        custom_rule = str(getattr(app.state, "custom_strategy_rule", "") or "").strip()
        agents_list = list(getattr(app.state, "qb_agents", []) or [])
        active_agent = next((a for a in agents_list if bool(a.get("active", False))), None)
        yash_active = active_agent is not None and str(active_agent.get("id")) == "yash-custom"
        htf_str: str | None = None
        htf_int: int | None = None
        if tf_n in ("1m", "5m"):
            htf_tf = "5m" if tf_n == "1m" else "15m"
            try:
                _, htf_raw = await fetch_qb_candles(feed, pair, htf_tf)
                htf_eval = htf_raw[:-1] if len(htf_raw) >= 55 else htf_raw
                if len(htf_eval) >= 52 and (htf_eval[-1].ts - htf_eval[-2].ts) > _TIMEFRAME_SECONDS.get(tf_n, 60):
                    hc = [b.close for b in htf_eval]
                    he9 = compute_ema(hc, 9)[-1]
                    he21 = compute_ema(hc, 21)[-1]
                    if he9 > he21:
                        htf_str, htf_int = "BULLISH", 1
                    elif he9 < he21:
                        htf_str, htf_int = "BEARISH", -1
            except Exception:
                pass
        if active_agent is None:
            sig = sig.model_copy(
                update={
                    "action": "WAIT",
                    "confidence": 45,
                    "entry_price": None,
                    "stop_loss": None,
                    "target_1": None,
                    "target_2": None,
                    "target_3": None,
                    "reason": "All strategy agents paused — start an agent to scan",
                }
            )
        elif yash_active:
            eff_rule = custom_rule or "BUY & SELL when EMA(9,21), RSI < 72, ADX > 14; SL 1.5x ATR, TP 2.5x ATR"
            sig = apply_custom_strategy_signal(eff_rule, sig, eval_bars, htf_bias=htf_str, intel=intel)
        elif active_agent and active_agent.get("id") == "yash-2":
            v2_rule = str(active_agent.get("condition") or "").strip()
            sig = apply_yash_v2_strategy_signal(v2_rule, sig, eval_bars, htf_bias=htf_int, intel=intel)
        else:
            alt_name = str(active_agent.get("name") or "Active Strategy").strip()
            alt_rule = str(active_agent.get("condition") or "").strip() or "BUY & SELL when EMA(9,21), RSI < 72, ADX > 14; SL 1.5x ATR, TP 2.5x ATR"
            sig = apply_custom_strategy_signal(alt_rule, sig, eval_bars, htf_bias=htf_str, intel=intel)
            updated_reason = (sig.reason or "").replace("YASH Custom Strategy", alt_name).replace("YASH ", "")
            sig = sig.model_copy(update={"reason": updated_reason})
        if memory is not None:
            sig, _ = memory.apply_rules(sig, htf_bias=htf_str)
        closes = [c.close for c in eval_bars]
        ema12 = compute_ema(closes, 12)[-1]
        ema26 = compute_ema(closes, 26)[-1]
        rsi = compute_rsi(closes, 14)[-1]
        adx = compute_adx(eval_bars[-40:], 14)
        is_fx_pair = seg == "FOREX" or any(fx in sym.upper() for fx in ("EUR", "GBP", "JPY", "CHF", "AUD", "CAD"))
        atr_pct_floor = 0.00025 if is_fx_pair else (0.0004 if tf_n == "1m" else 0.0008)
        atr = max(compute_atr(eval_bars, 14), closes[-1] * atr_pct_floor)
        prec = price_precision(sym, seg, closes[-1])
        bull = sig.action == "BUY" or (sig.action == "WAIT" and ema12 >= ema26)
        side = "LONG" if sig.action == "BUY" else ("SHORT" if sig.action == "SELL" else "WAIT")
        cur_px = bars[-1].close
        act_key = (pair, tf_n)
        closed_alert = ""
        rev_switched_from = ""
        held = active_signals.get(act_key)
        if held is not None:
            h_side = held["side"]
            h_entry = held["entry"]
            h_sl = held["sl"]
            h_tp1 = held["tp1"]
            h_tp2 = held["tp2"]
            h_tp3 = held["tp3"]
            since_ts = int(held.get("last_bar_ts") or held.get("opened_bar_ts") or 0)
            opened_ts_strict = int(held.get("opened_bar_ts") or since_ts or 0)
            closed_checks = [b for b in eval_bars if b.ts > since_ts]
            post_open_closed = [b for b in eval_bars if b.ts > opened_ts_strict]
            live_bar_after_open = bars[-1] if bars[-1].ts > opened_ts_strict else None
            px_prec = price_precision(sym, seg, h_entry)
            risk_1r = abs(h_tp1 - h_entry)
            retest_buf = round(risk_1r * 0.30, px_prec)
            tp1_ts = int(held.get("tp1_bar_ts") or held.get("opened_bar_ts") or 0)
            post_tp1_closed = [b for b in closed_checks if b.ts > tp1_ts]
            sl_margin = round(risk_1r * 0.15, px_prec)
            raw_sl_breach = (
                (h_side == "LONG" and (cur_px < h_sl or any(b.close <= h_sl for b in post_tp1_closed)))
                or (h_side == "SHORT" and (cur_px > h_sl or any(b.close >= h_sl for b in post_tp1_closed)))
            ) if held.get("tp1_done") else (
                (h_side == "LONG" and (cur_px <= h_sl or any(b.close <= h_sl for b in post_open_closed)))
                or (h_side == "SHORT" and (cur_px >= h_sl or any(b.close >= h_sl for b in post_open_closed)))
            )
            deep_or_closed_sl = (
                (h_side == "LONG" and (cur_px <= (h_sl - sl_margin) or any(b.close <= h_sl for b in (post_tp1_closed if held.get("tp1_done") else post_open_closed))))
                or (h_side == "SHORT" and (cur_px >= (h_sl + sl_margin) or any(b.close >= h_sl for b in (post_tp1_closed if held.get("tp1_done") else post_open_closed))))
            )
            if raw_sl_breach:
                held["sl_breach_streak"] = int(held.get("sl_breach_streak") or 0) + 1
            else:
                if held.get("sl_breach_streak"):
                    held["sl_breach_streak"] = 0
            sl_hit = bool(raw_sl_breach and (deep_or_closed_sl or int(held.get("sl_breach_streak") or 0) >= 2))
            tp1_hit = (
                (h_side == "LONG" and (cur_px >= h_tp1 or any(b.close >= h_tp1 for b in post_open_closed)))
                or (h_side == "SHORT" and (cur_px <= h_tp1 or any(b.close <= h_tp1 for b in post_open_closed)))
            )
            tp2_hit = (
                (h_side == "LONG" and (cur_px >= h_tp2 or any(b.close >= h_tp2 for b in post_open_closed)))
                or (h_side == "SHORT" and (cur_px <= h_tp2 or any(b.close <= h_tp2 for b in post_open_closed)))
            )
            tp3_hit = (
                (h_side == "LONG" and (cur_px >= h_tp3 or any(b.close >= h_tp3 for b in post_open_closed)))
                or (h_side == "SHORT" and (cur_px <= h_tp3 or any(b.close <= h_tp3 for b in post_open_closed)))
            )

            if tp1_hit and not held.get("tp1_done"):
                be_sl = round(h_entry - retest_buf, px_prec) if h_side == "LONG" else round(h_entry + retest_buf, px_prec)
                held["tp1_done"] = True
                held["tp1_bar_ts"] = eval_bars[-1].ts
                held["sl"] = be_sl
                h_sl = be_sl
                _save_active_signals()
                _push_alert(f"TP1 HIT: {pair} ({tf_n})", f"Adjust the Trail — SL moved to {be_sl} (Retest Cushion)", "lime")
                _fire_telegram(
                    f"🎯 <b>TARGET 1 HIT: {pair} ({tf_n})</b>\n"
                    f"Adjust the Trail — SL moved to <b>{be_sl}</b> (Entry + Retest Cushion)!"
                )
            if tp2_hit and not held.get("tp2_done"):
                tp2_trail = round(h_tp1 - risk_1r * 0.15, px_prec) if h_side == "LONG" else round(h_tp1 + risk_1r * 0.15, px_prec)
                held["tp2_done"] = True
                held["tp1_done"] = True
                held["tp1_bar_ts"] = eval_bars[-1].ts
                held["sl"] = tp2_trail
                h_sl = tp2_trail
                _save_active_signals()
                _push_alert(f"TP2 HIT: {pair} ({tf_n})", f"Adjust the Trail — SL moved to {tp2_trail} (Profit Locked)", "lime")
                _fire_telegram(
                    f"🎯🎯 <b>TARGET 2 HIT: {pair} ({tf_n})</b>\n"
                    f"Adjust the Trail — SL moved to <b>{tp2_trail}</b> (Profit Locked)!"
                )
            if tp3_hit and not held.get("tp3_done"):
                held["tp3_done"] = True
                _push_alert(f"TP3 HIT: {pair} ({tf_n})", f"Price {cur_px} — Full Target Reached!", "lime")
                _fire_telegram(
                    f"🎯🎯🎯 <b>TARGET 3 HIT: {pair} ({tf_n})</b>\n"
                    f"Price: <code>{cur_px}</code> | Full Target Reached!"
                )
                active_signals.pop(act_key, None)
                sl_cooldown_until.pop(act_key, None)
                _save_active_signals()
                held = None
                side = "WAIT"
                sig = sig.model_copy(update={
                    "action": "WAIT",
                    "entry_price": None,
                    "stop_loss": None,
                    "target_1": None,
                    "target_2": None,
                    "target_3": None,
                    "reason": f"TP3 Hit ({cur_px}) — All levels refreshed, scanning for fresh setup",
                })
                closed_alert = f"TP3 Hit ({cur_px}) — All levels refreshed, scanning for fresh setup"

            if held is not None:
                # Never flip BUY<->SELL near Entry on noise; allow immediate switch on verified Fake Breakout/Pattern Reversal
                tf_step = _TIMEFRAME_SECONDS.get(tf_n, 60)
                opened_ts = int(held.get("opened_bar_ts") or held.get("last_bar_ts") or 0)
                held_span = (eval_bars[-1].ts - opened_ts) if opened_ts > 0 else tf_step * 4
                bars_held_ok = held_span >= tf_step * 4
                pattern_held_ok = held_span >= tf_step * 2
                rev_buf = max(atr * 0.35, h_entry * 0.0006)
                crossed_past_entry = (
                    (h_side == "LONG" and cur_px <= h_entry - rev_buf)
                    or (h_side == "SHORT" and cur_px >= h_entry + rev_buf)
                )
                is_pattern_rev = any(
                    tag in sig.reason
                    for tag in ("Fake Breakout", "Fake Pullback", "Bull Trap", "Bear Trap", "Liquidity Sweep")
                )
                is_yash_v2 = bool(active_agent and active_agent.get("id") == "yash-2")
                strong_reversal = (
                    not held.get("tp1_done")
                    and side in ("LONG", "SHORT")
                    and side != h_side
                    and (
                        (
                            bars_held_ok
                            and crossed_past_entry
                            and sig.confidence >= 90
                            and ((side == "LONG" and sig.qptp_dir == 1) or (side == "SHORT" and sig.qptp_dir == -1))
                        )
                        or (
                            not is_yash_v2
                            and pattern_held_ok
                            and is_pattern_rev
                            and "Indecision" not in sig.reason
                            and sig.confidence >= 89
                            and (sig.volume_ratio <= 0 or sig.volume_ratio >= 0.85)
                        )
                    )
                )
                if sl_hit:
                    be_tag = "TRAILING SL HIT (PROFIT/BE LOCKED)" if held.get("tp1_done") else "STOP-LOSS HIT"
                    _push_alert(f"{be_tag}: {pair} ({tf_n})", f"Exit {cur_px} (SL {h_sl})", "lime" if held.get("tp1_done") else "red")
                    _fire_telegram(
                        f"{'✅' if held.get('tp1_done') else '🛑'} <b>{be_tag}: {pair} ({tf_n})</b>\n"
                        f"Exit: <code>{cur_px}</code> (SL <code>{h_sl}</code>)"
                    )
                    active_signals.pop(act_key, None)
                    sl_cooldown_until.pop(act_key, None)
                    _save_active_signals()
                    held = None
                    side = "WAIT"
                    sig = sig.model_copy(update={
                        "action": "WAIT",
                        "entry_price": None,
                        "stop_loss": None,
                        "target_1": None,
                        "target_2": None,
                        "target_3": None,
                        "reason": f"{be_tag} ({cur_px}) — All levels refreshed, scanning for fresh setup",
                    })
                    closed_alert = f"{be_tag} ({cur_px}) — All levels refreshed, scanning for fresh setup"
                elif strong_reversal:
                    rev_switched_from = h_side
                    rev_take = "SELL" if side == "SHORT" else "BUY"
                    _push_alert(
                        f"REVERSAL: TAKE {rev_take} SIDE TRADE — {pair} ({tf_n})",
                        f"Closed {h_side} & flipped {rev_take} ({sig.confidence}%): {sig.reason}",
                        "amber",
                    )
                    active_signals.pop(act_key, None)
                    _save_active_signals()
                    if not held.get("tp1_done"):
                        sl_cooldown_until[act_key] = eval_bars[-1].ts + tf_step
                    held = None
                else:
                    if sig.volume_ratio >= 2.2 and not held.get("vol_alerted"):
                        held["vol_alerted"] = True
                        _save_active_signals()
                        _push_alert(f"MOMENTUM SURGE: {pair} ({tf_n})", f"Volume {sig.volume_ratio:.1f}x avg", "lime")
                    # Hold the locked BUY/SELL signal until SL hit or strong confirmed reversal
                    side = h_side
                    trail_note = "TP2 Trail @ TP1" if held.get("tp2_done") else ("TP1 Hit -> SL @ Breakeven" if held.get("tp1_done") else "Locked Until Reversal/SL")
                    held_reason = str(held.get("reason", ""))
                    if custom_rule and yash_active and held_reason and "YASH Custom Strategy" not in held_reason:
                        held_action = "BUY" if h_side == "LONG" else "SELL"
                        held_reason = f"YASH Custom Strategy {held_action} ({held_reason})"
                    sig = sig.model_copy(update={
                        "action": "BUY" if h_side == "LONG" else "SELL",
                        "confidence": held.get("confidence", max(sig.confidence, 75)),
                        "entry_price": h_entry,
                        "stop_loss": h_sl,
                        "target_1": h_tp1,
                        "target_2": h_tp2,
                        "target_3": h_tp3,
                        "reason": f"{held_reason} [{trail_note}]",
                    })
                    bull = (h_side == "LONG")

        if track_only and held is None and side in ("LONG", "SHORT"):
            side = "WAIT"
            sig = sig.model_copy(update={"action": "WAIT"})

        if held is None and side in ("LONG", "SHORT") and eval_bars[-1].ts < sl_cooldown_until.get(act_key, 0) and sig.confidence < 84:
            side = "WAIT"
            sig = sig.model_copy(update={"action": "WAIT", "reason": "Anti-Whipsaw Cooldown after SL — waiting for clean confirmation"})

        if side in ("LONG", "SHORT") and sig.confidence < 70:
            side = "WAIT"
            active_signals.pop(act_key, None)
            sig = sig.model_copy(update={"action": "WAIT"})

        is_closed_session = PublicNSEFeed._is_market_closed(meta[2], eval_bars, _TIMEFRAME_SECONDS.get(tf_n, 300))
        if held is None and is_closed_session:
            side = "WAIT"
            sig = sig.model_copy(update={
                "action": "WAIT",
                "confidence": 0,
                "entry_price": None,
                "stop_loss": None,
                "target_1": None,
                "target_2": None,
                "target_3": None,
                "reason": f"Today Market is Closed ({pair}) — No New Signals",
            })

        if side == "WAIT":
            entry = sl = tp1 = tp2 = tp3 = None
            rr = "--"
        else:
            if held is not None and held["side"] == side:
                entry = held["entry"]
                sl = held["sl"]
                tp1 = held["tp1"]
                tp2 = held["tp2"]
                tp3 = held["tp3"]
                held["wait_streak"] = 0
                held["last_bar_ts"] = eval_bars[-1].ts
            else:
                # Fresh signal: balanced SL (neither too close nor too far) with strict side direction
                is_long_side = (side == "LONG")
                is_gold_pair = ("XAU" in sym.upper() or "GOLD" in sym.upper())
                is_crypto_pair = (seg == "CRYPTO" or "USDT" in sym.upper() or "-USD" in sym.upper())
                micro_buf = 10 ** -prec
                live_entry = round((cur_px - micro_buf) if is_long_side else (cur_px + micro_buf), prec)
                base_entry = sig.entry_price or live_entry
                min_risk = max(atr * 1.6, live_entry * (0.00025 if is_fx_pair else (0.0010 if is_gold_pair else (0.0012 if is_crypto_pair else 0.0007))))
                max_risk = live_entry * (0.0010 if is_fx_pair else (0.0024 if is_gold_pair else (0.0035 if is_crypto_pair else 0.0025)))
                if sig.stop_loss is not None and abs(base_entry - sig.stop_loss) > micro_buf:
                    raw_risk = max(min_risk, min(max_risk, abs(base_entry - sig.stop_loss)))
                else:
                    raw_risk = max(min_risk, min(max_risk, atr * 1.6))
                entry = live_entry if abs(live_entry - base_entry) > micro_buf else base_entry
                sl = round(entry - raw_risk if is_long_side else entry + raw_risk, prec)
                tp_m = (0.65, 1.25, 2.0)
                tp1 = round(entry + raw_risk * tp_m[0] if is_long_side else entry - raw_risk * tp_m[0], prec)
                tp2 = round(entry + raw_risk * tp_m[1] if is_long_side else entry - raw_risk * tp_m[1], prec)
                tp3 = round(entry + raw_risk * tp_m[2] if is_long_side else entry - raw_risk * tp_m[2], prec)
                ob_l = round(min(b.low for b in eval_bars[-10:-2]) if bull else max(b.high for b in eval_bars[-10:-2]) - atr * 0.6, prec)
                ob_h = round(ob_l + atr * 0.6, prec)
                active_signals[act_key] = {
                    "side": side,
                    "confidence": sig.confidence,
                    "entry": entry,
                    "sl": sl,
                    "tp1": tp1,
                    "tp2": tp2,
                    "tp3": tp3,
                    "ob_low": ob_l,
                    "ob_high": ob_h,
                    "market_closed": is_closed_session,
            "reason": (
                f"Today Market is Closed ({pair}) — No New Signals"
                if is_closed_session
                else sig.reason
            ),
                    "wait_streak": 0,
                    "opened_bar_ts": bars[-1].ts,
                    "last_bar_ts": eval_bars[-1].ts,
                }
                _save_active_signals()
            risk = max(abs(entry - sl), 10 ** -prec)
            rr = f"1:{abs(tp3 - entry) / risk:.1f}"
        held_now = active_signals.get(act_key) if side != "WAIT" else None
        ob_low = held_now["ob_low"] if held_now else round(min(b.low for b in eval_bars[-10:-2]) if bull else max(b.high for b in eval_bars[-10:-2]) - atr * 0.6, prec)
        ob_high = held_now["ob_high"] if held_now else round(ob_low + atr * 0.6, prec)
        prev_action, _ = last_scan_state.get((pair, tf_n), ("", 0))
        trend_alert = closed_alert
        if not trend_alert:
            if prev_action == "SELL" and sig.action == "WAIT":
                trend_alert = f"Short trend ending — {pair} turning Sideways / potential Uptrend starting"
            elif prev_action == "BUY" and sig.action == "WAIT":
                trend_alert = f"Long trend ending — {pair} turning Sideways / potential Downtrend starting"
            elif prev_action in ("BUY", "SELL") and sig.action in ("BUY", "SELL") and sig.action != prev_action:
                trend_alert = f"Trend Reversal: {prev_action} -> {sig.action} on {pair}"
        last_scan_state[(pair, tf_n)] = (sig.action, eval_bars[-1].ts)

        if sig.action in ("BUY", "SELL") and held is None and (sig.action != prev_action or rev_switched_from):
            if rev_switched_from:
                tg_msg = (
                    f"🔄{'🔴' if sig.action == 'SELL' else '🟢'} <b>REVERSAL DETECTED — TAKE {sig.action} SIDE TRADE: {pair} ({tf_n})</b>\n"
                    f"Prior {rev_switched_from} reversed ({sig.confidence}%) — switch to <b>{sig.action}</b>!\n"
                    f"Entry: <code>{entry}</code> | SL: <code>{sl}</code>\n"
                    f"TP1: <code>{tp1}</code> | TP2: <code>{tp2}</code> | TP3: <code>{tp3}</code>\n"
                    f"ADX: {adx:.1f} | RSI: {rsi:.1f} | R:R {rr}\n"
                    f"{sig.reason}"
                )
            else:
                tg_msg = (
                    f"{'🟢' if sig.action == 'BUY' else '🔴'} <b>{sig.action} {pair} ({tf_n})</b>\n"
                    f"Entry: <code>{entry}</code> | SL: <code>{sl}</code>\n"
                    f"TP1: <code>{tp1}</code> | TP2: <code>{tp2}</code> | TP3: <code>{tp3}</code>\n"
                    f"ADX: {adx:.1f} | RSI: {rsi:.1f} | R:R {rr}\n"
                    f"{sig.reason}"
                )
            _fire_telegram(tg_msg)
        elif trend_alert and not closed_alert:
            tg_warn = (
                f"⚠️ <b>{pair} ({tf_n}) Trend Shift</b>\n"
                f"{trend_alert}\n"
                f"ADX: {adx:.1f} | RSI: {rsi:.1f}\n"
                f"{sig.reason}"
            )
            _fire_telegram(tg_warn)

        return {
            "pair": pair,
            "tf": tf_n,
            "action": sig.action,
            "side": side,
            "trend_alert": trend_alert,
            "entry": entry,
            "sl": sl,
            "tp": tp1,
            "tp1": tp1,
            "tp2": tp2,
            "tp3": tp3,
            "obLow": ob_low,
            "obHigh": ob_high,
            "rsi": f"{rsi:.1f}",
            "adx": f"{adx:.1f}",
            "rr": rr,
            "confidence": sig.confidence,
            "regime": sig.market_regime,
            "volume_ratio": round(float(sig.volume_ratio), 2),
            "ai_factors": list(sig.ai_factors)[:14],
            "markers": list(sig.chart_markers or [])[-8:],
            "recent_alerts": alert_feed[:8],
            "custom_strategy": bool(custom_rule),
            "custom_strategy_rule": custom_rule,
            "market_intel": intel,
            "structure": (
                f"{intel['market_structure']['external_bias']} · BOS:{intel['market_structure']['bos']} · {intel['market_structure']['zones']['active_zone']}"
                if intel.get("available")
                else (
                    "Bullish CHoCH (Reversal)" if (bull and "Downtrend" in sig.market_regime)
                    else ("Bearish CHoCH (Reversal)" if ((not bull) and "Uptrend" in sig.market_regime)
                    else f"{'Bullish BOS' if bull else 'Bearish CHoCH'} ({sig.market_regime})")
                )
            ),
            "market_closed": is_closed_session,
            "reason": (
                f"Today Market is Closed ({pair}) — No New Signals"
                if is_closed_session
                else sig.reason
            ),
        }

    @app.get("/api/qb/intelligence", dependencies=[Depends(require_pin)])
    async def qb_intelligence(pair: str = Query(default="BTC/USDT"), tf: str = Query(default="1m")) -> dict[str, Any]:
        meta, bars = await fetch_qb_candles(feed, pair, tf)
        if len(bars) < 35:
            raise HTTPException(status_code=503, detail=f"Insufficient bars for {pair}")
        sym, name, ysym, seg = meta
        tf_n = _tf_norm(tf)
        eval_bars = bars[:-1] if len(bars) >= 36 else bars
        sig = analyze_symbol(sym, name, tf_n, eval_bars, source="nse_public", dhan_segment=seg)
        micro = await _safe_micro(ysym, tf_n)
        return analyze_market_intelligence(sym, tf_n, eval_bars, base_reason=sig.reason, dhan_segment=seg, micro=micro)

    @app.get("/api/qb/scan", dependencies=[Depends(require_pin)])
    async def qb_scan(pair: str = Query(default="BTC/USDT"), tf: str = Query(default="1m"), track_only: bool = Query(default=False)) -> dict[str, Any]:
        return await _scan_one_pair(pair, tf, track_only=track_only)

    @app.get("/api/qb/scan-all", dependencies=[Depends(require_pin)])
    async def qb_scan_all(tf: str = Query(default="1m")) -> dict[str, Any]:
        async def _safe_scan(p: str) -> tuple[str, dict[str, Any] | None]:
            try:
                return p, await _scan_one_pair(p, tf)
            except Exception:
                return p, None

        results = await asyncio.gather(*(_safe_scan(p) for p in PAIR_MAP.keys()))
        scans = {p: res for p, res in results if res is not None}
        return {
            "tf": _tf_norm(tf),
            "scanned_count": len(scans),
            "scans": scans,
            "recent_alerts": alert_feed[:12],
        }

    @app.get("/api/qb/watch", dependencies=[Depends(require_pin)])
    async def qb_get_watch() -> dict[str, Any]:
        return dict(app.state.qb_watch_state)

    @app.post("/api/qb/watch", dependencies=[Depends(require_pin)])
    async def qb_set_watch(request: Request) -> dict[str, Any]:
        body = await request.json()
        cur = app.state.qb_watch_state
        if "active" in body and body["active"] is not None:
            cur["active"] = bool(body["active"])
        if body.get("pair"):
            cur["pair"] = str(body["pair"]).strip()
        if body.get("tf"):
            cur["tf"] = _tf_norm(str(body["tf"]))
        _save_watch()
        return dict(cur)

    async def _qb_watch_tick() -> None:
        ws = app.state.qb_watch_state
        if ws.get("active"):
            try:
                await _scan_one_pair(str(ws.get("pair") or "BTC/USDT"), str(ws.get("tf") or "1m"), track_only=False)
            except Exception:
                pass
            return
        for ap, atf in list(active_signals.keys()):
            try:
                await _scan_one_pair(ap, atf, track_only=True)
            except Exception:
                pass

    app.state.qb_watch_tick = _qb_watch_tick

    @app.get("/api/derivs", dependencies=[Depends(require_pin)])
    async def qb_derivs(pair: str = Query(default="BTC/USDT")) -> dict[str, Any]:
        bsym = BINANCE_MAP.get(pair.strip().upper())
        if bsym:
            try:
                async with httpx.AsyncClient(timeout=4.0) as client:
                    p_res, oi_res, ls_res = await asyncio.gather(
                        client.get(f"https://fapi.binance.com/fapi/v1/premiumIndex?symbol={bsym}"),
                        client.get(f"https://fapi.binance.com/fapi/v1/openInterest?symbol={bsym}"),
                        client.get(f"https://fapi.binance.com/futures/data/globalLongShortAccountRatio?symbol={bsym}&period=5m&limit=1"),
                    )
                    if p_res.status_code == 200 and oi_res.status_code == 200:
                        pj = p_res.json()
                        oij = oi_res.json()
                        funding = float(pj.get("lastFundingRate", 0.0)) * 100.0
                        mark = float(pj.get("markPrice", 0.0))
                        oi_usd = float(oij.get("openInterest", 0.0)) * mark
                        long_pct = 52
                        if ls_res.status_code == 200 and ls_res.json():
                            long_pct = round(float(ls_res.json()[0].get("longAccount", 0.52)) * 100)
                        return {
                            "pair": pair,
                            "funding_rate_pct": round(funding, 4),
                            "open_interest_usd": oi_usd,
                            "long_pct": long_pct,
                            "short_pct": 100 - long_pct,
                            "liq_24h": round(oi_usd * 0.004, 2),
                            "source": "binance_futures",
                        }
            except Exception:
                pass
        return {
            "pair": pair,
            "funding_rate_pct": 0.0102,
            "open_interest_usd": 1480000000.0,
            "long_pct": 53,
            "short_pct": 47,
            "liq_24h": 4250000.0,
            "source": "estimated",
        }

    @app.get("/api/news", dependencies=[Depends(require_pin)])
    async def qb_news() -> dict[str, Any]:
        now = time.time()
        if news_cache["items"] and (now - news_cache["ts"]) < 90.0:
            return {"items": news_cache["items"], "cached": True}

        sources: list[tuple[str, str, str]] = [
            ("Cointelegraph", "Crypto", "https://cointelegraph.com/rss"),
            ("FXStreet", "Forex & Gold", "https://www.fxstreet.com/rss/news"),
            ("Investing.com", "Forex", "https://www.investing.com/rss/news_1.rss"),
            ("Investing.com", "Commodities", "https://www.investing.com/rss/news_11.rss"),
            ("CNBC", "Markets", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10000664"),
            ("CoinDesk", "Crypto", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
        ]

        def _classify_tag(title: str) -> str:
            low = title.lower()
            if any(w in low for w in ("surge", "rally", "etf", "inflow", "gain", "high", "bull", "soar", "jump", "record")):
                return "Bullish"
            if any(w in low for w in ("drop", "crash", "sell", "hack", "lawsuit", "fall", "bear", "slump", "plunge", "hawkish", "strike")):
                return "Bearish"
            return "Neutral"

        async def _pull_feed(client: httpx.AsyncClient, src: str, cat: str, url: str) -> list[dict[str, str]]:
            out: list[dict[str, str]] = []
            try:
                r = await client.get(url)
                if r.status_code != 200:
                    return out
                root = ET.fromstring(r.text)
                for item in root.findall(".//item")[:5]:
                    title = (item.findtext("title") or "").strip()
                    if not title:
                        continue
                    link = (item.findtext("link") or "").strip()
                    low = title.lower()
                    eff_cat = "Gold" if any(k in low for k in ("gold", "xau", "silver", "bullion")) else (
                        "Forex" if any(k in low for k in ("usd", "eur", "gbp", "jpy", "yen", "fed", "ecb", "boj", "forex", "fx", "dollar")) else cat
                    )
                    out.append({
                        "title": title,
                        "src": src,
                        "category": eff_cat,
                        "age": "Live",
                        "tag": _classify_tag(title),
                        "link": link,
                    })
            except Exception:
                pass
            return out

        items: list[dict[str, str]] = []
        try:
            async with httpx.AsyncClient(
                timeout=4.5,
                follow_redirects=True,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
            ) as client:
                buckets = await asyncio.gather(*(_pull_feed(client, s, c, u) for s, c, u in sources))
            seen_titles: set[str] = set()
            max_len = max((len(b) for b in buckets), default=0)
            for idx in range(max_len):
                for b in buckets:
                    if idx < len(b):
                        it = b[idx]
                        key = it["title"].lower()[:70]
                        if key not in seen_titles:
                            seen_titles.add(key)
                            items.append(it)
                            if len(items) >= 20:
                                break
                if len(items) >= 20:
                    break
        except Exception:
            pass
        if not items:
            items = [
                {"title": "BTC holds key intraday liquidity zone as futures funding stays balanced", "src": "MarketWire", "category": "Crypto", "age": "Live", "tag": "Neutral", "link": ""},
                {"title": "Gold & FX traders watch US Treasury yields and central bank guidance", "src": "FXWire", "category": "Forex & Gold", "age": "Live", "tag": "Neutral", "link": ""},
            ]
        news_cache["ts"] = now
        news_cache["items"] = items
        return {"items": items, "cached": False}

    @app.get("/api/positions", dependencies=[Depends(require_pin)])
    async def qb_positions() -> dict[str, Any]:
        st = store.state
        return {
            "cash": round(st.capital_inr + st.realized_pnl_inr, 2),
            "equity": round(st.capital_inr + st.realized_pnl_inr, 2),
            "positions": [
                {
                    "id": p.id,
                    "pair": p.symbol,
                    "side": "LONG" if p.side == "BUY" else "SHORT",
                    "entry": p.entry_price,
                    "qty": p.quantity,
                    "margin": round(p.entry_price * p.quantity, 2),
                    "lev": 1,
                    "sl": p.stop_loss,
                    "tp": p.target_1,
                }
                for p in st.open_positions
            ],
        }

    @app.get("/api/history", dependencies=[Depends(require_pin)])
    async def qb_history() -> dict[str, Any]:
        closed = store.state.closed_trades[:30]
        return {
            "history": [
                {
                    "time": str(t.closed_at)[11:19] if len(str(t.closed_at)) >= 19 else str(t.closed_at),
                    "pair": t.symbol,
                    "side": "LONG" if t.side == "BUY" else "SHORT",
                    "entry": t.entry_price,
                    "margin": round(t.entry_price * t.quantity, 2),
                    "pnl": t.pnl_inr,
                    "status": "CLOSED",
                }
                for t in closed
            ]
        }

    @app.get("/api/analytics", dependencies=[Depends(require_pin)])
    async def qb_analytics() -> dict[str, Any]:
        st = store.state
        closed = st.closed_trades
        wins = [t for t in closed if t.pnl_inr > 0]
        losses = [t for t in closed if t.pnl_inr <= 0]
        win_rate = round((len(wins) / len(closed) * 100.0), 1) if closed else 0.0
        gross_win = sum(t.pnl_inr for t in wins)
        gross_loss = abs(sum(t.pnl_inr for t in losses))
        pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else (round(gross_win, 2) if gross_win > 0 else 0.0)
        return {
            "cash": round(st.capital_inr + st.realized_pnl_inr, 2),
            "equity": round(st.capital_inr + st.realized_pnl_inr, 2),
            "total_trades": len(closed),
            "win_rate": win_rate,
            "profit_factor": pf,
            "realized_pnl": round(sum(t.pnl_inr for t in closed), 2),
            "agents": app.state.qb_agents,
            "custom_strategy_rule": str(getattr(app.state, "custom_strategy_rule", "") or ""),
            "paper_mode": cfg.trading_mode != "live",
        }

    @app.post("/api/order", dependencies=[Depends(require_pin)])
    async def qb_order(request: Request) -> dict[str, Any]:
        body = await request.json()
        pair = str(body.get("pair") or "BTC/USDT").strip()
        side_raw = str(body.get("side") or "LONG").strip().upper()
        side = "BUY" if side_raw in ("LONG", "BUY") else "SELL"
        margin = float(body.get("margin") or 0.0)
        lev = max(1.0, float(body.get("leverage") or 1.0))
        sl = float(body["sl"]) if body.get("sl") else None
        tp = float(body["tp"]) if body.get("tp") else None
        if margin <= 0:
            raise HTTPException(status_code=400, detail="Margin must be positive.")

        meta, bars = await fetch_qb_candles(feed, pair, "1m")
        entry = float(body.get("entry") or (bars[-1].close if bars else 0.0))
        if entry <= 0:
            raise HTTPException(status_code=503, detail=f"Live price unavailable for {pair}")
        if sl is not None and (sl <= 0 or (side == "BUY" and sl >= entry) or (side == "SELL" and sl <= entry)):
            raise HTTPException(status_code=400, detail="Invalid Stop Loss relative to Entry and Side.")
        if tp is not None and (tp <= 0 or (side == "BUY" and tp <= entry) or (side == "SELL" and tp >= entry)):
            raise HTTPException(status_code=400, detail="Invalid Take Profit relative to Entry and Side.")
        risk = max(entry * 0.012, 0.01)
        sign = 1 if side == "BUY" else -1
        sl_px = sl if sl is not None else round(entry - sign * risk, 4)
        tp1_px = tp if tp is not None else round(entry + sign * risk * 1.5, 4)
        tp2_px = round(entry + sign * risk * 2.2, 4)
        tp3_px = round(entry + sign * risk * 3.0, 4)
        qty = max(1, int(round((margin * lev) / entry)))
        pos = store.open_position(
            symbol=meta[0],
            side=side,
            quantity=qty,
            entry_price=entry,
            stop_loss=sl_px,
            target_1=tp1_px,
            target_2=tp2_px,
            target_3=tp3_px,
        )
        return {
            "mode": "paper",
            "id": pos.id,
            "pair": pair,
            "side": side_raw,
            "entry": pos.entry_price,
            "qty": pos.quantity,
            "margin": margin,
            "lev": lev,
            "sl": pos.stop_loss,
            "tp": pos.target_1,
            "cash": round(store.state.capital_inr + store.state.realized_pnl_inr, 2),
        }

    @app.post("/api/close", dependencies=[Depends(require_pin)])
    async def qb_close(request: Request) -> dict[str, Any]:
        body = await request.json()
        pos_id = str(body.get("id") or "").strip()
        pos = next((p for p in store.state.open_positions if p.id == pos_id), None)
        if pos is None:
            raise HTTPException(status_code=404, detail=f"Position {pos_id} not found.")
        exit_px = float(body.get("exit_price") or 0.0)
        if exit_px <= 0:
            _, bars = await fetch_qb_candles(feed, pos.symbol, "1m")
            exit_px = bars[-1].close if bars else pos.entry_price
        closed = store.close_position(pos_id, exit_px, "QuantBots Dashboard Close")
        return {"closed": closed.model_dump(), "cash": round(store.state.capital_inr + store.state.realized_pnl_inr, 2)}

    @app.post("/api/agents/toggle", dependencies=[Depends(require_pin)])
    async def qb_agents_toggle(request: Request) -> dict[str, Any]:
        body = await request.json()
        agent_id = str(body.get("id") or "").strip()
        for ag in app.state.qb_agents:
            if str(ag["id"]) == agent_id:
                new_state = bool(body["active"]) if ("active" in body and body["active"] is not None) else (not bool(ag["active"]))
                ag["active"] = new_state
                if new_state:
                    for other in app.state.qb_agents:
                        if str(other["id"]) != agent_id:
                            other["active"] = False
                _save_agents()
                _reset_qb_signals()
                return {"agent": ag, "agents": app.state.qb_agents}
        raise HTTPException(status_code=404, detail=f"Agent {agent_id} not found.")

    @app.post("/api/builder/deploy", dependencies=[Depends(require_pin)])
    async def qb_builder_deploy(request: Request) -> dict[str, Any]:
        body = await request.json()
        name = str(body.get("name") or "Custom Strategy Bot").strip()
        pair = str(body.get("pair") or "BTC/USDT").strip()
        tf = _tf_norm(str(body.get("tf") or "5m"))
        cond = str(body.get("condition") or "BUY & SELL when EMA(9,21), RSI < 72, ADX > 14").strip()
        agent = {
            "id": f"custom-{int(time.time())}",
            "name": name,
            "pair": pair,
            "tf": tf,
            "condition": cond,
            "active": True,
            "winRate": 72,
            "pnl": 0.0,
        }
        app.state.qb_agents.insert(0, agent)
        _save_agents()
        app.state.custom_strategy_rule = cond
        return {"deployed": True, "agent": agent, "agents": app.state.qb_agents}

    @app.post("/api/ai-chat", dependencies=[Depends(require_pin)])
    async def qb_ai_chat(request: Request) -> dict[str, Any]:
        body = await request.json()
        question = str(body.get("question") or "").strip()
        pair = str(body.get("pair") or "BTC/USDT").strip()
        tf = _tf_norm(str(body.get("tf") or "5m"))
        meta, bars = await fetch_qb_candles(feed, pair, tf)
        if not bars:
            return {"reply": f"Live market feed for {pair} is currently unavailable."}
        closes = [c.close for c in bars]
        ema12 = compute_ema(closes, 12)[-1]
        ema26 = compute_ema(closes, 26)[-1]
        rsi = compute_rsi(closes, 14)[-1]
        adx = compute_adx(bars[-40:], 14)
        atr = max(compute_atr(bars, 14), closes[-1] * 0.0005)
        hi = max(c.high for c in bars[-40:])
        lo = min(c.low for c in bars[-40:])
        px = closes[-1]
        bull = ema12 >= ema26
        q_low = question.lower()
        tf_n = _tf_norm(tf)
        prec = price_precision(meta[0], meta[3], px)
        micro = await _safe_micro(meta[2], tf) if len(bars) >= 35 else {}
        intel = analyze_market_intelligence(meta[0], tf, bars, dhan_segment=meta[3], micro=micro) if len(bars) >= 35 else {"available": False}

        # Analyze biggest recent candle & volume surge for natural price-action explanations
        recent_win = bars[-15:]
        avg_vol = sum(c.volume for c in bars[-25:-1]) / max(len(bars[-25:-1]), 1)
        big_bar = max(recent_win, key=lambda c: c.high - c.low)
        big_rng = big_bar.high - big_bar.low
        big_atr_x = big_rng / max(atr, 1e-9)
        big_vol_x = (big_bar.volume / avg_vol) if avg_vol > 0 else 1.0
        big_dir = "Bullish (Green)" if big_bar.close >= big_bar.open else "Bearish (Red)"
        big_ist = datetime.fromtimestamp(big_bar.ts + 19800, timezone.utc).strftime("%H:%M")

        # Live signal / active trade context
        held_sig = active_signals.get((pair, tf_n))
        live_sig = analyze_symbol(meta[0], pair, tf_n, bars[:-1] if len(bars) >= 36 else bars, source="nse_public", dhan_segment=meta[3])
        if held_sig:
            sig_summary = (
                f"Active <strong>{held_sig['side']}</strong> | Entry <code>{held_sig['entry']}</code> | "
                f"SL <code>{held_sig['sl']}</code> | TP1 <code>{held_sig['tp1']}</code> / TP2 <code>{held_sig['tp2']}</code> / TP3 <code>{held_sig['tp3']}</code>"
            )
        elif live_sig.action in ("BUY", "SELL"):
            sig_summary = (
                f"Live <strong>{live_sig.action}</strong> ({live_sig.confidence}%) | Entry <code>{live_sig.entry_price}</code> | "
                f"SL <code>{live_sig.stop_loss}</code> | TP1 <code>{live_sig.target_1}</code> ({live_sig.reason})"
            )
        else:
            sig_summary = f"<strong>WAIT</strong> ({live_sig.confidence}%) — {live_sig.reason}"

        if intel.get("available") and any(
            k in q_low for k in ("wyckoff", "elliott", "order block", "fvg", "ote", "poc", "vah", "val", "volume profile", "order flow", "cvd", "depth", "spread", "session", "correlat", "fake", "pattern", "pdh", "pdl", "liquidity", "oi", "funding", "option", "gex", "amd")
        ):
            ms = intel["market_structure"]
            th = intel["theories"]
            beh = intel["market_behaviour"]
            vp = intel["volume_profile"]
            of = intel["order_flow"]
            deriv = intel["derivatives"]
            lvl = intel["professional_levels"]
            vp_s = f"POC {vp['poc']} (VAL {vp['val']}–VAH {vp['vah']})" if vp.get("available") else vp.get("reason", "Unavailable")
            cvd_i = of.get("cvd_and_delta") or {}
            flow_s = f"CVD {cvd_i['cvd']} (Buy {cvd_i['buying_pressure_pct']}%)" if cvd_i.get("available") else cvd_i.get("reason", "Unavailable")
            opt_s = deriv.get("options_pcr_gex_oi", {}).get("reason", "Unavailable")
            reply = (
                f"<strong>{pair} ({tf_n}) Pro Intelligence:</strong> Structure <strong>{ms['external_bias']}</strong> "
                f"(BOS {ms['bos']} | MSS {ms['mss']} | {ms['zones']['active_zone']}), "
                f"Wyckoff <strong>{th['wyckoff_phase']}</strong>, Elliott <strong>{th['elliott_wave']}</strong>, "
                f"Fakeout Risk <strong>{beh['fake_breakout_probability']}%</strong>, Session <strong>{intel['sessions']['active_session']}</strong>. "
                f"<br>Liquidity BSL <code>{ms['liquidity']['bsl']}</code> / SSL <code>{ms['liquidity']['ssl']}</code> | "
                f"PDH <code>{lvl.get('pdh')}</code> / PDL <code>{lvl.get('pdl')}</code>. "
                f"<br>Volume Profile: {vp_s} | Order Flow: {flow_s} | Options/PCR/GEX: {opt_s}."
            )
            return {"reply": reply, "pair": pair, "tf": tf, "symbol": meta[0], "market_intel": intel, "timestamp": datetime.now(timezone.utc).isoformat()}

        is_candle_q = any(k in q_low for k in ("big", "badi", "candle", "spike", "pump", "dump", "kyu", "why", "volume", "move", "up", "down", "gir", "badh"))
        is_hinglish = any(k in q_low for k in ("kyu", "kya", "kaise", "kab", "badi", "yah", "yaha", "idhar", "hum", "mera", "bhai", "chahiye", "hai", "bana", "bani", "bane", "gir", "badh", "kaun", "tum", "aap", "namaste", "shukriya", "dhanyawad"))

        # Conversational identity, greetings, and capabilities (ChatGPT / Gemini style)
        if any(k in q_low for k in ("who are you", "what are you", "tum kaun", "kaun ho", "aap kaun", "your name")):
            if is_hinglish:
                reply = (
                    f"मैं <strong>Quant AI</strong> हूँ — आपका लाइव ट्रेडिंग व मार्केट इंटेलिजेंस असिस्टेंट।<br>"
                    f"मैं अभी <strong>{pair} ({tf_n})</strong> के लाइव चार्ट (<code>{px:.{prec}f}</code>), बड़ी कैंडल्स, वॉल्यूम स्पाइक, "
                    f"सपोर्ट/रेज़िस्टेंस, ऑर्डर ब्लॉक, और <strong>Entry / SL / TP</strong> सेटअप पर आपकी मदद कर सकता हूँ। पूछिए, क्या जानना चाहते हैं?"
                )
            else:
                reply = (
                    f"I am <strong>Quant AI</strong>, your live trading and market-intelligence assistant.<br>"
                    f"I monitor <strong>{pair} ({tf_n})</strong> in real time (currently <code>{px:.{prec}f}</code>) and can explain big candles, "
                    f"volume surges, Wyckoff/SMC structure, support/resistance, and active <strong>Entry / SL / TP</strong> setups. What would you like to check?"
                )
        elif any(k in q_low for k in ("what can you do", "help", "kya kar sakte", "kaise use", "features")):
            reply = (
                f"<strong>Quant AI Capabilities ({pair} {tf_n}):</strong><br>"
                f"• <strong>Price Action &amp; Big Candles:</strong> Ask <em>'yah per big candle kyu bane'</em> for ATR, volume, and sweep analysis.<br>"
                f"• <strong>Live Setups &amp; Risk:</strong> Ask <em>'setup'</em> or <em>'signal'</em> for Entry, SL, TP1/TP2/TP3, ADX &amp; RSI.<br>"
                f"• <strong>Pro Intelligence:</strong> Ask about <em>Wyckoff, Elliott, Order Block, FVG, Liquidity (BSL/SSL), Volume Profile (POC)</em>.<br>"
                f"• <strong>Voice Support:</strong> Tap 🎤 to speak in Hindi or English, and 🔊 to hear replies aloud."
            )
        elif any(w == q_low.strip("?!. ") for w in ("hi", "hello", "hey", "namaste", "hii", "hlo", "yo")) or any(k in q_low for k in ("kaise ho", "how are you")):
            reply = (
                f"{'नमस्ते! ' if is_hinglish else 'Hey! '}I'm ready and watching <strong>{pair} ({tf_n})</strong> at <code>{px:.{prec}f}</code> "
                f"(<strong>{'Bullish' if bull else 'Bearish'}</strong> EMA, RSI <strong>{rsi:.1f}</strong>, ADX <strong>{adx:.1f}</strong>). "
                f"Ask me anything about the chart, big candles, or trade setup!"
            )
        elif any(k in q_low for k in ("thank", "thanks", "shukriya", "dhanyawad", "nice", "good job", "great")):
            reply = f"You're welcome! I'm keeping an eye on <strong>{pair} ({tf_n})</strong> at <code>{px:.{prec}f}</code> — let me know whenever you want a chart or setup check."
        elif is_candle_q:
            vol_note = f"<strong>{big_vol_x:.1f}x औसत वॉल्यूम</strong>" if big_vol_x >= 1.5 else f"{big_vol_x:.1f}x वॉल्यूम"
            if is_hinglish:
                cause = (
                    "तेज़ लिक्विडिटी स्वीप और इंस्टीट्यूशनल बाइंग/ब्रेकआउट की वजह से"
                    if big_bar.close >= big_bar.open
                    else "स्टॉप-हंट / सेलिंग प्रेशर और ब्रेकडाउन की वजह से"
                )
                reply = (
                    f"<strong>{pair} ({tf_n}) में बड़ी कैंडल का कारण:</strong><br>"
                    f"• <strong>{big_ist} IST</strong> पर एक बड़ी <strong>{big_dir}</strong> कैंडल बनी (<code>{big_bar.open:.{prec}f} → {big_bar.close:.{prec}f}</code>), "
                    f"जिसका रेंज सामान्य ATR से <strong>{big_atr_x:.1f}x</strong> बड़ा (<code>{big_rng:.{prec}f}</code> पॉइंट) था और {vol_note} आया।<br>"
                    f"• यह मूव {cause} आया। अभी प्राइस <code>{px:.{prec}f}</code> पर है (<strong>{'Bullish' if bull else 'Bearish'}</strong> EMA 12/26, RSI <strong>{rsi:.1f}</strong>, ADX <strong>{adx:.1f}</strong>)।<br>"
                    f"• <strong>सिग्नल स्थिति:</strong> {sig_summary}"
                )
            else:
                reply = (
                    f"<strong>{pair} ({tf_n}) Big Candle Breakdown:</strong><br>"
                    f"• At <strong>{big_ist} IST</strong>, a <strong>{big_dir}</strong> impulse candle (<code>{big_bar.open:.{prec}f} → {big_bar.close:.{prec}f}</code>) "
                    f"expanded <strong>{big_atr_x:.1f}x ATR</strong> (<code>{big_rng:.{prec}f}</code> pts) on <strong>{big_vol_x:.1f}x</strong> average volume, "
                    f"driven by {'a liquidity sweep & momentum breakout' if big_bar.close >= big_bar.open else 'heavy sell-side stop-hunt & breakdown'}.<br>"
                    f"• Current price <code>{px:.{prec}f}</code> | RSI <strong>{rsi:.1f}</strong> | ADX <strong>{adx:.1f}</strong>.<br>"
                    f"• <strong>Signal:</strong> {sig_summary}"
                )
        elif "support" in q_low or "resistance" in q_low or "level" in q_low:
            reply = (
                f"<strong>{pair} ({tf_n}) Key Levels:</strong><br>"
                f"• Resistance: <code>{hi:.{prec}f}</code> | Support: <code>{lo:.{prec}f}</code> | Current: <code>{px:.{prec}f}</code><br>"
                f"• Trend: <strong>{'Bullish' if bull else 'Bearish'}</strong> (ADX {adx:.1f}, RSI {rsi:.1f}) | {sig_summary}"
            )
        elif any(k in q_low for k in ("setup", "risk", "signal", "trade", "entry", "tp", "sl", "buy", "sell", "kab")):
            reply = (
                f"<strong>{pair} ({tf_n}) Live Signal & Risk:</strong><br>"
                f"• {sig_summary}<br>"
                f"• Bias: <strong>{'LONG' if bull else 'SHORT'}</strong> | Price <code>{px:.{prec}f}</code> | ADX <strong>{adx:.1f}</strong> | RSI <strong>{rsi:.1f}</strong><br>"
                f"• Resistance <code>{hi:.{prec}f}</code> / Support <code>{lo:.{prec}f}</code>"
            )
        else:
            ms_txt = ""
            if intel.get("available"):
                ms = intel["market_structure"]
                ms_txt = f"<br>• Structure: <strong>{ms['external_bias']}</strong> (BOS {ms['bos']} | BSL <code>{ms['liquidity']['bsl']}</code> / SSL <code>{ms['liquidity']['ssl']}</code>)"
            reply = (
                f"<strong>{pair} ({tf_n}) Live Market Summary:</strong><br>"
                f"• Price: <code>{px:.{prec}f}</code> | EMA 12/26: <strong>{'Bullish' if bull else 'Bearish'}</strong> | RSI(14): <strong>{rsi:.1f}</strong> | ADX: <strong>{adx:.1f}</strong><br>"
                f"• Recent Impulse: <strong>{big_dir}</strong> at {big_ist} IST (<strong>{big_atr_x:.1f}x ATR</strong>, <strong>{big_vol_x:.1f}x</strong> vol)<br>"
                f"• Resistance <code>{hi:.{prec}f}</code> | Support <code>{lo:.{prec}f}</code>{ms_txt}<br>"
                f"• <strong>Signal:</strong> {sig_summary}"
            )
        return {"reply": reply, "pair": pair, "tf": tf, "symbol": meta[0], "market_intel": intel, "timestamp": datetime.now(timezone.utc).isoformat()}
