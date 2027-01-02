"""FastAPI backend for the Dhan Market Scanner & Chrome Trading Dashboard."""

import asyncio
import hashlib
import hmac
import json
import logging
import secrets
import socket
import time
from contextlib import asynccontextmanager
from html import escape as html_escape
from pathlib import Path
from typing import Literal
from urllib.parse import urlencode

import httpx
from fastapi import Cookie, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

logger = logging.getLogger("dhan_bot.server")

from dhan_bot.cloud_trader import CloudTrader, CloudTraderError
from dhan_bot.config import Settings
from dhan_bot.deeepr_ai import (
    answer_copilot_query,
    apply_custom_strategy_signal,
    build_deeepr_verdict,
    compile_and_backtest_strategy,
)
from dhan_bot.dhan_client import (
    DEFAULT_WATCHLIST,
    DhanAPIError,
    DhanHQClient,
    PublicNSEFeed,
    WatchlistItem,
)
from dhan_bot.mt5_client import MT5Error, MT5Trader, is_mt5_available, parse_mt5_symbols
from dhan_bot.notifier import TelegramNotifier
from dhan_bot.quantbots_api import register_quantbots_routes
from dhan_bot.paper_store import PaperStore
from dhan_bot.protections import ProtectionManager, evaluate_roi_target
from dhan_bot.quant_council import evaluate_quant_council
from dhan_bot.scanner import ScanSignal, analyze_symbol, compute_ema, get_htf_bias, price_precision
from dhan_bot.trade_memory import TradeMemoryEngine

STATIC_INDEX = Path(__file__).parent / "static" / "index.html"


class TradeRequest(BaseModel):
    """Order placement request from the Chrome dashboard."""

    symbol: str
    side: Literal["BUY", "SELL"]
    quantity: int = Field(ge=1)
    entry_price: float = Field(gt=0)
    stop_loss: float = Field(gt=0)
    target_1: float = Field(gt=0)
    target_2: float = Field(gt=0)
    target_3: float = Field(gt=0)


class DhanSettingsRequest(BaseModel):
    """Dhan credentials and mode update payload."""

    dhan_client_id: str
    dhan_access_token: str
    trading_mode: Literal["paper", "live"] = "paper"


class TelegramSettingsRequest(BaseModel):
    """Telegram bot token and chat ID configuration."""

    telegram_bot_token: str
    telegram_chat_id: str
    send_test: bool = True


class WatchlistAddRequest(BaseModel):
    """Add a custom NSE ticker (and optional Dhan securityId) to scan."""

    symbol: str
    dhan_security_id: str | None = None


class MT5SettingsRequest(BaseModel):
    """MetaTrader 5 local Windows terminal auto-trading configuration."""

    mt5_enabled: bool = False
    mt5_allow_live_trading: bool = False
    mt5_lot_size: float = Field(default=0.01, gt=0.0)
    mt5_symbols: str = "XAUUSD,BTC-USD,ETH-USD,SOL-USD"
    mt5_timeframe: Literal["1m", "5m", "15m", "1h"] = "5m"
    mt5_order_mode: Literal["auto", "market"] = "auto"
    mt5_login: int = Field(default=0, ge=0)
    mt5_password: str = ""
    mt5_server: str = ""
    mt5_terminal_path: str = ""


class CloudSettingsRequest(BaseModel):
    """24/7 Cloud/Mobile auto-trading configuration (MetaApi MT5 Cloud, OANDA v20, or Delta Exchange India)."""

    cloud_enabled: bool = False
    cloud_provider: Literal["metaapi", "oanda", "delta"] = "metaapi"
    cloud_allow_live_trading: bool = False
    cloud_lot_size: float = Field(default=0.01, gt=0.0)
    cloud_symbols: str = "XAUUSD,BTC-USD,ETH-USD,SOL-USD"
    cloud_timeframe: Literal["sync", "1m", "5m", "15m", "1h"] = "5m"
    metaapi_token: str = ""
    metaapi_account_id: str = ""
    metaapi_region: str = ""
    metaapi_tx_id: str = ""
    mt5_login: str = ""
    mt5_password: str = ""
    mt5_server: str = ""
    oanda_api_token: str = ""
    oanda_account_id: str = ""
    oanda_env: Literal["practice", "live"] = "practice"
    delta_api_key: str = ""
    delta_api_secret: str = ""
    delta_env: Literal["demo", "live"] = "demo"
    verify: bool = True
    clear_saved: bool = False


class ScanModeRequest(BaseModel):
    """Toggle between strict On-Demand Scan Only and automated background scanning."""

    on_demand_scan_only: bool = True
    enable_background_scanner: bool = False


class CopilotRequest(BaseModel):
    """Deeepr AI Copilot natural-language query."""

    question: str
    symbol: str | None = None
    timeframe: Literal["1m", "5m", "15m", "1h"] = "1m"


class StrategyBuilderRequest(BaseModel):
    """Deeepr AI plain-English strategy backtest request."""

    rule_text: str
    symbol: str = "BTC-USD"
    timeframe: Literal["1m", "5m", "15m", "1h"] = "5m"


def _persist_env(env_path: Path, updates: dict[str, str]) -> None:
    lines: list[str] = []
    seen: set[str] = set()
    if env_path.exists():
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            key = raw.split("=", 1)[0].strip() if "=" in raw and not raw.strip().startswith("#") else None
            if key and key in updates:
                lines.append(f"{key}={updates[key]}")
                seen.add(key)
            else:
                lines.append(raw)
    for k, v in updates.items():
        if k not in seen:
            lines.append(f"{k}={v}")
    env_path.parent.mkdir(parents=True, exist_ok=True)
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def create_app(
    settings: Settings | None = None,
    dhan_client: DhanHQClient | None = None,
    public_feed: PublicNSEFeed | None = None,
    notifier: TelegramNotifier | None = None,
    env_path: Path | None = None,
    mt5_trader: MT5Trader | None = None,
    cloud_trader: CloudTrader | None = None,
) -> FastAPI:
    """Build the FastAPI dashboard application."""
    cfg = settings or Settings()
    dhan = dhan_client or DhanHQClient(cfg)
    feed = public_feed or PublicNSEFeed()
    tg = notifier or TelegramNotifier(cfg)
    mt5 = mt5_trader or (MT5Trader(cfg) if is_mt5_available() else None)
    cloud = cloud_trader or CloudTrader(cfg)
    store = PaperStore(cfg.paper_state_file, cfg.trades_log_file, cfg.paper_capital_inr)
    memory = TradeMemoryEngine(cfg.data_dir)
    protections = ProtectionManager()
    watchlist: list[WatchlistItem] = [item.model_copy() for item in DEFAULT_WATCHLIST]
    resolved_env_path = env_path or Path(".env")
    locks_file = cfg.data_dir / "locked_signals.json"
    notified_actions: dict[tuple[str, str], str] = {}
    reversal_warnings: set[tuple[str, str]] = set()

    def _load_locks() -> dict[tuple[str, str], ScanSignal]:
        if not locks_file.exists():
            return {}
        try:
            raw = json.loads(locks_file.read_text(encoding="utf-8"))
            return {
                (item["symbol"], item["timeframe"]): ScanSignal.model_validate(item)
                for item in raw
            }
        except Exception:
            return {}

    def _save_locks(locks: dict[tuple[str, str], ScanSignal]) -> None:
        locks_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = locks_file.with_suffix(".tmp")
        tmp.write_text(
            json.dumps([sig.model_dump() for sig in locks.values()], indent=2),
            encoding="utf-8",
        )
        tmp.replace(locks_file)

    def _pfx_for(sym: str, segment: str) -> str:
        su = sym.upper()
        if segment == "CRYPTO" or su.endswith("-USD") or su in ("XAUUSD", "XAGUSD", "EURUSD", "GBPUSD", "AUDUSD", "NZDUSD"):
            return "$"
        if su == "USDJPY":
            return "¥"
        if su in ("USDCAD", "USDCHF"):
            return ""
        return "Rs "

    active_tf_file = cfg.data_dir / "active_timeframe.txt"

    def _load_active_tf() -> str:
        if active_tf_file.exists():
            val = active_tf_file.read_text(encoding="utf-8").strip()
            if val in ("1m", "5m", "15m", "1h"):
                return val
        return cfg.scan_timeframe

    # Lock active BUY/SELL signals per (symbol, timeframe) until SL, Target 3, or confirmed opposite signal.
    locked_signals: dict[tuple[str, str], ScanSignal] = _load_locks()
    if tg.is_configured:
        notified_actions.update({k: sig.action for k, sig in locked_signals.items() if sig.action in ("BUY", "SELL")})
    lock_bar_ts: dict[tuple[str, str], int] = {}
    sl_cooldown: dict[tuple[str, str], tuple[str, float]] = {}
    last_trade_directions: dict[tuple[str, str], str] = {}
    pending_alerts: list[str] = []
    scan_lock = asyncio.Lock()

    def _clear_sig_warnings(symbol: str, timeframe: str) -> None:
        prefix = f"sig:{symbol}:{timeframe}:"
        for w in [w for w in reversal_warnings if isinstance(w[0], str) and w[0].startswith(prefix)]:
            reversal_warnings.discard(w)

    def _apply_signal_lock(
        item: WatchlistItem,
        timeframe: str,
        fresh: ScanSignal,
        live_candle=None,
        candles: list | None = None,
    ) -> ScanSignal:
        key = (item.symbol, timeframe)
        active = locked_signals.get(key)
        open_pos = next((p for p in store.state.open_positions if p.symbol == item.symbol), None)
        # Only use candle high/low wicks on bars AFTER entry; check all intervening bars so rapid 1m SL/T3 hits are never missed.
        if live_candle is not None and (active is not None or open_pos is not None):
            entry_ts = lock_bar_ts.setdefault(key, live_candle.ts)
            post_bars = [c for c in (candles or [live_candle]) if c.ts > entry_ts]
            if post_bars:
                hi = max(fresh.price, *(c.high for c in post_bars))
                lo = min(fresh.price, *(c.low for c in post_bars))
            else:
                hi = fresh.price
                lo = fresh.price
        else:
            hi = fresh.price
            lo = fresh.price
        now_ts = time.time()

        # Respect post-SL cooldown so we don't immediately re-lock a falling BUY right after SL hit
        cd = sl_cooldown.get(key)
        if cd is not None:
            cd_side, until_ts = cd
            if now_ts >= until_ts:
                sl_cooldown.pop(key, None)
            elif fresh.action == cd_side:
                fresh = fresh.model_copy(
                    update={
                        "action": "WAIT",
                        "confidence": 42,
                        "entry_price": None,
                        "stop_loss": None,
                        "target_1": None,
                        "target_2": None,
                        "target_3": None,
                        "reason": f"Post-SL cooldown active ({cd_side}) — waiting for fresh trend confirmation",
                    }
                )

        def _is_trend_broken(side: str, entry_px: float | None = None) -> bool:
            if side == "BUY":
                if fresh.action == "SELL":
                    return True
                return fresh.market_regime == "Strong Downtrend" and (entry_px is None or fresh.price <= entry_px)
            if fresh.action == "BUY":
                return True
            return fresh.market_regime == "Strong Uptrend" and (entry_px is None or fresh.price >= entry_px)

        # If user has an open paper position for this symbol, align SL/T3 unlock with live LTP auto-exit so Telegram always notifies.
        if open_pos is not None:
            open_sl_hit = (open_pos.side == "BUY" and fresh.price <= open_pos.stop_loss) or (
                open_pos.side == "SELL" and fresh.price >= open_pos.stop_loss
            )
            open_t3_hit = (open_pos.side == "BUY" and fresh.price >= open_pos.target_3) or (
                open_pos.side == "SELL" and fresh.price <= open_pos.target_3
            )
            if _is_trend_broken(open_pos.side):
                if fresh.action in ("BUY", "SELL"):
                    rkey = (open_pos.id, fresh.action)
                    if rkey not in reversal_warnings:
                        reversal_warnings.add(rkey)
                        pending_alerts.append(
                            f"🔄 <b>REVERSAL ALERT: {item.symbol} → {fresh.action} ({timeframe})</b>\n"
                            f"Open <b>{open_pos.side}</b> @ {open_pos.entry_price} reversed to <b>{fresh.action}</b> at LTP {fresh.price}.\n"
                            f"Reverse {item.symbol} to <b>{fresh.action}</b> (SL: {open_pos.stop_loss})."
                        )
                else:
                    rkey = (open_pos.id, "EXIT")
                    if rkey not in reversal_warnings:
                        reversal_warnings.add(rkey)
                        pending_alerts.append(
                            f"⚠️ <b>EXIT THE TRADE: {item.symbol} ({timeframe})</b>\n"
                            f"Open <b>{open_pos.side}</b> @ {open_pos.entry_price} is against trend ({fresh.market_regime}) at LTP {fresh.price}.\n"
                            f"Close <b>{open_pos.side}</b> now — wait for confirmation."
                        )
            if open_sl_hit or open_t3_hit:
                locked_signals.pop(key, None)
                lock_bar_ts.pop(key, None)
                notified_actions[key] = "WAIT"
                _clear_sig_warnings(item.symbol, timeframe)
                _save_locks(locked_signals)
                if open_sl_hit:
                    cd_sec = {"1m": 180, "5m": 600, "15m": 1800, "1h": 3600}.get(timeframe, 600)
                    sl_cooldown[key] = (open_pos.side, now_ts + cd_sec)
                return fresh.model_copy(
                    update={
                        "action": "WAIT",
                        "confidence": 40,
                        "entry_price": None,
                        "stop_loss": None,
                        "target_1": None,
                        "target_2": None,
                        "target_3": None,
                        "reason": f"{open_pos.side} {'Stop-Loss' if open_sl_hit else 'Target 3'} reached — trade exiting",
                    }
                )
            if active is None or active.action != open_pos.side:
                active = fresh.model_copy(
                    update={
                        "action": open_pos.side,
                        "confidence": 75,
                        "entry_price": open_pos.entry_price,
                        "stop_loss": open_pos.stop_loss,
                        "target_1": open_pos.target_1,
                        "target_2": open_pos.target_2,
                        "target_3": open_pos.target_3,
                        "reason": f"Active Open {open_pos.side} Position (Tracking until SL / Target 3)",
                    }
                )
            else:
                active = active.model_copy(
                    update={
                        "entry_price": open_pos.entry_price,
                        "stop_loss": open_pos.stop_loss,
                        "target_1": open_pos.target_1,
                        "target_2": open_pos.target_2,
                        "target_3": open_pos.target_3,
                    }
                )
            updated_open = active.model_copy(
                update={
                    "price": fresh.price,
                    "change_pct": fresh.change_pct,
                    "rsi": fresh.rsi,
                    "adx": fresh.adx,
                    "vwap": fresh.vwap,
                    "volume_ratio": fresh.volume_ratio,
                    "candle_pattern": fresh.candle_pattern,
                    "market_regime": fresh.market_regime,
                    "hist_win_rate": fresh.hist_win_rate,
                    "hist_trades": fresh.hist_trades,
                    "ema_fast": fresh.ema_fast,
                    "ema_slow": fresh.ema_slow,
                    "chart_closes": fresh.chart_closes,
                    "chart_candles": fresh.chart_candles,
                    "chart_ema_fast": fresh.chart_ema_fast,
                    "chart_ema_slow": fresh.chart_ema_slow,
                }
            )
            locked_signals[key] = updated_open
            if live_candle is not None:
                lock_bar_ts[key] = live_candle.ts
            _save_locks(locked_signals)
            return updated_open

        if active is not None:
            is_trailed_lock = active.entry_price is not None and active.stop_loss is not None and (
                (active.action == "BUY" and active.stop_loss >= active.entry_price)
                or (active.action == "SELL" and active.stop_loss <= active.entry_price)
            )
            closed_post_bars = [
                c for c in (candles or [])
                if live_candle is not None and c.ts > lock_bar_ts.get(key, live_candle.ts) and c.ts < live_candle.ts
            ]
            closed_sl = (
                active.stop_loss is not None
                and (
                    (active.action == "BUY" and any(c.close <= active.stop_loss for c in closed_post_bars))
                    or (active.action == "SELL" and any(c.close >= active.stop_loss for c in closed_post_bars))
                )
            )
            live_sl = (
                active.stop_loss is not None
                and (
                    (active.action == "BUY" and fresh.price <= active.stop_loss)
                    or (active.action == "SELL" and fresh.price >= active.stop_loss)
                )
            )
            sl_streak_map = getattr(app.state, "_sl_breach_streak", None)
            if sl_streak_map is None:
                sl_streak_map = {}
                app.state._sl_breach_streak = sl_streak_map
            if live_sl:
                sl_streak_map[key] = int(sl_streak_map.get(key, 0)) + 1
            else:
                sl_streak_map[key] = 0
            sl_hit = bool(closed_sl or (live_sl and sl_streak_map.get(key, 0) >= 2))
            if sl_hit:
                sl_streak_map[key] = 0
            t3_hit = (active.action == "BUY" and active.target_3 is not None and hi >= active.target_3) or (
                active.action == "SELL" and active.target_3 is not None and lo <= active.target_3
            )
            # Unlock only on SL/T3 hit or a confirmed opposite BUY/SELL signal (never drop to WAIT on a small pullback)
            trend_broken = open_pos is None and (
                (active.action == "BUY" and fresh.action == "SELL")
                or (active.action == "SELL" and fresh.action == "BUY")
            )

            if sl_hit or t3_hit or trend_broken:
                locked_signals.pop(key, None)
                lock_bar_ts.pop(key, None)
                _save_locks(locked_signals)
                if sl_hit:
                    is_profit_trail = active.entry_price is not None and (
                        (active.action == "BUY" and active.stop_loss is not None and active.stop_loss >= active.entry_price)
                        or (active.action == "SELL" and active.stop_loss is not None and active.stop_loss <= active.entry_price)
                    )
                    notified_actions[key] = "WAIT"
                    cd_sec = {"1m": 180, "5m": 600, "15m": 1800, "1h": 3600}.get(timeframe, 600)
                    sl_cooldown[key] = (active.action, now_ts + cd_sec)
                    if open_pos is None:
                        sig_tid = f"sig:{item.symbol}:{timeframe}:{active.entry_price}"
                        htf_tf = {"1m": "5m", "5m": "15m", "15m": "1h"}.get(timeframe, "1h")
                        htf_b = htf_cache.get((item.symbol, htf_tf), (0.0, None))[1]
                        if sig_tid not in memory.state.open_snapshots:
                            memory.record_entry(
                                sig_tid,
                                item.symbol,
                                active.action,  # type: ignore[arg-type]
                                "signal",
                                float(active.entry_price or fresh.price),
                                float(active.stop_loss or fresh.price),
                                signal=active,
                                htf_bias=htf_b,
                            )
                        pnl_est = round(
                            (float(active.stop_loss or fresh.price) - float(active.entry_price or fresh.price))
                            * (1 if active.action == "BUY" else -1),
                            4,
                        )
                        memory.record_close(
                            sig_tid,
                            item.symbol,
                            active.action,  # type: ignore[arg-type]
                            "signal",
                            float(active.entry_price or fresh.price),
                            float(active.stop_loss or fresh.price),
                            pnl_est,
                            "Trailing SL Hit" if is_profit_trail else "Stop-Loss Hit",
                        )
                        skey_warn = (f"sig:{item.symbol}:{timeframe}:{active.entry_price}", "SL")
                        if skey_warn not in reversal_warnings:
                            reversal_warnings.add(skey_warn)
                            if is_profit_trail:
                                pending_alerts.append(
                                    f"✅ <b>TRAILING SL HIT (PROFIT LOCKED): {item.symbol} ({timeframe})</b>\n"
                                    f"Signal <b>{active.action}</b> @ {active.entry_price} closed at trailed SL ({active.stop_loss}) "
                                    f"at LTP {fresh.price}. Dashboard reset to WAIT until fresh signal!"
                                )
                            else:
                                pending_alerts.append(
                                    f"🛑 <b>STOP-LOSS HIT: {item.symbol} ({timeframe})</b>\n"
                                    f"Signal <b>{active.action}</b> @ {active.entry_price} hit SL ({active.stop_loss}) "
                                    f"at LTP {fresh.price}. Wait before re-entry!"
                                )
                    _clear_sig_warnings(item.symbol, timeframe)
                    if fresh.action == active.action:
                        fresh = fresh.model_copy(
                            update={
                                "action": "WAIT",
                                "confidence": 40,
                                "entry_price": None,
                                "stop_loss": None,
                                "target_1": None,
                                "target_2": None,
                                "target_3": None,
                                "reason": (
                                    f"Trailing SL Hit ({active.stop_loss}) — trade closed, waiting for new setup"
                                    if is_profit_trail
                                    else f"Stop-Loss Hit ({active.stop_loss}) — cooling down before re-entry"
                                ),
                            }
                        )
                elif trend_broken:
                    notified_actions[key] = "WAIT"
                    _clear_sig_warnings(item.symbol, timeframe)
                    # If fresh is already a confirmed opposite BUY/SELL, run_scan_cycle sends the unified CHANGE SIGNAL alert.
                    if fresh.action == "WAIT":
                        skey_warn = (f"sig:{item.symbol}:{timeframe}:{active.entry_price}", "EXIT")
                        if skey_warn not in reversal_warnings:
                            reversal_warnings.add(skey_warn)
                            pending_alerts.append(
                                f"⚠️ <b>EXIT THE TRADE: {item.symbol} ({timeframe})</b>\n"
                                f"Previous <b>{active.action}</b> @ {active.entry_price} is now against trend "
                                f"({fresh.market_regime}) at LTP {fresh.price}.\n"
                                f"Action: <b>Close {active.action}</b> or tighten SL ({active.stop_loss}). "
                                f"Wait for confirmation before opening an opposite trade!"
                            )
                    if fresh.action == active.action:
                        fresh = fresh.model_copy(
                            update={
                                "action": "WAIT",
                                "confidence": 42,
                                "entry_price": None,
                                "stop_loss": None,
                                "target_1": None,
                                "target_2": None,
                                "target_3": None,
                                "reason": f"Trend reversed ({fresh.market_regime}) — previous {active.action} cleared",
                            }
                        )
                elif t3_hit:
                    if open_pos is None and active.action in ("BUY", "SELL"):
                        sig_tid = f"sig:{item.symbol}:{timeframe}:{active.entry_price}"
                        pnl_est = round(
                            abs(float(active.target_3 or fresh.price) - float(active.entry_price or fresh.price)),
                            4,
                        )
                        memory.record_close(
                            sig_tid,
                            item.symbol,
                            active.action,  # type: ignore[arg-type]
                            "signal",
                            float(active.entry_price or fresh.price),
                            float(active.target_3 or fresh.price),
                            pnl_est,
                            "Target 3 Hit",
                        )
                    notified_actions[key] = "WAIT"
                    tp_cd = {"1m": 120, "5m": 300, "15m": 900, "1h": 1800}.get(timeframe, 300)
                    sl_cooldown[key] = (active.action, now_ts + tp_cd)
                    if open_pos is None:
                        skey_warn = (f"sig:{item.symbol}:{timeframe}:{active.entry_price}", "TP3")
                        if skey_warn not in reversal_warnings:
                            reversal_warnings.add(skey_warn)
                            pending_alerts.append(
                                f"🎯 <b>TARGET 3 HIT — SIGNAL RESET: {item.symbol} ({timeframe})</b>\n"
                                f"Signal <b>{active.action}</b> @ {active.entry_price} reached T3 ({active.target_3}) "
                                f"at LTP {fresh.price}. Resetting for next setup!"
                            )
                    _clear_sig_warnings(item.symbol, timeframe)
                    if fresh.action == active.action:
                        fresh = fresh.model_copy(
                            update={
                                "action": "WAIT",
                                "confidence": 45,
                                "entry_price": None,
                                "stop_loss": None,
                                "target_1": None,
                                "target_2": None,
                                "target_3": None,
                                "reason": f"Target 3 Hit ({active.target_3}) — signal automatically reset",
                            }
                        )
            else:
                new_sl = open_pos.stop_loss if open_pos is not None else active.stop_loss
                if open_pos is None and active.stop_loss is not None:
                    is_buy = active.action == "BUY"
                    hit_t2 = active.target_2 is not None and (
                        (fresh.price >= active.target_2 if timeframe == "1m" else hi >= active.target_2)
                        if is_buy
                        else (fresh.price <= active.target_2 if timeframe == "1m" else lo <= active.target_2)
                    )
                    hit_t1 = active.target_1 is not None and (
                        (fresh.price >= active.target_1 if timeframe == "1m" else hi >= active.target_1)
                        if is_buy
                        else (fresh.price <= active.target_1 if timeframe == "1m" else lo <= active.target_1)
                    )
                    can_trail_t2 = active.target_1 is not None and (active.stop_loss < active.target_1 if is_buy else active.stop_loss > active.target_1)
                    can_trail_t1 = active.entry_price is not None and (active.stop_loss < active.entry_price if is_buy else active.stop_loss > active.entry_price)
                    if hit_t2 and can_trail_t2:
                        new_sl = active.target_1
                        tkey = (f"sig:{item.symbol}:{timeframe}:{active.entry_price}", "T2")
                        if tkey not in reversal_warnings:
                            reversal_warnings.add(tkey)
                            pending_alerts.append(
                                f"📌 <b>ADJUST THE TRAIL: {item.symbol} ({timeframe})</b>\n"
                                f"Target 2 Hit — Move SL from {active.stop_loss} → <b>T1 ({new_sl})</b>."
                            )
                    elif hit_t1 and can_trail_t1:
                        new_sl = active.entry_price
                        tkey = (f"sig:{item.symbol}:{timeframe}:{active.entry_price}", "T1")
                        if tkey not in reversal_warnings:
                            reversal_warnings.add(tkey)
                            pending_alerts.append(
                                f"📌 <b>ADJUST THE TRAIL: {item.symbol} ({timeframe})</b>\n"
                                f"Target 1 Hit — Move SL from {active.stop_loss} → <b>Breakeven ({new_sl})</b>."
                            )
                # Sideways / Reversal Market Anomaly Protection: lock profit early & alert on Telegram
                is_sideways_anom = (fresh.adx > 0 and fresh.adx < 16.0) or ("Choppy" in fresh.market_regime) or ("Sideways" in fresh.market_regime)
                is_rev_anom = fresh.action in ("BUY", "SELL") and fresh.action != active.action and fresh.confidence >= 74
                if (is_sideways_anom or is_rev_anom) and active.entry_price is not None and new_sl is not None:
                    is_buy_a = active.action == "BUY"
                    risk_a = abs(float(active.entry_price) - float(active.stop_loss or active.entry_price))
                    profit_a = (fresh.price - active.entry_price) if is_buy_a else (active.entry_price - fresh.price)
                    anom_key = (f"sig:{item.symbol}:{timeframe}:{active.entry_price}", "ANOMALY")
                    if open_pos is not None and profit_a >= max(risk_a * 0.75, 1e-9):
                        lock_px = round(
                            active.entry_price + (profit_a * 0.25 if is_buy_a else -profit_a * 0.25),
                            4,
                        )
                        if (is_buy_a and lock_px > new_sl) or ((not is_buy_a) and lock_px < new_sl):
                            new_sl = lock_px
                            open_pos.stop_loss = new_sl
                            store.save()
                            if anom_key not in reversal_warnings:
                                reversal_warnings.add(anom_key)
                                pending_alerts.append(
                                    f"⚠️ <b>SIDEWAYS / ANOMALY PROFIT LOCK: {item.symbol} ({timeframe})</b>\n"
                                    f"Market turned <b>{fresh.market_regime}</b> (ADX {fresh.adx}). "
                                    f"Auto-tightened SL → <b>{new_sl}</b> to lock profit &amp; prevent SL hit!"
                                )
                    elif anom_key not in reversal_warnings:
                        reversal_warnings.add(anom_key)
                        pending_alerts.append(
                            f"⚠️ <b>MARKET ANOMALY ALERT: {item.symbol} ({timeframe})</b>\n"
                            f"Active <b>{active.action}</b> facing <b>{fresh.market_regime}</b> (ADX {fresh.adx}, {fresh.reason}). Monitor or tighten SL!"
                        )
                if new_sl != active.stop_loss and live_candle is not None:
                    # Reset wick baseline to the trail bar so pre-trail candle wicks never falsely trigger the newly moved SL
                    lock_bar_ts[key] = live_candle.ts
                updated = active.model_copy(
                    update={
                        "stop_loss": new_sl,
                        "price": fresh.price,
                        "change_pct": fresh.change_pct,
                        "rsi": fresh.rsi,
                        "adx": fresh.adx,
                        "vwap": fresh.vwap,
                        "volume_ratio": fresh.volume_ratio,
                        "candle_pattern": fresh.candle_pattern,
                        "market_regime": fresh.market_regime,
                        "hist_win_rate": fresh.hist_win_rate,
                        "hist_trades": fresh.hist_trades,
                        "ema_fast": fresh.ema_fast,
                        "ema_slow": fresh.ema_slow,
                        "chart_closes": fresh.chart_closes,
                        "chart_candles": fresh.chart_candles,
                        "chart_ema_fast": fresh.chart_ema_fast,
                        "chart_ema_slow": fresh.chart_ema_slow,
                        "chart_pulse": fresh.chart_pulse,
                        "chart_markers": fresh.chart_markers,
                        "qptp_dir": fresh.qptp_dir,
                    }
                )
                locked_signals[key] = updated
                _save_locks(locked_signals)
                return updated

        if fresh.action in ("BUY", "SELL"):
            _clear_sig_warnings(item.symbol, timeframe)
            locked_signals[key] = fresh
            if live_candle is not None:
                lock_bar_ts[key] = live_candle.ts
            _save_locks(locked_signals)
        return fresh

    htf_cache: dict[tuple[str, str], tuple[float, Literal["BULL", "BEAR", "NEUTRAL"]]] = {}

    async def _fetch_htf_bias(item: WatchlistItem, timeframe: str) -> Literal["BULL", "BEAR", "NEUTRAL"] | None:
        htf_map = {"1m": "5m", "5m": "15m", "15m": "1h"}
        htf = htf_map.get(timeframe)
        if not htf:
            return None
        ckey = (item.symbol, htf)
        now = time.time()
        cached = htf_cache.get(ckey)
        if cached and (now - cached[0]) < 45.0:
            return cached[1]
        htf_candles: list = []
        if cfg.has_dhan_credentials and item.dhan_security_id:
            try:
                htf_candles = await dhan.fetch_intraday_candles(
                    item.dhan_security_id,
                    item.dhan_segment,
                    item.dhan_instrument,
                    timeframe=htf,
                )
            except Exception:
                htf_candles = []
        if len(htf_candles) < 53:
            try:
                htf_candles = await feed.fetch_candles(item.yahoo_symbol, timeframe=htf)
            except Exception:
                return None
        if len(htf_candles) >= 53:
            bias = get_htf_bias(htf_candles[:-1])
            htf_cache[ckey] = (now, bias)
            return bias
        return None

    async def _run_background_loop() -> None:
        cycle = 0
        while True:
            if cfg.on_demand_scan_only or not cfg.enable_background_scanner:
                # On-Demand mode: never generate unsolicited BUY/SELL signals,
                # but ALWAYS monitor open positions & active locked signals so TP1/TP2 Trailing SL & Exit alerts fire!
                if store.state.open_positions or (tg.is_configured and locked_signals):
                    try:
                        watch_syms = {p.symbol for p in store.state.open_positions} | {k[0] for k in locked_signals}
                        price_map: dict[str, float] = {}
                        for sym in watch_syms:
                            item = next((w for w in watchlist if w.symbol == sym), None)
                            if item is not None:
                                bar = await feed.fetch_live_tick(item.yahoo_symbol, timeframe=getattr(app.state, "active_timeframe", cfg.scan_timeframe))
                                if bar is not None:
                                    price_map[sym] = round(bar.close, price_precision(item.symbol, item.dhan_segment, bar.close))
                        if price_map:
                            closed_trades, milestone_events = store.evaluate_auto_exits(price_map)
                            for msg in milestone_events:
                                pending_alerts.append(msg)
                            for ct in closed_trades:
                                memory.record_close(ct.id, ct.symbol, ct.side, "paper", ct.entry_price, ct.exit_price, ct.pnl_inr, ct.reason)
                                emoji = "✅" if ct.pnl_inr >= 0 else "🛑"
                                pending_alerts.append(
                                    f"{emoji} <b>{html_escape(ct.symbol)} {html_escape(ct.side)} Closed</b> ({html_escape(ct.reason)})\n"
                                    f"Entry: {ct.entry_price} → Exit: {ct.exit_price}\n"
                                    f"PnL: <b>{ct.pnl_inr:+.2f}</b>"
                                )
                            # Also evaluate TP1/TP2/TP3/SL milestones & sideways anomalies for active scanned signals
                            for (lk_sym, lk_tf), lk_sig in list(locked_signals.items()):
                                if lk_sig.action in ("BUY", "SELL") and cycle % 3 == 0:
                                    try:
                                        await app.state.run_scan_cycle(lk_tf, target_symbol=lk_sym)
                                        continue
                                    except Exception:
                                        pass
                                px = price_map.get(lk_sym)
                                item = next((w for w in watchlist if w.symbol == lk_sym), None)
                                if px is not None and item is not None:
                                    from dhan_bot.scanner import Candle
                                    tick_bar = Candle(ts=int(time.time()), open=px, high=px, low=px, close=px, volume=0.0)
                                    _apply_signal_lock(item, lk_tf, lk_sig, live_candle=tick_bar)
                            cycle += 1
                            if tg.is_configured and pending_alerts:
                                alerts_to_send = list(pending_alerts)
                                pending_alerts.clear()
                                for msg in alerts_to_send:
                                    if not await tg.send_message(msg):
                                        pending_alerts.append(msg)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.warning("Open-position alert monitor error: %s", exc)
                qb_tick = getattr(app.state, "qb_watch_tick", None)
                qb_active = bool(getattr(app.state, "qb_watch_state", {}).get("active"))
                if qb_tick is not None and qb_active:
                    try:
                        await qb_tick()
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.warning("QuantBots 24/7 watch error: %s", exc)
                await asyncio.sleep(4 if qb_active else 5)
                continue
            active_tf = getattr(app.state, "active_timeframe", cfg.scan_timeframe)
            other_tfs = [tf for tf in ("1m", "5m", "15m") if tf != active_tf]
            # Always keep 1m monitored frequently alongside active_tf so fast 1m entries and exits are never missed
            if active_tf != "1m" and "1m" in other_tfs:
                extra = "1m" if (cycle % 2 == 0) else next((tf for tf in other_tfs if tf != "1m"), "1m")
                tfs = [active_tf, extra]
            else:
                tfs = [active_tf] + ([other_tfs[cycle % len(other_tfs)]] if other_tfs else [])
            cycle += 1
            for bg_tf in tfs:
                try:
                    await app.state.run_scan_cycle(bg_tf)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning("Background scan (%s) error: %s", bg_tf, exc)
            qb_tick = getattr(app.state, "qb_watch_tick", None)
            if qb_tick is not None and bool(getattr(app.state, "qb_watch_state", {}).get("active")):
                try:
                    await qb_tick()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning("QuantBots 24/7 watch error: %s", exc)
            await asyncio.sleep(max(2, min(cfg.background_scan_sec, 3)))

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        bg_task: asyncio.Task[None] | None = asyncio.create_task(_run_background_loop())
        try:
            yield
        finally:
            if bg_task is not None:
                bg_task.cancel()
                try:
                    await bg_task
                except asyncio.CancelledError:
                    pass
            if pending_prov_task is not None and not pending_prov_task.done():
                pending_prov_task.cancel()
                try:
                    await pending_prov_task
                except asyncio.CancelledError:
                    pass
            await dhan.close()
            await feed.close()
            await tg.close()
            await cloud.close()
            if mt5 is not None:
                mt5.shutdown()

    def _effective_pin() -> str:
        return (cfg.dashboard_pin or cfg.qp_access_key).strip()

    _session_secret = (_effective_pin() or secrets.token_hex(16)).encode("utf-8")

    def _sign_session(email: str) -> str:
        payload = email.strip() or "dashboard-user"
        sig = hmac.new(_session_secret, payload.encode("utf-8"), hashlib.sha256).hexdigest()
        return f"{payload}|{sig}"

    def _verify_session(cookie_val: str | None) -> str | None:
        if not cookie_val or "|" not in cookie_val:
            return None
        payload, sig = cookie_val.rsplit("|", 1)
        expected_sig = hmac.new(_session_secret, payload.encode("utf-8"), hashlib.sha256).hexdigest()
        if hmac.compare_digest(sig, expected_sig):
            return payload
        return None

    def _require_pin(
        x_dashboard_pin: str | None = Header(default=None),
        pin: str | None = Query(default=None),
        dhan_session: str | None = Cookie(default=None),
    ) -> None:
        expected = _effective_pin()
        if not expected and not cfg.google_client_id.strip():
            return
        if _verify_session(dhan_session) is not None:
            return
        provided = (x_dashboard_pin or pin or "").strip()
        if expected and hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
            return
        raise HTTPException(status_code=401, detail="Invalid or missing DASHBOARD_PIN.")

    app = FastAPI(title="Dhan Market Scanner & Trading Dashboard", version="0.1.0", lifespan=lifespan)

    @app.get("/api/auth/status")
    async def auth_status(dhan_session: str | None = Cookie(default=None)) -> dict[str, object]:
        sess_user = _verify_session(dhan_session)
        pin_req = bool(_effective_pin() or cfg.google_client_id.strip())
        return {
            "pin_required": pin_req,
            "google_oauth_enabled": bool(cfg.google_client_id.strip() and cfg.google_client_secret.strip()),
            "authenticated": (not pin_req) or (sess_user is not None),
            "user_email": sess_user,
        }

    @app.post("/api/auth/login")
    async def auth_login(request: Request) -> JSONResponse:
        body = await request.json()
        email = str(body.get("email") or "").strip()
        password = str(body.get("password") or "").strip()
        expected = _effective_pin()
        req_email = cfg.auth_email.strip().lower()
        if req_email and email.lower() != req_email:
            raise HTTPException(status_code=401, detail="Invalid email or password.")
        if expected and not hmac.compare_digest(password.encode("utf-8"), expected.encode("utf-8")):
            raise HTTPException(status_code=401, detail="Invalid email or password.")
        resp = JSONResponse({"authenticated": True, "user_email": email or "admin"})
        resp.set_cookie("dhan_session", _sign_session(email or "admin"), httponly=True, samesite="lax", max_age=86400 * 7)
        return resp

    @app.post("/api/auth/logout")
    async def auth_logout() -> JSONResponse:
        resp = JSONResponse({"authenticated": False})
        resp.delete_cookie("dhan_session")
        return resp

    @app.get("/api/auth/google/login")
    async def google_oauth_login(request: Request):
        cid = cfg.google_client_id.strip()
        csec = cfg.google_client_secret.strip()
        if not cid or not csec:
            raise HTTPException(
                status_code=400,
                detail="Google OAuth not configured yet. Add GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET, and ALLOWED_GOOGLE_EMAILS to .env or Vercel Environment Variables.",
            )
        redir = cfg.google_redirect_uri.strip() or str(request.url_for("google_oauth_callback"))
        params = urlencode({
            "client_id": cid,
            "redirect_uri": redir,
            "response_type": "code",
            "scope": "openid email profile",
            "prompt": "select_account",
        })
        return RedirectResponse(f"https://accounts.google.com/o/oauth2/v2/auth?{params}")

    @app.get("/api/auth/google/callback", name="google_oauth_callback")
    async def google_oauth_callback(request: Request, code: str = Query(default="")):
        cid = cfg.google_client_id.strip()
        csec = cfg.google_client_secret.strip()
        if not code or not cid or not csec:
            raise HTTPException(status_code=400, detail="Missing Google OAuth code or client config.")
        redir = cfg.google_redirect_uri.strip() or str(request.url_for("google_oauth_callback"))
        async with httpx.AsyncClient(timeout=15.0) as hc:
            tok_r = await hc.post(
                "https://oauth2.googleapis.com/token",
                data={"code": code, "client_id": cid, "client_secret": csec, "redirect_uri": redir, "grant_type": "authorization_code"},
            )
            if tok_r.status_code >= 400:
                raise HTTPException(status_code=401, detail="Google token exchange failed.")
            access_token = tok_r.json().get("access_token", "")
            user_r = await hc.get("https://www.googleapis.com/oauth2/v3/userinfo", headers={"Authorization": f"Bearer {access_token}"})
            if user_r.status_code >= 400:
                raise HTTPException(status_code=401, detail="Failed to fetch Google user profile.")
            email = str(user_r.json().get("email") or "").strip().lower()
        allowed = [e.strip().lower() for e in cfg.allowed_google_emails.split(",") if e.strip()]
        if allowed and email not in allowed:
            raise HTTPException(status_code=403, detail=f"Gmail '{email}' is not in ALLOWED_GOOGLE_EMAILS.")
        resp = RedirectResponse("/")
        resp.set_cookie("dhan_session", _sign_session(email), httponly=True, samesite="lax", max_age=86400 * 7)
        return resp

    @app.middleware("http")
    async def _no_store_api(request: Request, call_next):
        resp = await call_next(request)
        if request.url.path.startswith("/api/") or request.url.path == "/health":
            resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
            resp.headers["Pragma"] = "no-cache"
        return resp

    def _detect_lan_url() -> str | None:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect(("8.8.8.8", 80))
                ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return f"http://{ip}:{cfg.server_port}"
        except Exception:
            pass
        return None

    lan_url = _detect_lan_url()
    app.state.settings = cfg
    app.state.store = store
    app.state.trade_memory = memory
    app.state.protections = protections
    latest_signals_file = cfg.data_dir / "latest_signals.json"
    app.state.latest_signals_by_tf = {}
    if latest_signals_file.exists():
        try:
            raw_sig_map = json.loads(latest_signals_file.read_text(encoding="utf-8"))
            if isinstance(raw_sig_map, dict):
                for tf_k, sig_list in raw_sig_map.items():
                    if isinstance(sig_list, list):
                        app.state.latest_signals_by_tf[str(tf_k)] = [ScanSignal(**item) for item in sig_list]
        except Exception:
            app.state.latest_signals_by_tf = {}

    def _save_latest_signals() -> None:
        try:
            latest_signals_file.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                tf_k: [s.model_dump() for s in sig_list]
                for tf_k, sig_list in app.state.latest_signals_by_tf.items()
            }
            latest_signals_file.write_text(json.dumps(payload), encoding="utf-8")
        except Exception:
            pass
    app.state.watchlist = watchlist
    app.state.last_background_scan_ts = None
    app.state.last_scan_errors = []
    app.state.last_mt5_error = None
    app.state.last_mt5_info = None
    app.state.mt5_trader = mt5
    app.state.last_cloud_error = None
    app.state.last_cloud_info = None
    app.state.cloud_trader = cloud
    pending_prov_task: asyncio.Task[None] | None = None
    last_cloud_tg_err: tuple[str, float] = ("", 0.0)
    outbound_ip_cache: tuple[str, float] = ("", 0.0)
    app.state.htf_cache = htf_cache
    app.state.active_timeframe = _load_active_tf()
    custom_strategy_file = cfg.data_dir / "custom_strategy.json"
    try:
        app.state.custom_strategy_rule = (
            json.loads(custom_strategy_file.read_text(encoding="utf-8")).get("rule_text", "")
            if custom_strategy_file.exists()
            else ""
        )
    except Exception:
        app.state.custom_strategy_rule = ""

    def _finalize_scan(
        item: WatchlistItem,
        timeframe: str,
        candles: list,
        source: Literal["dhan", "nse_public"],
        htf_bias: Literal["BULL", "BEAR", "NEUTRAL"] | None,
    ) -> ScanSignal:
        sig = analyze_symbol(
            item.symbol,
            item.display_name,
            timeframe,
            candles[:-1],
            source=source,
            dhan_security_id=item.dhan_security_id,
            dhan_segment=item.dhan_segment,
            htf_bias=htf_bias,
        )
        if getattr(app.state, "custom_strategy_rule", ""):
            sig = apply_custom_strategy_signal(app.state.custom_strategy_rule, sig, candles[:-1], htf_bias=htf_bias)
        live_bar = candles[-1]
        prev_closed = candles[-2]
        if sig.action == "WAIT" and len(candles) >= 53:
            eval_candles = list(candles)
            if live_bar.volume <= 0 and prev_closed.volume > 0:
                # Tick feeds without tick volume should not falsely fail volume checks during live forming bars
                eval_candles[-1] = live_bar.__class__(
                    ts=live_bar.ts,
                    open=live_bar.open,
                    high=live_bar.high,
                    low=live_bar.low,
                    close=live_bar.close,
                    volume=prev_closed.volume,
                )
            live_sig = analyze_symbol(
                item.symbol,
                item.display_name,
                timeframe,
                eval_candles,
                source=source,
                dhan_security_id=item.dhan_security_id,
                dhan_segment=item.dhan_segment,
                htf_bias=htf_bias,
            )
            if getattr(app.state, "custom_strategy_rule", ""):
                live_sig = apply_custom_strategy_signal(app.state.custom_strategy_rule, live_sig, eval_candles, htf_bias=htf_bias)
            live_rng = max(live_bar.high - live_bar.low, 0.0)
            live_body = abs(live_bar.close - live_bar.open)
            min_pct = 0.00008 if item.dhan_segment == "FX" else (0.00018 if item.dhan_segment == "COMMODITY" else 0.00028)
            min_body = max(live_rng * 0.35, live_bar.close * min_pct)
            if live_sig.confidence >= 74 and (live_sig.adx <= 0 or live_sig.adx >= 19.5 or live_sig.qptp_dir != 0) and (
                (
                    live_sig.action == "BUY"
                    and live_bar.close > live_bar.open
                    and live_bar.close > prev_closed.close
                    and live_body >= min_body
                    and not (htf_bias == "BEARISH" and live_sig.ema_fast < live_sig.ema_slow and live_sig.qptp_dir != 1)
                    and (live_sig.stop_loss is None or live_bar.close > live_sig.stop_loss)
                ) or (
                    live_sig.action == "SELL"
                    and live_bar.close < live_bar.open
                    and live_bar.close < prev_closed.close
                    and live_body >= min_body
                    and not (htf_bias == "BULLISH" and live_sig.ema_fast > live_sig.ema_slow and live_sig.qptp_dir != -1)
                    and (live_sig.stop_loss is None or live_bar.close < live_sig.stop_loss)
                )
            ):
                sig = live_sig.model_copy(update={"reason": f"Early Live Entry: {live_sig.reason}"})
        prec = price_precision(item.symbol, item.dhan_segment, live_bar.close)
        closed_price = sig.price
        is_limit_setup = (
            sig.action in ("BUY", "SELL")
            and sig.entry_price is not None
            and (
                (sig.action == "BUY" and sig.entry_price < closed_price)
                or (sig.action == "SELL" and sig.entry_price > closed_price)
            )
        )
        sig.price = round(live_bar.close, prec)
        # Ensure the live forming candle is always present at the end of chart_candles
        live_chart_bar = {
            "t": live_bar.ts,
            "o": round(live_bar.open, prec),
            "h": round(live_bar.high, prec),
            "l": round(live_bar.low, prec),
            "c": round(live_bar.close, prec),
        }
        updated_candles = list(sig.chart_candles)
        updated_closes = list(sig.chart_closes)
        updated_ema_fast = list(sig.chart_ema_fast)
        updated_ema_slow = list(sig.chart_ema_slow)
        extra_qptp: dict[str, object] = {}
        if not updated_candles or updated_candles[-1].get("t", 0) < live_bar.ts:
            updated_candles.append(live_chart_bar)
            updated_closes.append(live_chart_bar["c"])
            if updated_ema_fast:
                k_fast = 2.0 / 10.0
                updated_ema_fast.append(round(live_bar.close * k_fast + updated_ema_fast[-1] * (1.0 - k_fast), prec))
            if updated_ema_slow:
                k_slow = 2.0 / 22.0
                updated_ema_slow.append(round(live_bar.close * k_slow + updated_ema_slow[-1] * (1.0 - k_slow), prec))
            if len(updated_candles) > 250:
                updated_candles = updated_candles[-250:]
                updated_closes = updated_closes[-250:]
                updated_ema_fast = updated_ema_fast[-250:]
                updated_ema_slow = updated_ema_slow[-250:]
            from dhan_bot.quant_pulse import compute_quant_pulse as _cqp
            qptp_live = _cqp(candles, prec=prec)
            extra_qptp = {
                "chart_pulse": qptp_live.chart_pulse,
                "chart_markers": qptp_live.chart_markers,
                "qptp_dir": qptp_live.direction,
                "qptp_major_reversal": qptp_live.major_reversal,
            }
        else:
            prev_bar = updated_candles[-1]
            merged_live_bar = {
                "t": int(prev_bar.get("t", live_bar.ts)),
                "o": prev_bar["o"],
                "h": round(max(float(prev_bar["h"]), live_bar.high, live_bar.close), prec),
                "l": round(min(float(prev_bar["l"]), live_bar.low, live_bar.close), prec),
                "c": live_chart_bar["c"],
            }
            updated_candles[-1] = merged_live_bar
            if updated_closes:
                updated_closes[-1] = merged_live_bar["c"]
            if len(updated_ema_fast) >= 2:
                k_fast = 2.0 / 10.0
                updated_ema_fast[-1] = round(live_bar.close * k_fast + updated_ema_fast[-2] * (1.0 - k_fast), prec)
            if len(updated_ema_slow) >= 2:
                k_slow = 2.0 / 22.0
                updated_ema_slow[-1] = round(live_bar.close * k_slow + updated_ema_slow[-2] * (1.0 - k_slow), prec)
        sig = sig.model_copy(
            update={
                "chart_candles": updated_candles,
                "chart_closes": updated_closes,
                "chart_ema_fast": updated_ema_fast,
                "chart_ema_slow": updated_ema_slow,
                **extra_qptp,
            }
        )
        # Preserve early Pullback LIMIT entry zones; only re-anchor immediate market entries to live price
        if sig.action in ("BUY", "SELL") and sig.entry_price is not None and sig.stop_loss is not None:
            is_buy = sig.action == "BUY"
            orig_risk = abs(sig.entry_price - sig.stop_loss)
            runaway_lvl = sig.target_3 if (is_limit_setup and timeframe == "1m" and sig.target_3 is not None) else sig.target_1
            past_t1 = runaway_lvl is not None and (
                (is_buy and live_bar.close >= runaway_lvl) or (not is_buy and live_bar.close <= runaway_lvl)
            )
            still_valid = (live_bar.close > sig.stop_loss and not past_t1) if is_buy else (live_bar.close < sig.stop_loss and not past_t1)
            if past_t1 and (item.symbol, timeframe) not in locked_signals:
                sig = sig.model_copy(
                    update={
                        "action": "WAIT",
                        "confidence": 44,
                        "entry_price": None,
                        "stop_loss": None,
                        "target_1": None,
                        "target_2": None,
                        "target_3": None,
                        "reason": "Price already extended past T1 — waiting for clean pullback entry",
                    }
                )
            elif is_limit_setup:
                if (item.symbol, timeframe) not in locked_signals and not past_t1:
                    sl_broken = (is_buy and live_bar.close <= sig.stop_loss) or (not is_buy and live_bar.close >= sig.stop_loss)
                    if sl_broken:
                        sig = sig.model_copy(
                            update={
                                "action": "WAIT",
                                "confidence": 42,
                                "entry_price": None,
                                "stop_loss": None,
                                "target_1": None,
                                "target_2": None,
                                "target_3": None,
                                "reason": "Pullback broke SL before limit trigger — setup invalidated",
                            }
                        )
                    elif (is_buy and sig.price > sig.entry_price) or (not is_buy and sig.price < sig.entry_price):
                        sig = sig.model_copy(
                            update={"reason": f"{sig.action} LIMIT @ {sig.entry_price}: {sig.reason}"}
                        )
            elif sig.price != sig.entry_price and still_valid and orig_risk > 0:
                risk = max(abs(sig.price - sig.stop_loss), orig_risk)
                tp_mults = (0.75, 1.35, 2.0) if timeframe == "1m" else (1.0, 2.0, 3.0)
                sign = 1 if is_buy else -1
                sig = sig.model_copy(
                    update={
                        "entry_price": sig.price,
                        "stop_loss": round(sig.price - sign * risk, prec),
                        "target_1": round(sig.price + sign * risk * tp_mults[0], prec),
                        "target_2": round(sig.price + sign * risk * tp_mults[1], prec),
                        "target_3": round(sig.price + sign * risk * tp_mults[2], prec),
                    }
                )
        # Do not emit a fresh BUY/SELL if the currently forming candle is already moving hard against it
        if sig.action == "BUY" and (
            (sig.stop_loss is not None and live_bar.close <= sig.stop_loss)
            or (live_bar.close < live_bar.open and live_bar.close < sig.ema_fast)
        ):
            sig = sig.model_copy(
                update={
                    "action": "WAIT",
                    "confidence": 42,
                    "entry_price": None,
                    "stop_loss": None,
                    "target_1": None,
                    "target_2": None,
                    "target_3": None,
                    "reason": "Live candle dropping below fast EMA/SL — BUY blocked until bounce confirms",
                }
            )
        elif sig.action == "SELL" and (
            (sig.stop_loss is not None and live_bar.close >= sig.stop_loss)
            or (live_bar.close > live_bar.open and live_bar.close > sig.ema_fast)
        ):
            sig = sig.model_copy(
                update={
                    "action": "WAIT",
                    "confidence": 42,
                    "entry_price": None,
                    "stop_loss": None,
                    "target_1": None,
                    "target_2": None,
                    "target_3": None,
                    "reason": "Live candle rallying above fast EMA/SL — SELL blocked",
                }
            )
        sig, _ = memory.apply_rules(sig, htf_bias=htf_bias)
        return _apply_signal_lock(item, timeframe, sig, live_candle=live_bar, candles=candles)

    async def _scan_item(item: WatchlistItem, timeframe: str, errors: list[str]) -> ScanSignal | None:
        # Use closed candles (candles[:-1]) for stable Signal/Conf/SL/Targets,
        # and use candles[-1] for live LTP, wick-SL detection, and counter-candle guard.
        htf_task = asyncio.create_task(_fetch_htf_bias(item, timeframe))
        if cfg.has_dhan_credentials and item.dhan_security_id:
            try:
                candles = await dhan.fetch_intraday_candles(
                    item.dhan_security_id,
                    item.dhan_segment,
                    item.dhan_instrument,
                    timeframe=timeframe,
                )
                if len(candles) >= 53:
                    if timeframe in ("5m", "15m", "1h"):
                        htf_cache[(item.symbol, timeframe)] = (time.time(), get_htf_bias(candles[:-1]))
                    htf_bias = await htf_task
                    return _finalize_scan(item, timeframe, candles, "dhan", htf_bias)
            except Exception as exc:
                logger.warning("Dhan chart error for %s: %s", item.symbol, exc)

        try:
            candles = await feed.fetch_candles(item.yahoo_symbol, timeframe=timeframe)
            if len(candles) >= 53:
                if timeframe in ("5m", "15m", "1h"):
                    htf_cache[(item.symbol, timeframe)] = (time.time(), get_htf_bias(candles[:-1]))
                htf_bias = await htf_task
                return _finalize_scan(item, timeframe, candles, "nse_public", htf_bias)
            htf_task.cancel()
            errors.append(f"{item.symbol}: insufficient bars ({len(candles)})")
        except Exception as exc:
            htf_task.cancel()
            logger.warning("Scan failed for %s: %s", item.symbol, exc)
            errors.append(f"{item.symbol}: {exc}")
            return None
        return None

    @app.get("/", response_class=HTMLResponse)
    @app.get("/dashboard", response_class=HTMLResponse)
    @app.get("/quantbots", response_class=HTMLResponse)
    async def quantbots_dashboard() -> HTMLResponse:
        qb_path = STATIC_INDEX.parent / "trading_bot_dashboard.html"
        return HTMLResponse(
            content=qb_path.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0", "Pragma": "no-cache"},
        )

    @app.get("/classic", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(
            content=STATIC_INDEX.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0", "Pragma": "no-cache"},
        )

    register_quantbots_routes(
        app,
        cfg=cfg,
        feed=feed,
        store=store,
        memory=memory,
        notifier=tg,
        require_pin=_require_pin,
        sign_session=_sign_session,
        effective_pin=_effective_pin,
    )

    @app.get("/health")
    async def health() -> dict[str, object]:
        return {
            "status": "ok",
            "build": "live-chart-sync-v36",
            "active_timeframe": app.state.active_timeframe,
            "trading_mode": cfg.trading_mode,
            "dhan_configured": cfg.has_dhan_credentials,
            "mt5_supported": mt5 is not None or is_mt5_available(),
            "mt5_enabled": cfg.mt5_enabled,
            "lan_url": lan_url,
            "cloud_enabled": cfg.cloud_enabled and cloud.is_configured,
            "cloud_provider": cfg.cloud_provider if (cfg.cloud_enabled and cloud.is_configured) else None,
            "cloud_configured": cloud.is_configured,
            "cloud_connected": bool((getattr(app.state, "last_cloud_info", None) or {}).get("connected")),
            "cloud_timeframe": cfg.cloud_timeframe,
            "cloud_allow_live_trading": cfg.cloud_allow_live_trading,
            "last_cloud_error": getattr(app.state, "last_cloud_error", None),
            "telegram_configured": tg.is_configured,
            "last_telegram_error": getattr(tg, "last_error", None),
            "pin_required": bool(cfg.dashboard_pin.strip()),
            "background_scanner": cfg.enable_background_scanner,
            "on_demand_scan_only": cfg.on_demand_scan_only,
            "memory_rules_count": sum(1 for r in memory.state.rules if r.enabled),
            "last_background_scan_ts": app.state.last_background_scan_ts,
        }

    async def run_scan_cycle(
        timeframe: str,
        target_symbol: str | None = None,
        force_fresh: bool = False,
    ) -> list[ScanSignal]:
        async with scan_lock:
            errors: list[str] = []
            items_to_scan = watchlist
            if target_symbol:
                sym_u = target_symbol.strip().upper()
                items_to_scan = [w for w in watchlist if w.symbol == sym_u]
                if not items_to_scan:
                    raise HTTPException(status_code=404, detail=f"Symbol '{sym_u}' not in watchlist.")
            if force_fresh:
                for w in items_to_scan:
                    lk_existing = locked_signals.get((w.symbol, timeframe))
                    if lk_existing is not None and lk_existing.action in ("BUY", "SELL"):
                        continue
                    locked_signals.pop((w.symbol, timeframe), None)
                    lock_bar_ts.pop((w.symbol, timeframe), None)
                _save_locks(locked_signals)
            results = await asyncio.gather(*[_scan_item(item, timeframe, errors) for item in items_to_scan])
            signals = [sig for sig in results if sig is not None]
            if target_symbol:
                existing = [s for s in app.state.latest_signals_by_tf.get(timeframe, []) if s.symbol != target_symbol.strip().upper()]
                app.state.latest_signals_by_tf[timeframe] = signals + existing
            else:
                app.state.latest_signals_by_tf[timeframe] = signals
            price_map = {s.symbol: s.price for s in signals}
            closed_trades, milestone_events = store.evaluate_auto_exits(price_map)
            if closed_trades:
                cd_sec = {"1m": 180, "5m": 600, "15m": 1800, "1h": 3600}.get(timeframe, 600)
                for ct in closed_trades:
                    memory.record_close(ct.id, ct.symbol, ct.side, "paper", ct.entry_price, ct.exit_price, ct.pnl_inr, ct.reason)
                    for lk in [k for k in locked_signals if k[0] == ct.symbol]:
                        locked_signals.pop(lk, None)
                        lock_bar_ts.pop(lk, None)
                        notified_actions[lk] = "WAIT"
                        _clear_sig_warnings(lk[0], lk[1])
                    if "SL" in ct.reason or "Stop-Loss" in ct.reason:
                        for tf_k in ("1m", "5m", "15m", "1h"):
                            sl_cooldown[(ct.symbol, tf_k)] = (ct.side, time.time() + cd_sec)
                _save_locks(locked_signals)

            # Queue milestone & closed-trade messages first so they are never lost if Telegram is temporarily offline or busy
            exited_symbols = {
                p.symbol
                for p in store.state.open_positions
                if (p.id, "EXIT") in reversal_warnings
                or (p.id, "BUY") in reversal_warnings
                or (p.id, "SELL") in reversal_warnings
            }
            for msg in milestone_events:
                if any(f": {sym}<" in msg for sym in exited_symbols):
                    continue
                pending_alerts.append(msg)
            for ct in closed_trades:
                emoji = "✅" if ct.pnl_inr >= 0 else "🛑"
                pending_alerts.append(
                    f"{emoji} <b>{html_escape(ct.symbol)} {html_escape(ct.side)} Closed</b> ({html_escape(ct.reason)})\n"
                    f"Entry: {ct.entry_price} → Exit: {ct.exit_price}\n"
                    f"PnL: <b>{ct.pnl_inr:+.2f}</b>"
                )

            # Optional local MetaTrader 5 automated execution
            if cfg.mt5_enabled and mt5 is not None and timeframe == cfg.mt5_timeframe:
                if getattr(mt5, "_using_real_mt5", False):
                    # Real Windows MetaTrader5 C-extension can block 60s+ on IPC if terminal64.exe is unresponsive;
                    # run it in a background thread so /api/scan returns immediately (<2s).
                    if not getattr(app.state, "_mt5_sync_busy", False):
                        import threading

                        app.state._mt5_sync_busy = True

                        def _bg_mt5_sync(sig_copy: list[ScanSignal]) -> None:
                            try:
                                mt5.sync_signals(sig_copy)
                                app.state.last_mt5_error = None
                            except MT5Error as exc:
                                app.state.last_mt5_error = str(exc)
                                logger.warning("MT5 auto-trade error: %s", exc)
                            finally:
                                app.state._mt5_sync_busy = False

                        threading.Thread(target=_bg_mt5_sync, args=(list(signals),), daemon=True).start()
                else:
                    try:
                        mt5_events = mt5.sync_signals(signals)
                        app.state.last_mt5_error = None
                        for ev in mt5_events:
                            act = str(ev.get("action") or "")
                            bot_sym = str(ev.get("bot_symbol") or "")
                            sig_ref = next((s for s in signals if s.symbol == bot_sym), None)
                            if act in ("BUY", "BUY_LIMIT", "SELL", "SELL_LIMIT"):
                                side_lit: Literal["BUY", "SELL"] = "BUY" if act.startswith("BUY") else "SELL"
                                memory.record_entry(
                                    str(ev.get("order_ticket") or bot_sym),
                                    bot_sym,
                                    side_lit,
                                    "mt5",
                                    float(ev.get("price") or 0.0),
                                    float(ev.get("sl") or 0.0),
                                    signal=sig_ref,
                                )
                            elif act == "CLOSE":
                                memory.record_close(
                                    str(ev.get("ticket") or bot_sym),
                                    bot_sym,
                                    "BUY" if ev.get("side") == "BUY" else "SELL",
                                    "mt5",
                                    float(ev.get("price") or 0.0),
                                    float(ev.get("price") or 0.0),
                                    float(ev.get("profit") or 0.0),
                                    str(ev.get("reason") or "MT5 Close"),
                                )
                            details = (
                                f"Price: {ev['price']} | SL: {ev['sl']} | TP: {ev['tp']}"
                                if "sl" in ev
                                else (f"New SL: {ev['new_sl']}" if "new_sl" in ev else f"Price: {ev.get('price', '-')}")
                            )
                            pending_alerts.append(
                                f"🤖 <b>MT5 AUTO-TRADE: {html_escape(str(ev.get('action')))} {html_escape(str(ev.get('mt5_symbol')))}</b>\n"
                                f"Lot: {ev.get('volume', '-')} | {html_escape(details)}"
                            )
                    except (MT5Error, TimeoutError) as exc:
                        app.state.last_mt5_error = str(exc)
                        logger.warning("MT5 auto-trade error: %s", exc)

            # Optional 24/7 Cloud/Mobile automated execution (MetaApi MT5 Cloud or OANDA v20)
            nonlocal last_cloud_tg_err
            target_cloud_tf = (
                getattr(app.state, "active_timeframe", cfg.scan_timeframe)
                if cfg.cloud_timeframe == "sync"
                else cfg.cloud_timeframe
            )
            if cfg.cloud_enabled and cloud.is_configured and timeframe == target_cloud_tf:
                try:
                    cloud_events = await cloud.sync_signals(signals)
                    app.state.last_cloud_error = cloud.last_error
                    if not app.state.last_cloud_error:
                        app.state.last_cloud_info = {
                            **(getattr(app.state, "last_cloud_info", None) or {}),
                            "connected": True,
                            "provider": cfg.cloud_provider,
                        }
                    for ev in cloud_events:
                        details = (
                            f"Price: {ev['price']} | SL: {ev['sl']} | TP: {ev['tp']}"
                            if "sl" in ev
                            else (f"New SL: {ev['new_sl']}" if "new_sl" in ev else "")
                        )
                        pending_alerts.append(
                            f"☁️ <b>CLOUD AUTO-TRADE ({html_escape(str(ev.get('provider', '')).upper())}): {html_escape(str(ev.get('action')))} {html_escape(str(ev.get('symbol')))}</b>\n"
                            + (html_escape(details) if details else "Position updated")
                        )
                except (CloudTraderError, Exception) as exc:
                    err_str = str(exc)
                    app.state.last_cloud_error = err_str
                    logger.warning("Cloud auto-trade error: %s", err_str)
                    low_err = err_str.lower()
                    transient_startup = "terminal starting" in low_err or "auto-deploying" in low_err or "cooldown" in low_err
                    now_ts = time.time()
                    if not transient_startup and (err_str != last_cloud_tg_err[0] or (now_ts - last_cloud_tg_err[1]) > 300):
                        last_cloud_tg_err = (err_str, now_ts)
                        pending_alerts.append(
                            f"⚠️ <b>CLOUD AUTO-TRADE ISSUE</b>\n{html_escape(err_str)}"
                        )

            # Send Telegram alerts for reversals, milestones, closed trades, and new BUY/SELL setups
            if tg.is_configured:
                alerts_to_send = list(pending_alerts)
                pending_alerts.clear()
                for msg in alerts_to_send:
                    if not await tg.send_message(msg):
                        pending_alerts.append(msg)
                for s in signals:
                    skey = (s.symbol, timeframe)
                    if s.action in ("BUY", "SELL") and notified_actions.get(skey) != s.action:
                        pfx = _pfx_for(s.symbol, s.dhan_segment)
                        icon = "🟢" if s.action == "BUY" else "🔴"
                        prev_dir = last_trade_directions.get(skey)
                        sym_esc = html_escape(s.symbol)
                        if prev_dir in ("BUY", "SELL") and prev_dir != s.action:
                            header = (
                                f"🔄 <b>REVERSAL: {sym_esc} → {s.action} ({timeframe})</b>\n"
                                f"⚠️ <b>CANCEL YOUR {prev_dir} TRADE &amp; TAKE {s.action} SIDE!</b>"
                            )
                        else:
                            header = f"{icon} <b>{s.action} SIGNAL: {sym_esc} ({timeframe})</b>"
                        is_limit_order = s.entry_price is not None and (
                            (s.action == "BUY" and s.entry_price < s.price)
                            or (s.action == "SELL" and s.entry_price > s.price)
                        )
                        entry_tag = f"{pfx}{s.entry_price} ({s.action} LIMIT)" if is_limit_order else f"{pfx}{s.entry_price}"
                        sent = await tg.send_message(
                            f"{header}\n"
                            f"Conf: <b>{s.confidence}%</b> | Regime: {html_escape(s.market_regime)}\n"
                            f"Entry: <b>{entry_tag}</b> | LTP: {pfx}{s.price}\n"
                            f"SL: {pfx}{s.stop_loss}\n"
                            f"T1: {pfx}{s.target_1} | T2: {pfx}{s.target_2} | T3: {pfx}{s.target_3}\n"
                            f"<i>{html_escape(s.reason)}</i>"
                        )
                        if sent:
                            notified_actions[skey] = s.action
                            last_trade_directions[skey] = s.action
                    elif s.action == "WAIT":
                        prev_notified = notified_actions.get(skey)
                        if prev_notified in ("BUY", "SELL"):
                            pfx = _pfx_for(s.symbol, s.dhan_segment)
                            sent = await tg.send_message(
                                f"🔀 <b>CHANGE: {html_escape(s.symbol)} ({timeframe}) → WAIT</b>\n"
                                f"Previous <b>{prev_notified}</b> shifted to <b>WAIT</b> at LTP {pfx}{s.price}.\n"
                                f"<i>{html_escape(s.reason)}</i>"
                            )
                            if sent:
                                notified_actions[skey] = "WAIT"
                        else:
                            notified_actions[skey] = "WAIT"
            if len(pending_alerts) > 30:
                del pending_alerts[:-30]

            signals.sort(key=lambda s: (s.action == "WAIT", -s.confidence))
            app.state.last_background_scan_ts = time.time()
            app.state.last_scan_errors = errors
            _save_latest_signals()
            return signals

    app.state.run_scan_cycle = run_scan_cycle

    def _build_councils(sigs: list[ScanSignal]) -> dict[str, object]:
        return {
            s.symbol: evaluate_quant_council(
                s.model_dump(),
                protection_status=protections.evaluate(s.symbol, timeframe=s.timeframe),
            )
            for s in sigs
        }

    @app.get("/api/protections", dependencies=[Depends(_require_pin)])
    async def get_protections() -> dict[str, object]:
        return protections.status()

    @app.post("/api/protections/toggle", dependencies=[Depends(_require_pin)])
    async def toggle_protections() -> dict[str, object]:
        protections.config.enabled = not protections.config.enabled
        return protections.status()

    @app.get("/api/latest-signals", dependencies=[Depends(_require_pin)])
    async def get_latest_signals(
        timeframe: Literal["1m", "5m", "15m", "1h"] = Query(default=cfg.scan_timeframe),
    ) -> dict[str, object]:
        saved = app.state.latest_signals_by_tf.get(timeframe) or []
        verdicts = {s.symbol: build_deeepr_verdict(s, memory) for s in saved}
        return {
            "timeframe": timeframe,
            "signals": [s.model_dump() for s in saved],
            "verdicts": verdicts,
            "quant_councils": _build_councils(saved),
            "protections": protections.status(),
            "custom_strategy": getattr(app.state, "custom_strategy_rule", ""),
            "memory": memory.summary(),
        }

    @app.get("/api/scan", dependencies=[Depends(_require_pin)])
    async def scan_market(
        timeframe: Literal["1m", "5m", "15m", "1h"] = Query(default=cfg.scan_timeframe),
        trigger: Literal["manual", "auto"] = Query(default="manual"),
        symbol: str | None = Query(default=None),
        fresh: bool = Query(default=False),
    ) -> dict[str, object]:
        app.state.active_timeframe = timeframe
        active_tf_file.parent.mkdir(parents=True, exist_ok=True)
        active_tf_file.write_text(timeframe, encoding="utf-8")
        if trigger == "manual" and symbol:
            sym_u = symbol.strip().upper()
            lk = locked_signals.get((sym_u, timeframe))
            has_open = any(p.symbol == sym_u for p in store.state.open_positions)
            if lk is not None and not has_open and lk.adx > 0 and lk.adx < 14.5:
                locked_signals.pop((sym_u, timeframe), None)
                lock_bar_ts.pop((sym_u, timeframe), None)
                _clear_sig_warnings(sym_u, timeframe)
                _save_locks(locked_signals)
        signals = await run_scan_cycle(timeframe, target_symbol=symbol, force_fresh=fresh)
        verdicts = {s.symbol: build_deeepr_verdict(s, memory) for s in signals}

        dhan_connected = False
        dhan_balance: float | None = None
        if cfg.has_dhan_credentials:
            try:
                fund = await dhan.get_fundlimit() if hasattr(dhan, "get_fundlimit") else await dhan.get_fund_limit()
                dhan_connected = True
                bal = fund.get("availabelBalance") or fund.get("availableBalance")
                if bal is not None:
                    dhan_balance = float(bal)
            except Exception:
                dhan_connected = False

        return {
            "trading_mode": cfg.trading_mode,
            "dhan_connected": dhan_connected,
            "dhan_client_id": cfg.dhan_client_id if cfg.has_dhan_credentials else None,
            "dhan_balance": dhan_balance,
            "cloud_enabled": cfg.cloud_enabled and cloud.is_configured,
            "cloud_provider": cfg.cloud_provider if (cfg.cloud_enabled and cloud.is_configured) else None,
            "cloud_configured": cloud.is_configured,
            "cloud_connected": bool((getattr(app.state, "last_cloud_info", None) or {}).get("connected")),
            "last_cloud_error": getattr(app.state, "last_cloud_error", None),
            "telegram_configured": tg.is_configured,
            "background_scanner": cfg.enable_background_scanner,
            "on_demand_scan_only": cfg.on_demand_scan_only,
            "trigger": trigger,
            "mt5_supported": mt5 is not None or is_mt5_available(),
            "mt5_enabled": cfg.mt5_enabled,
            "lan_url": lan_url,
            "scan_errors": app.state.last_scan_errors,
            "memory": memory.summary(),
            "protections": protections.status(),
            "quant_councils": _build_councils(signals),
            "custom_strategy": getattr(app.state, "custom_strategy_rule", ""),
            "verdicts": verdicts,
            "signals": [s.model_dump() for s in signals],
        }

    @app.get("/api/live-candle", dependencies=[Depends(_require_pin)])
    async def get_live_candle(
        symbol: str = Query(...),
        timeframe: Literal["1m", "5m", "15m", "1h"] = Query(default="1m"),
    ) -> dict[str, object]:
        sym = symbol.strip().upper()
        item = next((w for w in watchlist if w.symbol == sym), None)
        if item is None:
            raise HTTPException(status_code=404, detail=f"Symbol '{sym}' not in watchlist.")
        bar = None
        if cfg.has_dhan_credentials and item.dhan_security_id:
            try:
                d_bars = await dhan.fetch_intraday_candles(
                    item.dhan_security_id,
                    item.dhan_segment,
                    item.dhan_instrument,
                    timeframe=timeframe,
                )
                if d_bars:
                    bar = d_bars[-1]
            except Exception:
                bar = None
        if bar is None:
            bar = await feed.fetch_live_tick(item.yahoo_symbol, timeframe=timeframe)
        if bar is None:
            raise HTTPException(status_code=503, detail=f"Live tick unavailable for {sym}.")
        prec = price_precision(item.symbol, item.dhan_segment, bar.close)
        return {
            "symbol": item.symbol,
            "timeframe": timeframe,
            "ltp": round(bar.close, prec),
            "precision": prec,
            "bar": {
                "t": bar.ts,
                "o": round(bar.open, prec),
                "h": round(bar.high, prec),
                "l": round(bar.low, prec),
                "c": round(bar.close, prec),
            },
        }

    @app.get("/api/live-prices", dependencies=[Depends(_require_pin)])
    async def get_live_prices(
        timeframe: Literal["1m", "5m", "15m", "1h"] = Query(default="1m"),
    ) -> dict[str, object]:
        async def _one(item: WatchlistItem) -> tuple[str, float] | None:
            if item.dhan_segment not in ("CRYPTO", "COMMODITY", "FX", "COMEX", "FOREX"):
                return None
            bar = await feed.fetch_live_tick(item.yahoo_symbol, timeframe=timeframe)
            if bar is None:
                return None
            prec = price_precision(item.symbol, item.dhan_segment, bar.close)
            return item.symbol, round(bar.close, prec)

        results = await asyncio.gather(*[_one(w) for w in watchlist], return_exceptions=True)
        prices: dict[str, float] = {}
        for res in results:
            if isinstance(res, tuple):
                sym, px = res
                prices[sym] = px
        return {"timeframe": timeframe, "prices": prices}

    @app.get("/api/portfolio", dependencies=[Depends(_require_pin)])
    async def get_portfolio() -> dict[str, object]:
        payload = store.state.model_dump()
        mt5_t = getattr(app.state, "mt5_trader", None)
        if mt5_t is not None and getattr(mt5_t, "_connected", False) and hasattr(mt5_t, "get_recent_closed_deals"):
            mt5_deals = mt5_t.get_recent_closed_deals(35)
            if mt5_deals:
                existing = list(payload.get("closed_trades") or [])
                payload["closed_trades"] = mt5_deals + existing
        return payload

    @app.post("/api/trade", dependencies=[Depends(_require_pin)])
    async def place_trade(req: TradeRequest) -> dict[str, object]:
        symbol = req.symbol.strip().upper()
        if cfg.trading_mode == "live":
            if not cfg.allow_live_trading:
                raise HTTPException(status_code=403, detail="ALLOW_LIVE_TRADING is false.")
            item = next((w for w in watchlist if w.symbol == symbol), None)
            if item is None or not item.dhan_security_id:
                raise HTTPException(
                    status_code=400,
                    detail=f"Dhan security_id is required to place live orders for {symbol}.",
                )
            try:
                resp = await dhan.place_order(
                    security_id=item.dhan_security_id,
                    exchange_segment=item.dhan_segment,
                    transaction_type=req.side,
                    quantity=req.quantity,
                )
                store.audit("dhan_live_order", {"symbol": symbol, "side": req.side, "resp": resp})
                return {"mode": "live", "message": f"Dhan live {req.side} {req.quantity} {symbol} submitted!", "order": resp}
            except DhanAPIError as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc

        pos = store.open_position(
            symbol=symbol,
            side=req.side,
            quantity=req.quantity,
            entry_price=req.entry_price,
            stop_loss=req.stop_loss,
            target_1=req.target_1,
            target_2=req.target_2,
            target_3=req.target_3,
        )
        sig_ref = next(
            (
                s
                for sig_list in app.state.latest_signals_by_tf.values()
                for s in sig_list
                if s.symbol == symbol
            ),
            None,
        )
        memory.record_entry(pos.id, symbol, req.side, "paper", pos.entry_price, pos.stop_loss, signal=sig_ref)
        return {
            "mode": "paper",
            "message": f"Paper {req.side} {req.quantity} {symbol} @ Rs {pos.entry_price} (SL: {pos.stop_loss}, T1/T2/T3: {pos.target_1}/{pos.target_2}/{pos.target_3})",
            "position": pos.model_dump(),
        }

    @app.post("/api/close/{position_id}", dependencies=[Depends(_require_pin)])
    async def close_trade(position_id: str, exit_price: float = Query(..., gt=0.0)) -> dict[str, object]:
        try:
            closed = store.close_position(position_id, exit_price, "Manual Dashboard Close")
            memory.record_close(closed.id, closed.symbol, closed.side, "paper", closed.entry_price, closed.exit_price, closed.pnl_inr, closed.reason)
            return closed.model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/dhan/settings", dependencies=[Depends(_require_pin)])
    async def update_dhan_settings(req: DhanSettingsRequest) -> dict[str, object]:
        cfg.dhan_client_id = req.dhan_client_id.strip()
        cfg.dhan_access_token = req.dhan_access_token.strip()
        if req.trading_mode == "live":
            cfg.allow_live_trading = True
        cfg.trading_mode = req.trading_mode

        _persist_env(
            resolved_env_path,
            {
                "DHAN_CLIENT_ID": cfg.dhan_client_id,
                "DHAN_ACCESS_TOKEN": cfg.dhan_access_token,
                "TRADING_MODE": cfg.trading_mode,
                "ALLOW_LIVE_TRADING": "true" if cfg.allow_live_trading else "false",
            },
        )

        if cfg.has_dhan_credentials:
            try:
                fund = await dhan.get_fund_limit()
                bal = fund.get("availabelBalance") or fund.get("availableBalance")
                return {
                    "connected": True,
                    "message": f"Dhan API connected! Available balance: Rs {bal}",
                }
            except DhanAPIError as exc:
                raise HTTPException(status_code=400, detail=f"Saved to .env, but Dhan verify failed: {exc}") from exc

        return {"connected": False, "message": "Settings saved (Paper mode)."}

    @app.get("/api/telegram/settings", dependencies=[Depends(_require_pin)])
    async def get_telegram_settings() -> dict[str, object]:
        tok = cfg.telegram_bot_token.strip()
        cid = cfg.telegram_chat_id.strip()
        masked = f"{'*' * max(4, len(tok) - 4)}{tok[-4:]}" if len(tok) >= 4 else ""
        return {"configured": bool(tok and cid), "chat_id": cid, "token_masked": masked}

    @app.post("/api/telegram/settings", dependencies=[Depends(_require_pin)])
    async def update_telegram_settings(req: TelegramSettingsRequest) -> dict[str, object]:
        new_tok = req.telegram_bot_token.strip()
        if new_tok and not new_tok.startswith("*"):
            cfg.telegram_bot_token = new_tok
        cfg.telegram_chat_id = req.telegram_chat_id.strip()
        _persist_env(
            resolved_env_path,
            {
                "TELEGRAM_BOT_TOKEN": cfg.telegram_bot_token,
                "TELEGRAM_CHAT_ID": cfg.telegram_chat_id,
            },
        )
        if tg.is_configured:
            if pending_alerts:
                queued = list(pending_alerts)
                pending_alerts.clear()
                for msg in queued:
                    if not await tg.send_message(msg):
                        pending_alerts.append(msg)
            if not req.send_test:
                return {"connected": True, "message": "Telegram settings synced."}
            sent = await tg.send_message(
                "🤖 <b>Dhan AI Trading Bot Connected!</b>\n"
                "You will now receive live BUY/SELL signals, Reversal alerts, and SL/Target updates here."
            )
            if not sent:
                raise HTTPException(
                    status_code=400,
                    detail="Saved to .env, but Telegram test message failed. Verify Bot Token, Chat ID, and click /start on your bot.",
                )
            return {"connected": True, "message": "Telegram connected! Test alert sent to your phone."}
        return {"connected": False, "message": "Telegram alerts disabled."}

    @app.post("/api/signals/reset", dependencies=[Depends(_require_pin)])
    async def reset_locked_signals(symbol: str | None = Query(default=None)) -> dict[str, object]:
        if symbol:
            sym_u = symbol.strip().upper()
            removed = 0
            for k in [k for k in locked_signals if k[0] == sym_u]:
                locked_signals.pop(k, None)
                lock_bar_ts.pop(k, None)
                notified_actions.pop(k, None)
                last_trade_directions.pop(k, None)
                sl_cooldown.pop(k, None)
                removed += 1
            for tf_k, sig_list in list(app.state.latest_signals_by_tf.items()):
                app.state.latest_signals_by_tf[tf_k] = [s for s in sig_list if s.symbol != sym_u]
            qb_reset = getattr(app.state, "qb_reset_signals", None)
            if callable(qb_reset):
                qb_reset(sym_u)
            else:
                qb_act = getattr(app.state, "qb_active_signals", None)
                if isinstance(qb_act, dict):
                    for ak in [k for k in qb_act if k[0].replace("/", "").upper() == sym_u or k[0].upper() == sym_u]:
                        qb_act.pop(ak, None)
            _save_locks(locked_signals)
            _save_latest_signals()
            return {"cleared": removed, "symbol": sym_u}

        count = len(locked_signals)
        locked_signals.clear()
        lock_bar_ts.clear()
        notified_actions.clear()
        last_trade_directions.clear()
        sl_cooldown.clear()
        reversal_warnings.clear()
        app.state.latest_signals_by_tf.clear()
        qb_reset = getattr(app.state, "qb_reset_signals", None)
        if callable(qb_reset):
            qb_reset(None)
        else:
            qb_act = getattr(app.state, "qb_active_signals", None)
            if isinstance(qb_act, dict):
                qb_act.clear()
        _save_locks(locked_signals)
        _save_latest_signals()
        return {"cleared": count, "symbol": None}

    @app.post("/api/watchlist/add", dependencies=[Depends(_require_pin)])
    async def add_watchlist(req: WatchlistAddRequest) -> dict[str, object]:
        raw = req.symbol.strip().upper().replace(".NS", "").replace("/", "")
        crypto_aliases = {"BTC", "ETH", "SOL", "BNB", "XRP", "DOGE", "ADA", "AVAX"}
        commodity_aliases = {"GOLD": ("XAUUSD", "GC=F"), "XAUUSD": ("XAUUSD", "GC=F"), "SILVER": ("XAGUSD", "SI=F"), "XAGUSD": ("XAGUSD", "SI=F")}
        fx_aliases = {"EURUSD", "GBPUSD", "USDJPY", "USDINR", "AUDUSD", "USDCAD", "USDCHF"}
        if raw in commodity_aliases:
            sym, yahoo_sym = commodity_aliases[raw]
            seg, inst = "COMMODITY", "FUTCOM"
        elif raw in fx_aliases:
            sym, yahoo_sym = raw, f"{raw}=X"
            seg, inst = "FX", "CURRENCY"
        elif raw in crypto_aliases:
            sym = f"{raw}-USD"
            yahoo_sym = sym
            seg, inst = "CRYPTO", "CRYPTO"
        elif raw.endswith("-USD") or raw.endswith("-INR"):
            sym = raw
            yahoo_sym = raw
            seg, inst = "CRYPTO", "CRYPTO"
        else:
            sym = raw
            yahoo_sym = f"{raw}.NS"
            seg, inst = "NSE_EQ", "EQUITY"

        existing = next((w for w in watchlist if w.symbol == sym), None)
        if existing:
            if req.dhan_security_id:
                existing.dhan_security_id = req.dhan_security_id.strip()
            return {"added": False, "updated": True, "symbol": sym}

        watchlist.append(
            WatchlistItem(
                symbol=sym,
                display_name=sym,
                yahoo_symbol=yahoo_sym,
                dhan_security_id=req.dhan_security_id.strip() if req.dhan_security_id else None,
                dhan_segment=seg,
                dhan_instrument=inst,
            )
        )
        return {"added": True, "symbol": sym}

    @app.get("/api/mt5/status", dependencies=[Depends(_require_pin)])
    async def get_mt5_status() -> dict[str, object]:
        available_pkg = mt5 is not None or is_mt5_available()
        info: dict[str, object] = {
            "mt5_supported": available_pkg,
            "mt5_enabled": cfg.mt5_enabled,
            "mt5_allow_live_trading": cfg.mt5_allow_live_trading,
            "mt5_lot_size": cfg.mt5_lot_size,
            "mt5_symbols": parse_mt5_symbols(cfg.mt5_symbols),
            "mt5_timeframe": cfg.mt5_timeframe,
            "mt5_order_mode": cfg.mt5_order_mode,
            "connected": False,
            "positions": [],
            "last_error": app.state.last_mt5_error,
        }
        if mt5 is not None and cfg.mt5_enabled:
            try:
                conn = mt5.connect()
                app.state.last_mt5_info = conn
                info.update(conn)
                info["positions"] = mt5.get_bot_positions()
            except MT5Error as exc:
                info["last_error"] = str(exc)
        elif app.state.last_mt5_info:
            info.update(app.state.last_mt5_info)
        return info

    @app.post("/api/mt5/settings", dependencies=[Depends(_require_pin)])
    async def update_mt5_settings(req: MT5SettingsRequest) -> dict[str, object]:
        nonlocal mt5
        cfg.mt5_enabled = req.mt5_enabled
        cfg.mt5_allow_live_trading = req.mt5_allow_live_trading
        cfg.mt5_lot_size = req.mt5_lot_size
        cfg.mt5_symbols = ",".join(parse_mt5_symbols(req.mt5_symbols))
        cfg.mt5_timeframe = req.mt5_timeframe
        cfg.mt5_order_mode = req.mt5_order_mode
        if req.mt5_login > 0:
            cfg.mt5_login = req.mt5_login
        if req.mt5_password.strip():
            cfg.mt5_password = req.mt5_password.strip()
        if req.mt5_server.strip():
            cfg.mt5_server = req.mt5_server.strip()
        if req.mt5_terminal_path.strip():
            cfg.mt5_terminal_path = req.mt5_terminal_path.strip()

        _persist_env(
            resolved_env_path,
            {
                "MT5_ENABLED": "true" if cfg.mt5_enabled else "false",
                "MT5_ALLOW_LIVE_TRADING": "true" if cfg.mt5_allow_live_trading else "false",
                "MT5_LOT_SIZE": str(cfg.mt5_lot_size),
                "MT5_SYMBOLS": cfg.mt5_symbols,
                "MT5_TIMEFRAME": cfg.mt5_timeframe,
                "MT5_ORDER_MODE": cfg.mt5_order_mode,
                "MT5_LOGIN": str(cfg.mt5_login),
                "MT5_SERVER": cfg.mt5_server,
                "MT5_TERMINAL_PATH": cfg.mt5_terminal_path,
            },
        )
        if cfg.mt5_enabled:
            if mt5 is None and is_mt5_available():
                mt5 = MT5Trader(cfg)
                app.state.mt5_trader = mt5
            if mt5 is None:
                return {
                    "connected": False,
                    "mt5_supported": False,
                    "message": "Settings saved. Cloud Linux servers cannot open MT5 directly — run start_mt5_autotrade.bat on your Windows PC alongside MetaTrader 5.",
                }
            try:
                conn = mt5.connect()
                app.state.last_mt5_info = conn
                app.state.last_mt5_error = None
                avail = list((conn.get("available_symbols") or {}).keys())
                missing = conn.get("missing_symbols") or []
                msg = f"MT5 Connected ({conn.get('trade_mode', 'demo').upper()} | Active: {', '.join(avail) or 'none'})"
                if missing:
                    msg += f" | Missing on broker (skipped): {', '.join(missing)}"
                return {"connected": True, "mt5_supported": True, "message": msg, **conn}
            except MT5Error as exc:
                app.state.last_mt5_error = str(exc)
                raise HTTPException(status_code=400, detail=f"Saved to .env, but MT5 connect failed: {exc}") from exc
        return {"connected": False, "mt5_supported": mt5 is not None or is_mt5_available(), "message": "MT5 auto-trading disabled."}

    async def _detect_outbound_ip() -> str:
        nonlocal outbound_ip_cache
        now_m = time.monotonic()
        if outbound_ip_cache[0] and (now_m - outbound_ip_cache[1]) < 600.0:
            return outbound_ip_cache[0]
        if not getattr(cloud, "_owns_http", False):
            return outbound_ip_cache[0]
        try:
            r = await cloud._http.get("https://api.ipify.org", timeout=2.0)
            ip_txt = r.text.strip()
            if r.status_code == 200 and ip_txt and len(ip_txt) <= 64 and "<" not in ip_txt:
                outbound_ip_cache = (ip_txt, now_m)
        except Exception:
            pass
        return outbound_ip_cache[0]

    @app.get("/api/cloud/status", dependencies=[Depends(_require_pin)])
    async def get_cloud_status() -> dict[str, object]:
        server_ip = await _detect_outbound_ip()
        info: dict[str, object] = {
            "cloud_enabled": cfg.cloud_enabled,
            "cloud_provider": cfg.cloud_provider,
            "cloud_configured": cloud.is_configured,
            "cloud_allow_live_trading": cfg.cloud_allow_live_trading,
            "cloud_lot_size": cfg.cloud_lot_size,
            "cloud_symbols": parse_mt5_symbols(cfg.cloud_symbols),
            "cloud_timeframe": cfg.cloud_timeframe,
            "metaapi_token_configured": bool(cfg.metaapi_token.strip()),
            "metaapi_account_id": cfg.metaapi_account_id,
            "metaapi_region": cfg.metaapi_region,
            "oanda_token_configured": bool(cfg.oanda_api_token.strip()),
            "oanda_account_id": cfg.oanda_account_id,
            "oanda_env": cfg.oanda_env,
            "delta_key_configured": bool(cfg.delta_api_key.strip()),
            "delta_secret_configured": bool(cfg.delta_api_secret.strip()),
            "delta_env": cfg.delta_env,
            "server_outbound_ip": server_ip,
            "connected": False,
            "last_error": app.state.last_cloud_error,
        }
        if cfg.cloud_enabled and cloud.is_configured:
            try:
                conn = await cloud.verify_connection()
                app.state.last_cloud_info = conn
                app.state.last_cloud_error = None
                info["last_error"] = None
                info.update(conn)
            except CloudTraderError as exc:
                err_msg = str(exc)
                low_err = err_msg.lower()
                info["last_error"] = err_msg
                app.state.last_cloud_error = err_msg
                if "403" in low_err or "top up" in low_err or "forbiddenerror" in low_err or "billing" in low_err:
                    info["deploy_blocked"] = True
                if not cloud.is_configured:
                    cfg.cloud_enabled = False
                info["cloud_enabled"] = cfg.cloud_enabled and cloud.is_configured
                info["metaapi_account_id"] = cfg.metaapi_account_id
                info["cloud_configured"] = cloud.is_configured
        elif app.state.last_cloud_info:
            info.update(app.state.last_cloud_info)
        return info

    @app.post("/api/cloud/settings", dependencies=[Depends(_require_pin)])
    async def update_cloud_settings(req: CloudSettingsRequest) -> dict[str, object]:
        nonlocal pending_prov_task
        if req.clear_saved:
            if pending_prov_task is not None and not pending_prov_task.done():
                pending_prov_task.cancel()
            pending_prov_task = None
            cfg.cloud_enabled = False
            cfg.metaapi_token = ""
            cfg.metaapi_account_id = ""
            cfg.metaapi_region = ""
            cfg.oanda_api_token = ""
            cfg.oanda_account_id = ""
            cfg.delta_api_key = ""
            cfg.delta_api_secret = ""
            cfg.delta_env = "demo"
            cloud._clear_caches()
            app.state.last_cloud_error = None
            app.state.last_cloud_info = None
        cfg.cloud_enabled = req.cloud_enabled
        cfg.cloud_provider = req.cloud_provider
        cfg.cloud_allow_live_trading = req.cloud_allow_live_trading
        cfg.cloud_lot_size = req.cloud_lot_size
        cfg.cloud_symbols = ",".join(parse_mt5_symbols(req.cloud_symbols))
        cfg.cloud_timeframe = req.cloud_timeframe
        if req.metaapi_token.strip():
            cfg.metaapi_token = CloudTrader._clean_token(req.metaapi_token)
        if req.metaapi_account_id.strip():
            cfg.metaapi_account_id = req.metaapi_account_id.strip()
        if req.metaapi_region.strip():
            cfg.metaapi_region = req.metaapi_region.strip().lower()
        if req.oanda_api_token.strip():
            cfg.oanda_api_token = req.oanda_api_token.strip()
        if req.oanda_account_id.strip():
            cfg.oanda_account_id = req.oanda_account_id.strip()
        cfg.oanda_env = req.oanda_env
        if req.delta_api_key.strip():
            cfg.delta_api_key = "".join(req.delta_api_key.split())
        if req.delta_api_secret.strip():
            cfg.delta_api_secret = "".join(req.delta_api_secret.split())
        cfg.delta_env = req.delta_env

        def _save_cloud_env() -> None:
            _persist_env(
                resolved_env_path,
                {
                    "CLOUD_ENABLED": "true" if cfg.cloud_enabled else "false",
                    "CLOUD_PROVIDER": cfg.cloud_provider,
                    "CLOUD_ALLOW_LIVE_TRADING": "true" if cfg.cloud_allow_live_trading else "false",
                    "CLOUD_LOT_SIZE": str(cfg.cloud_lot_size),
                    "CLOUD_SYMBOLS": cfg.cloud_symbols,
                    "CLOUD_TIMEFRAME": cfg.cloud_timeframe,
                    "METAAPI_TOKEN": cfg.metaapi_token,
                    "METAAPI_ACCOUNT_ID": cfg.metaapi_account_id,
                    "METAAPI_REGION": cfg.metaapi_region,
                    "OANDA_API_TOKEN": cfg.oanda_api_token,
                    "OANDA_ACCOUNT_ID": cfg.oanda_account_id,
                    "OANDA_ENV": cfg.oanda_env,
                    "DELTA_API_KEY": cfg.delta_api_key,
                    "DELTA_API_SECRET": cfg.delta_api_secret,
                    "DELTA_ENV": cfg.delta_env,
                },
            )

        def _format_cloud_msg(label: str, conn: dict[str, object]) -> str:
            avail = list((conn.get("available_symbols") or {}).keys())  # type: ignore[union-attr]
            missing = list(conn.get("missing_symbols") or [])  # type: ignore[arg-type]
            msg = f"{label} | Active: {', '.join(avail) or 'none'})"
            if missing:
                msg += f" | Missing on broker (skipped): {', '.join(missing)}"
            return msg

        has_mt5_login_inputs = bool(req.mt5_login.strip() or req.mt5_password or req.mt5_server.strip())
        wants_provision = (
            req.verify
            and cfg.cloud_enabled
            and cfg.cloud_provider == "metaapi"
            and has_mt5_login_inputs
            and (bool(req.mt5_password) or not cfg.metaapi_account_id.strip())
        )
        if wants_provision:
            try:
                prov = await cloud.provision_metaapi_account(
                    req.mt5_login,
                    req.mt5_password,
                    req.mt5_server,
                    req.metaapi_region,
                    transaction_id=req.metaapi_tx_id,
                    wait_for_accepted=False,
                )
            except (CloudTraderError, Exception) as exc:
                if not cloud.is_configured:
                    cfg.cloud_enabled = False
                _save_cloud_env()
                app.state.last_cloud_error = str(exc)
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            _save_cloud_env()
            if prov.get("validation_pending"):
                app.state.last_cloud_error = str(prov.get("message") or "")
                tx_id = str(prov.get("metaapi_tx_id") or "")
                delay_s = max(5.0, min(70.0, float(prov.get("retry_after_sec") or 62.0)))
                if pending_prov_task is not None and not pending_prov_task.done():
                    pending_prov_task.cancel()

                async def _finish_pending_provision() -> None:
                    try:
                        next_delay = delay_s
                        for _ in range(2):
                            await asyncio.sleep(next_delay)
                            if not cfg.cloud_enabled or cfg.cloud_provider != "metaapi" or cfg.metaapi_account_id.strip():
                                return
                            fin = await cloud.provision_metaapi_account(
                                req.mt5_login,
                                req.mt5_password,
                                req.mt5_server,
                                req.metaapi_region,
                                transaction_id=tx_id,
                                wait_for_accepted=False,
                            )
                            _save_cloud_env()
                            if fin.get("validation_pending"):
                                app.state.last_cloud_error = str(fin.get("message") or "")
                                next_delay = max(5.0, min(70.0, float(fin.get("retry_after_sec") or 62.0)))
                                continue
                            if fin.get("deploying"):
                                app.state.last_cloud_error = str(fin.get("message") or "")
                            else:
                                app.state.last_cloud_info = fin
                                app.state.last_cloud_error = None
                            return
                    except asyncio.CancelledError:
                        return
                    except Exception as bg_exc:
                        _save_cloud_env()
                        app.state.last_cloud_error = str(bg_exc)

                pending_prov_task = asyncio.create_task(_finish_pending_provision())
                return prov
            if prov.get("deploying"):
                app.state.last_cloud_error = str(prov.get("message") or "")
                return prov
            app.state.last_cloud_info = prov
            app.state.last_cloud_error = None
            label = f"MT5 Auto-Connected ({str(prov.get('trade_mode', 'demo')).upper()} #{prov.get('account_login') or req.mt5_login.strip()}"
            return {"connected": True, "message": _format_cloud_msg(label, prov), **prov}

        _save_cloud_env()
        if cfg.cloud_enabled:
            if not req.verify:
                return {"connected": cloud.is_configured, "message": "Cloud Auto-Trade settings synced."}
            try:
                conn = await cloud.verify_connection()
                app.state.last_cloud_info = conn
                app.state.last_cloud_error = None
                label = f"Cloud Auto-Trade ON ({str(conn.get('provider', '')).upper()} {str(conn.get('trade_mode', 'demo')).upper()}"
                return {
                    "connected": True,
                    "message": _format_cloud_msg(label, conn),
                    "metaapi_account_id": cfg.metaapi_account_id,
                    "metaapi_region": cfg.metaapi_region,
                    **conn,
                }
            except (CloudTraderError, Exception) as exc:
                if not cloud.is_configured:
                    cfg.cloud_enabled = False
                    _save_cloud_env()
                app.state.last_cloud_error = str(exc)
                raise HTTPException(status_code=400, detail=f"Saved, but Cloud connect failed: {exc}") from exc
        return {"connected": False, "message": "Cloud Auto-Trade disabled."}

    @app.get("/api/memory", dependencies=[Depends(_require_pin)])
    async def get_trade_memory() -> dict[str, object]:
        return memory.summary()

    @app.get("/api/watchlist", dependencies=[Depends(_require_pin)])
    async def get_watchlist_standby(
        timeframe: Literal["1m", "5m", "15m", "1h"] = Query(default=cfg.scan_timeframe),
    ) -> dict[str, object]:
        """Return all watchlist pairs and live LTP in Standby mode without generating BUY/SELL signals."""
        async def _price_for(w: WatchlistItem) -> tuple[str, float]:
            try:
                bar = await feed.fetch_live_tick(w.yahoo_symbol, timeframe=timeframe)
                if bar is not None:
                    prec = price_precision(w.symbol, w.dhan_segment, bar.close)
                    return w.symbol, round(bar.close, prec)
            except Exception:
                pass
            return w.symbol, 0.0

        px_results = await asyncio.gather(*[_price_for(w) for w in watchlist], return_exceptions=True)
        prices = {r[0]: r[1] for r in px_results if isinstance(r, tuple)}
        return {
            "timeframe": timeframe,
            "on_demand_scan_only": cfg.on_demand_scan_only,
            "pairs": [
                {
                    "symbol": w.symbol,
                    "display_name": w.display_name,
                    "dhan_segment": w.dhan_segment,
                    "price": prices.get(w.symbol, 0.0),
                    "action": "STANDBY",
                }
                for w in watchlist
            ],
        }

    @app.get("/api/candles", dependencies=[Depends(_require_pin)])
    async def get_pair_candles(
        symbol: str = Query(...),
        timeframe: Literal["1m", "5m", "15m", "1h"] = Query(default=cfg.scan_timeframe),
    ) -> dict[str, object]:
        sym = symbol.strip().upper()
        item = next((w for w in watchlist if w.symbol == sym), None)
        if item is None:
            raise HTTPException(status_code=404, detail=f"Symbol '{sym}' not in watchlist.")
        candles = []
        if cfg.has_dhan_credentials and item.dhan_security_id:
            try:
                candles = await dhan.fetch_intraday_candles(
                    item.dhan_security_id,
                    item.dhan_segment,
                    item.dhan_instrument,
                    timeframe=timeframe,
                )
            except Exception:
                candles = []
        if not candles:
            try:
                candles = await feed.fetch_candles(item.yahoo_symbol, timeframe=timeframe)
            except Exception as exc:
                raise HTTPException(status_code=503, detail=f"Candles unavailable for {sym}: {exc}") from exc
        if not candles:
            raise HTTPException(status_code=503, detail=f"Candles unavailable for {sym}.")

        prec = price_precision(item.symbol, item.dhan_segment, candles[-1].close)
        tail = candles[-90:]
        closes_all = [c.close for c in candles]
        ema_f_all = compute_ema(closes_all, 9)
        ema_s_all = compute_ema(closes_all, 21)
        ema_f = [round(v, prec) for v in ema_f_all[-len(tail):]]
        ema_s = [round(v, prec) for v in ema_s_all[-len(tail):]]
        look = tail[-30:]
        return {
            "symbol": item.symbol,
            "display_name": item.display_name,
            "dhan_segment": item.dhan_segment,
            "timeframe": timeframe,
            "action": "STANDBY",
            "market_regime": "Standby Chart (Click Scan Market for Signals)",
            "candle_pattern": "Live Price Action",
            "volume_ratio": 1.0,
            "adx": 0.0,
            "rsi": 50.0,
            "macd_hist": 0.0,
            "ema_fast": ema_f[-1] if ema_f else round(tail[-1].close, prec),
            "ema_slow": ema_s[-1] if ema_s else round(tail[-1].close, prec),
            "price": round(tail[-1].close, prec),
            "precision": prec,
            "support_level": round(min(c.low for c in look), prec),
            "resistance_level": round(max(c.high for c in look), prec),
            "chart_candles": [
                {
                    "t": c.ts,
                    "o": round(c.open, prec),
                    "h": round(c.high, prec),
                    "l": round(c.low, prec),
                    "c": round(c.close, prec),
                }
                for c in tail
            ],
            "chart_ema_fast": ema_f,
            "chart_ema_slow": ema_s,
            "chart_closes": [round(c.close, prec) for c in tail],
            "chart_pulse": (lambda _q: _q.chart_pulse)(__import__("dhan_bot.quant_pulse", fromlist=["compute_quant_pulse"]).compute_quant_pulse(candles, prec=prec)),
            "chart_markers": (lambda _q: _q.chart_markers)(__import__("dhan_bot.quant_pulse", fromlist=["compute_quant_pulse"]).compute_quant_pulse(candles, prec=prec)),
            "ai_factors": ["Standby chart loaded. Click 'Scan Market Now' to generate BUY/SELL signals."],
        }

    @app.post("/api/memory/rules/{rule_id}/toggle", dependencies=[Depends(_require_pin)])
    async def toggle_memory_rule(rule_id: str) -> dict[str, object]:
        try:
            rule = memory.toggle_rule(rule_id)
            return {"rule": rule.model_dump(), "memory": memory.summary()}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/memory/reset", dependencies=[Depends(_require_pin)])
    async def reset_trade_memory() -> dict[str, object]:
        memory.reset_memory()
        return {"reset": True, "memory": memory.summary()}

    @app.post("/api/scan-mode", dependencies=[Depends(_require_pin)])
    async def update_scan_mode(req: ScanModeRequest) -> dict[str, object]:
        cfg.on_demand_scan_only = req.on_demand_scan_only
        cfg.enable_background_scanner = req.enable_background_scanner
        _persist_env(
            resolved_env_path,
            {
                "ON_DEMAND_SCAN_ONLY": "true" if cfg.on_demand_scan_only else "false",
                "ENABLE_BACKGROUND_SCANNER": "true" if cfg.enable_background_scanner else "false",
            },
        )
        return {
            "on_demand_scan_only": cfg.on_demand_scan_only,
            "background_scanner": cfg.enable_background_scanner,
            "message": "On-Demand Manual Scan Only ON (signals fire only when you press or say Scan Market)."
            if cfg.on_demand_scan_only
            else "Automated background scanning enabled.",
        }

    @app.post("/api/ai/copilot", dependencies=[Depends(_require_pin)])
    async def deeepr_ai_copilot(req: CopilotRequest) -> dict[str, object]:
        signals = app.state.latest_signals_by_tf.get(req.timeframe) or []
        if not signals and app.state.latest_signals_by_tf:
            signals = next(iter(app.state.latest_signals_by_tf.values()), [])
        return answer_copilot_query(req.question, signals, memory, selected_symbol=req.symbol)

    @app.post("/api/ai/strategy", dependencies=[Depends(_require_pin)])
    async def deeepr_ai_strategy(req: StrategyBuilderRequest) -> dict[str, object]:
        sym = req.symbol.strip().upper()
        item = next((w for w in watchlist if w.symbol == sym), None)
        if item is None:
            raise HTTPException(status_code=404, detail=f"Symbol '{sym}' not found in watchlist.")
        candles = []
        if cfg.has_dhan_credentials and item.dhan_security_id:
            try:
                candles = await dhan.fetch_intraday_candles(
                    item.dhan_security_id,
                    item.dhan_segment,
                    item.dhan_instrument,
                    timeframe=req.timeframe,
                )
            except Exception:
                candles = []
        if len(candles) < 40:
            try:
                candles = await feed.fetch_candles(item.yahoo_symbol, timeframe=req.timeframe)
            except Exception as exc:
                raise HTTPException(status_code=503, detail=f"Failed to fetch candles for {sym}: {exc}") from exc
        if len(candles) < 40:
            raise HTTPException(status_code=400, detail=f"Insufficient candles ({len(candles)}) for {sym}.")
        return compile_and_backtest_strategy(req.rule_text, sym, req.timeframe, candles)

    @app.post("/api/ai/strategy/activate", dependencies=[Depends(_require_pin)])
    async def activate_custom_strategy(req: StrategyBuilderRequest) -> dict[str, object]:
        rule = req.rule_text.strip()
        app.state.custom_strategy_rule = rule
        custom_strategy_file.parent.mkdir(parents=True, exist_ok=True)
        custom_strategy_file.write_text(json.dumps({"rule_text": rule}), encoding="utf-8")
        return {"active": bool(rule), "rule_text": rule}

    @app.post("/api/ai/strategy/clear", dependencies=[Depends(_require_pin)])
    async def clear_custom_strategy() -> dict[str, object]:
        app.state.custom_strategy_rule = ""
        if custom_strategy_file.exists():
            custom_strategy_file.unlink()
        return {"active": False, "rule_text": ""}

    return app
