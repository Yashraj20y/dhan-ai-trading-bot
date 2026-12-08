"""Windows MetaTrader 5 Auto-Trading Bridge (syncs Render/local signals straight to open MT5)."""

import asyncio
import logging
from typing import Any

import httpx

from dhan_bot.config import Settings
from dhan_bot.dhan_client import DEFAULT_WATCHLIST, PublicNSEFeed
from dhan_bot.mt5_client import MT5Error, MT5Trader, parse_mt5_symbols
from dhan_bot.notifier import TelegramNotifier
from dhan_bot.scanner import ScanSignal, analyze_symbol, get_htf_bias

logger = logging.getLogger("dhan_bot.mt5_bridge")


async def _fetch_remote_signals(
    source_url: str,
    timeframe: str,
    dashboard_pin: str = "",
) -> list[ScanSignal]:
    base = source_url.rstrip("/")
    headers = {"X-Dashboard-Pin": dashboard_pin.strip()} if dashboard_pin.strip() else {}
    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.get(f"{base}/api/scan", params={"timeframe": timeframe}, headers=headers)
        if resp.status_code >= 400:
            raise RuntimeError(f"Remote scan error ({resp.status_code}): {resp.text[:160]}")
        data = resp.json()
        return [ScanSignal.model_validate(item) for item in (data.get("signals") or [])]


async def _scan_locally(
    trader: MT5Trader,
    feed: PublicNSEFeed,
    bot_symbols: list[str],
    timeframe: str,
) -> list[ScanSignal]:
    htf_map = {"1m": "5m", "5m": "15m", "15m": "1h"}
    htf = htf_map.get(timeframe)
    wl_by_sym = {w.symbol: w for w in DEFAULT_WATCHLIST}
    signals: list[ScanSignal] = []

    for sym in bot_symbols:
        item = wl_by_sym.get(sym)
        if item is None:
            continue
        candles = []
        source = "nse_public"
        if trader.resolve_symbol(sym):
            try:
                candles = trader.fetch_candles(sym, timeframe=timeframe, count=150)
            except Exception:
                candles = []
        if len(candles) < 53:
            try:
                candles = await feed.fetch_candles(item.yahoo_symbol, timeframe=timeframe)
            except Exception:
                candles = []
        if len(candles) < 53:
            continue

        htf_bias = None
        if htf:
            try:
                htf_bars = trader.fetch_candles(sym, timeframe=htf, count=100) if trader.resolve_symbol(sym) else []
            except Exception:
                htf_bars = []
            if len(htf_bars) < 53:
                try:
                    htf_bars = await feed.fetch_candles(item.yahoo_symbol, timeframe=htf)
                except Exception:
                    htf_bars = []
            if len(htf_bars) >= 53:
                htf_bias = get_htf_bias(htf_bars[:-1])

        sig = analyze_symbol(
            item.symbol,
            item.display_name,
            timeframe,
            candles[:-1],
            source=source,  # type: ignore[arg-type]
            dhan_segment=item.dhan_segment,
            htf_bias=htf_bias,
        )
        signals.append(sig)
    return signals


async def run_mt5_bridge_once(
    settings: Settings,
    trader: MT5Trader,
    feed: PublicNSEFeed,
    tg: TelegramNotifier,
    source_url: str | None = None,
    timeframe: str | None = None,
) -> dict[str, Any]:
    """Run one scan + MT5 auto-trade sync cycle."""
    tf = timeframe or settings.mt5_timeframe
    bot_symbols = parse_mt5_symbols(settings.mt5_symbols)
    allowed = set(bot_symbols)
    remote_url = (source_url if source_url is not None else settings.mt5_bridge_source_url).strip()

    signals: list[ScanSignal] = []
    signal_origin = "local"
    if remote_url:
        try:
            signals = await _fetch_remote_signals(remote_url, tf, settings.dashboard_pin)
            signal_origin = remote_url
        except Exception as exc:
            logger.warning("Remote source unreachable (%s), falling back to local scan: %s", remote_url, exc)
    if not signals:
        signals = await _scan_locally(trader, feed, bot_symbols, tf)
        signal_origin = "local"

    events = trader.sync_signals(signals, allowed_bot_symbols=allowed)
    if events and tg.is_configured:
        for ev in events:
            await tg.send_message(
                f"🤖 <b>MT5 AUTO-TRADE: {ev.get('action')} {ev.get('mt5_symbol')}</b>\n"
                f"Lot: {ev.get('volume', '-')}"
                + (f" | Price: {ev['price']}" if "price" in ev else "")
                + (f" | SL: {ev['sl']} | TP: {ev['tp']}" if "sl" in ev else "")
                + (f" | New SL: {ev['new_sl']}" if "new_sl" in ev else "")
            )
    return {"origin": signal_origin, "signals": len(signals), "events": events}


async def run_mt5_bridge_loop(
    settings: Settings,
    source_url: str | None = None,
    timeframe: str | None = None,
    poll_sec: float = 5.0,
    once: bool = False,
) -> int:
    """Connect to Windows MT5 terminal and continuously execute auto-trades."""
    trader = MT5Trader(settings)
    feed = PublicNSEFeed()
    tg = TelegramNotifier(settings)
    try:
        info = trader.connect()
        print("==================================================")
        print(f"MT5 Connected | Login: {info['account_login']} | Server: {info['server']}")
        print(f"Account Mode:  {info['trade_mode'].upper()} | Balance: {info['balance']} {info['currency']}")
        print(f"Algo Trading:  {'ON' if info['algo_trading_enabled'] else 'OFF (Turn ON Algo Trading in MT5!)'}")
        print(f"Active Symbols: {info['available_symbols']}")
        if info["missing_symbols"]:
            print(f"Not on broker (skipped safely): {info['missing_symbols']}")
        print("==================================================")

        while True:
            try:
                res = await run_mt5_bridge_once(
                    settings,
                    trader,
                    feed,
                    tg,
                    source_url=source_url,
                    timeframe=timeframe,
                )
                for ev in res["events"]:
                    print(f"[MT5] {ev}")
            except MT5Error as exc:
                print(f"[MT5 ERROR] {exc}")
                if once:
                    return 1
            except Exception as exc:
                print(f"[BRIDGE WARN] {exc}")
            if once:
                return 0
            await asyncio.sleep(max(2.0, poll_sec))
    except MT5Error as exc:
        print(f"[MT5 CONNECTION FAILED] {exc}")
        return 1
    finally:
        trader.shutdown()
        await feed.close()
        await tg.close()
