"""MetaTrader 5 (MT5) automated trading client with broker-suffix auto-discovery."""

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from dhan_bot.config import Settings
from dhan_bot.scanner import Candle, ScanSignal

logger = logging.getLogger("dhan_bot.mt5")

# Standard MT5 constants (mirrored so unit tests and Linux environments work without MetaTrader5 installed)
ORDER_TYPE_BUY = 0
ORDER_TYPE_SELL = 1
ORDER_TYPE_BUY_LIMIT = 2
ORDER_TYPE_SELL_LIMIT = 3

TRADE_ACTION_DEAL = 1
TRADE_ACTION_PENDING = 5
TRADE_ACTION_SLTP = 6
TRADE_ACTION_REMOVE = 8

ORDER_FILLING_FOK = 0
ORDER_FILLING_IOC = 1
ORDER_FILLING_RETURN = 2
ORDER_TIME_GTC = 0

TRADE_RETCODE_DONE = 10009
TRADE_RETCODE_PLACED = 10008
TRADE_RETCODE_INVALID_STOPS = 10016
ACCOUNT_TRADE_MODE_DEMO = 0
ACCOUNT_TRADE_MODE_CONTEST = 1
ACCOUNT_TRADE_MODE_REAL = 2

_MT5_TIMEFRAME_MINUTES: dict[str, int] = {
    "1m": 1,
    "5m": 5,
    "15m": 15,
    "1h": 16385,  # TIMEFRAME_H1 in MetaTrader5
}

SYMBOL_CANDIDATES: dict[str, tuple[str, ...]] = {
    "XAUUSD": (
        "XAUUSD",
        "GOLD",
        "XAUUSDm",
        "XAUUSD.a",
        "XAUUSD.r",
        "XAUUSD.pro",
        "XAUUSD.i",
        "XAUUSD.c",
        "XAUUSD_i",
        "XAU/USD",
        "GOLD.a",
        "GOLDm",
    ),
    "BTC-USD": (
        "BTCUSD",
        "BTCUSDm",
        "BTCUSD.a",
        "BTCUSD.r",
        "BTCUSD.pro",
        "BTCUSD.i",
        "BTCUSD.c",
        "BTCUSDT",
        "XBTUSD",
        "#Bitcoin",
        "BITCOIN",
    ),
    "ETH-USD": (
        "ETHUSD",
        "ETHUSDm",
        "ETHUSD.a",
        "ETHUSD.r",
        "ETHUSD.pro",
        "ETHUSD.i",
        "ETHUSD.c",
        "ETHUSDT",
        "#Ethereum",
        "ETHEREUM",
    ),
    "SOL-USD": (
        "SOLUSD",
        "SOLUSDm",
        "SOLUSD.a",
        "SOLUSD.r",
        "SOLUSD.pro",
        "SOLUSD.i",
        "SOLUSD.c",
        "SOLUSDT",
        "#Solana",
        "SOLANA",
    ),
    "EURUSD": ("EURUSD", "EURUSDm", "EURUSD.a", "EURUSD.r", "EURUSD.pro", "EURUSD.i", "EURUSD.c"),
    "GBPUSD": ("GBPUSD", "GBPUSDm", "GBPUSD.a", "GBPUSD.r", "GBPUSD.pro", "GBPUSD.i", "GBPUSD.c"),
    "USDJPY": ("USDJPY", "USDJPYm", "USDJPY.a", "USDJPY.r", "USDJPY.pro", "USDJPY.i", "USDJPY.c"),
    "USDINR": ("USDINR", "USDINRm", "USDINR.a"),
}

_SEARCH_PREFIXES: dict[str, tuple[str, ...]] = {
    "XAUUSD": ("XAUUSD", "GOLD"),
    "BTC-USD": ("BTCUSD", "XBTUSD", "BITCOIN"),
    "ETH-USD": ("ETHUSD", "ETHEREUM"),
    "SOL-USD": ("SOLUSD", "SOLANA"),
    "EURUSD": ("EURUSD",),
    "GBPUSD": ("GBPUSD",),
    "USDJPY": ("USDJPY",),
    "USDINR": ("USDINR",),
}


class MT5Error(Exception):
    """Raised when MetaTrader 5 initialization, account access, or order execution fails."""


def _load_mt5_module() -> Any | None:
    try:
        import MetaTrader5 as mt5  # type: ignore[import-not-found]
        return mt5
    except Exception:
        return None


def is_mt5_available() -> bool:
    """Return True if the Windows MetaTrader5 package is installed."""
    return _load_mt5_module() is not None


def parse_mt5_symbols(raw: str) -> list[str]:
    """Parse comma-separated bot symbols into normalized uppercase identifiers."""
    out: list[str] = []
    for part in (raw or "").split(","):
        sym = part.strip().upper()
        if not sym:
            continue
        if sym in ("BTC", "BTCUSD"):
            sym = "BTC-USD"
        elif sym in ("ETH", "ETHUSD"):
            sym = "ETH-USD"
        elif sym in ("SOL", "SOLUSD"):
            sym = "SOL-USD"
        elif sym in ("GOLD", "XAU/USD"):
            sym = "XAUUSD"
        if sym not in out:
            out.append(sym)
    return out or ["XAUUSD"]


class MT5Trader:
    """Connects to a local Windows MetaTrader 5 terminal to auto-trade Gold, FX, and available Crypto."""

    def __init__(self, settings: Settings, mt5_api: Any | None = None) -> None:
        self.settings = settings
        self._mt5 = mt5_api
        self._using_real_mt5 = mt5_api is None
        self._connected = False
        self._resolved_symbols: dict[str, str] = {}
        self._executed_signal_keys: set[tuple[str, str, str, float]] = set()
        self._initial_risks: dict[int, float] = {}
        self.audit_file: Path = settings.data_dir / "mt5_trades.jsonl"

    def _api(self) -> Any:
        if self._mt5 is not None:
            return self._mt5
        mod = _load_mt5_module()
        if mod is None:
            raise MT5Error(
                "MetaTrader5 Python package is not installed on this system (Windows MT5 PC required)."
            )
        self._mt5 = mod
        return mod

    def _audit(self, event: str, payload: dict[str, Any]) -> None:
        self.audit_file.parent.mkdir(parents=True, exist_ok=True)
        entry = {"timestamp": datetime.now(timezone.utc).isoformat(), "event": event, **payload}
        with self.audit_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, default=str) + "\n")

    def connect(self) -> dict[str, Any]:
        """Initialize MT5 terminal session and discover available Gold/Crypto/FX symbols."""
        if self._using_real_mt5:
            import subprocess
            try:
                out = subprocess.check_output(
                    ["tasklist", "/FI", "IMAGENAME eq terminal64.exe", "/NH"],
                    text=True,
                    timeout=1.5,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                if "terminal64.exe" not in out.lower():
                    self._connected = False
                    raise MT5Error(
                        "MetaTrader 5 terminal (terminal64.exe) is not running. Open MT5 on Windows and log in first."
                    )
            except MT5Error:
                raise
            except Exception:
                pass
        mt5 = self._api()
        init_kwargs: dict[str, Any] = {}
        if self.settings.mt5_terminal_path.strip():
            init_kwargs["path"] = self.settings.mt5_terminal_path.strip()
        if self.settings.mt5_login > 0 and self.settings.mt5_password.strip() and self.settings.mt5_server.strip():
            init_kwargs["login"] = self.settings.mt5_login
            init_kwargs["password"] = self.settings.mt5_password.strip()
            init_kwargs["server"] = self.settings.mt5_server.strip()

        if self._using_real_mt5:
            init_kwargs["timeout"] = 3000
        ok = mt5.initialize(**init_kwargs) if init_kwargs else mt5.initialize()
        if not ok:
            err = mt5.last_error() if hasattr(mt5, "last_error") else "unknown error"
            self._connected = False
            raise MT5Error(
                f"MetaTrader 5 terminal not connected ({err}). Open MT5 on Windows and log into your account first."
            )

        acct = mt5.account_info()
        if acct is None:
            self._connected = False
            raise MT5Error("MT5 opened, but no trading account is logged in.")

        self._connected = True
        self._resolved_symbols.clear()
        requested = parse_mt5_symbols(self.settings.mt5_symbols)
        available: dict[str, str] = {}
        missing: list[str] = []
        for bot_sym in requested:
            broker_sym = self.resolve_symbol(bot_sym)
            if broker_sym:
                available[bot_sym] = broker_sym
            else:
                missing.append(bot_sym)

        mode_code = int(getattr(acct, "trade_mode", ACCOUNT_TRADE_MODE_DEMO))
        trade_mode = "real" if mode_code == ACCOUNT_TRADE_MODE_REAL else ("contest" if mode_code == ACCOUNT_TRADE_MODE_CONTEST else "demo")
        term = mt5.terminal_info() if hasattr(mt5, "terminal_info") else None
        algo_enabled = bool(getattr(term, "trade_allowed", True)) if term is not None else True

        return {
            "connected": True,
            "account_login": int(getattr(acct, "login", 0)),
            "server": str(getattr(acct, "server", "")),
            "balance": float(getattr(acct, "balance", 0.0)),
            "equity": float(getattr(acct, "equity", 0.0)),
            "currency": str(getattr(acct, "currency", "USD")),
            "trade_mode": trade_mode,
            "algo_trading_enabled": algo_enabled,
            "available_symbols": available,
            "missing_symbols": missing,
        }

    def shutdown(self) -> None:
        if self._connected and self._mt5 is not None and hasattr(self._mt5, "shutdown"):
            try:
                self._mt5.shutdown()
            except Exception:
                pass
        self._connected = False

    def resolve_symbol(self, bot_symbol: str) -> str | None:
        """Find and enable the matching MT5 broker symbol (handles suffixes like XAUUSDm / XAUUSD.a)."""
        sym_u = bot_symbol.strip().upper()
        if sym_u in self._resolved_symbols:
            return self._resolved_symbols[sym_u]

        mt5 = self._api()
        candidates = SYMBOL_CANDIDATES.get(sym_u, (sym_u, sym_u.replace("-", "")))
        for cand in candidates:
            info = mt5.symbol_info(cand)
            if info is not None:
                if hasattr(mt5, "symbol_select"):
                    mt5.symbol_select(cand, True)
                self._resolved_symbols[sym_u] = str(getattr(info, "name", cand))
                return self._resolved_symbols[sym_u]

        if hasattr(mt5, "symbols_get"):
            all_syms = mt5.symbols_get() or []
            prefixes = _SEARCH_PREFIXES.get(sym_u, (sym_u.replace("-", ""),))
            for s_obj in all_syms:
                name = str(getattr(s_obj, "name", ""))
                upper_name = name.upper()
                if any(upper_name.startswith(pref) for pref in prefixes):
                    if hasattr(mt5, "symbol_select"):
                        mt5.symbol_select(name, True)
                    self._resolved_symbols[sym_u] = name
                    return name
        return None

    def _reverse_bot_symbol(self, broker_symbol: str) -> str:
        for bot_sym, mapped in self._resolved_symbols.items():
            if mapped == broker_symbol:
                return bot_sym
        up = broker_symbol.upper()
        for bot_sym, prefixes in _SEARCH_PREFIXES.items():
            if any(up.startswith(pref) for pref in prefixes):
                return bot_sym
        return broker_symbol

    def _ensure_trade_allowed(self) -> Any:
        mt5 = self._api()
        if not self._connected:
            self.connect()
        acct = mt5.account_info()
        if acct is None:
            self._connected = False
            self.connect()
            acct = mt5.account_info()
        if acct is None:
            raise MT5Error("MT5 account disconnected.")
        mode_code = int(getattr(acct, "trade_mode", ACCOUNT_TRADE_MODE_DEMO))
        if mode_code == ACCOUNT_TRADE_MODE_REAL and not self.settings.mt5_allow_live_trading:
            raise MT5Error(
                "MT5 Real account auto-trading is blocked unless MT5_ALLOW_LIVE_TRADING=true."
            )
        term = mt5.terminal_info() if hasattr(mt5, "terminal_info") else None
        if term is not None and hasattr(term, "trade_allowed") and not bool(term.trade_allowed):
            raise MT5Error(
                "MT5 'Algo Trading' button is OFF inside MetaTrader 5 terminal. Turn ON 'Algo Trading' in MT5 toolbar."
            )
        return acct

    def fetch_candles(self, bot_symbol: str, timeframe: str = "5m", count: int = 150) -> list[Candle]:
        """Fetch live OHLC candles directly from the connected MT5 terminal."""
        mt5 = self._api()
        if not self._connected:
            self.connect()
        broker_sym = self.resolve_symbol(bot_symbol)
        if not broker_sym:
            raise MT5Error(f"Symbol {bot_symbol} not available on this MT5 broker.")
        tf_val = _MT5_TIMEFRAME_MINUTES.get(timeframe, 5)
        if timeframe == "1h" and hasattr(mt5, "TIMEFRAME_H1"):
            tf_val = int(mt5.TIMEFRAME_H1)
        elif timeframe == "15m" and hasattr(mt5, "TIMEFRAME_M15"):
            tf_val = int(mt5.TIMEFRAME_M15)
        elif timeframe == "5m" and hasattr(mt5, "TIMEFRAME_M5"):
            tf_val = int(mt5.TIMEFRAME_M5)
        elif timeframe == "1m" and hasattr(mt5, "TIMEFRAME_M1"):
            tf_val = int(mt5.TIMEFRAME_M1)
        rates = mt5.copy_rates_from_pos(broker_sym, tf_val, 0, count)
        if rates is None or len(rates) == 0:
            raise MT5Error(f"No MT5 chart bars returned for {broker_sym} ({timeframe}).")
        return [
            Candle(
                ts=int(r["time"]),
                open=float(r["open"]),
                high=float(r["high"]),
                low=float(r["low"]),
                close=float(r["close"]),
                volume=float(r["tick_volume"] if "tick_volume" in r.dtype.names else 0.0) if hasattr(r, "dtype") else float(r[5]),
            )
            for r in rates
        ]

    @staticmethod
    def _normalize_volume(lot: float, sym_info: Any) -> float:
        vmin = float(getattr(sym_info, "volume_min", 0.01) or 0.01)
        vmax = float(getattr(sym_info, "volume_max", 100.0) or 100.0)
        vstep = float(getattr(sym_info, "volume_step", 0.01) or 0.01)
        clamped = max(vmin, min(vmax, lot))
        steps = round((clamped - vmin) / vstep)
        norm = vmin + steps * vstep
        return round(max(vmin, min(vmax, norm)), 4)

    def _risk_managed_volume(
        self,
        desired_lot: float,
        exec_px: float,
        sl_val: float,
        sym_info: Any,
        acct: Any,
    ) -> float:
        """Cap lot size so a single stop-loss hit respects MT5_MAX_RISK_PCT of equity."""
        vol = self._normalize_volume(desired_lot, sym_info)
        max_pct = float(getattr(self.settings, "mt5_max_risk_pct", 0.0) or 0.0)
        equity = float(getattr(acct, "equity", 0.0) or getattr(acct, "balance", 0.0) or 0.0)
        tick_val = float(getattr(sym_info, "trade_tick_value", 0.0) or 0.0)
        tick_sz = float(getattr(sym_info, "trade_tick_size", 0.0) or 0.0)
        stop_dist = abs(exec_px - sl_val) if sl_val > 0 else 0.0
        if max_pct <= 0 or equity <= 0 or tick_val <= 0 or tick_sz <= 0 or stop_dist <= 0:
            return vol
        risk_per_lot = (stop_dist / tick_sz) * tick_val
        if risk_per_lot <= 0:
            return vol
        max_loss = equity * (max_pct / 100.0)
        if vol * risk_per_lot > max_loss:
            return self._normalize_volume(max_loss / risk_per_lot, sym_info)
        return vol

    def _compute_risk_managed_trail_sl(
        self,
        pos: dict[str, Any],
        bid_px: float,
        ask_px: float,
        sym_info: Any,
        sig: ScanSignal | None,
    ) -> float | None:
        """Tighten SL cleanly via signal trail + Breakeven (+0.6R) and 60% Profit-Lock (>+1.1R)."""
        digits, point, min_dist = self._min_stop_distance(sym_info, bid=bid_px, ask=ask_px)
        is_buy = pos["side"] == "BUY"
        cur_px = bid_px if is_buy else ask_px
        old_sl = float(pos.get("sl", 0.0) or 0.0)
        price_open = float(pos.get("price_open", 0.0) or 0.0)
        ticket = int(pos.get("ticket", 0) or 0)

        init_risk = self._initial_risks.get(ticket, 0.0)
        if init_risk <= 0 and price_open > 0 and old_sl > 0:
            init_risk = abs(price_open - old_sl)
            self._initial_risks[ticket] = init_risk
        elif init_risk <= 0 and sig is not None and sig.stop_loss is not None and sig.entry_price is not None:
            init_risk = abs(sig.entry_price - sig.stop_loss)
            self._initial_risks[ticket] = init_risk

        candidates: list[float] = []
        if price_open > 0 and init_risk > 0:
            gain = (cur_px - price_open) if is_buy else (price_open - cur_px)
            # Only activate trailing SL once meaningful profit (>= 0.85R) is reached; never tighten in loss
            if gain < init_risk * 0.85:
                return None
            if gain >= init_risk * 1.50:
                locked = price_open + gain * 0.50 if is_buy else price_open - gain * 0.50
                candidates.append(round(locked, digits))
            else:
                be_pad = point * 2
                be_sl = (price_open + be_pad) if is_buy else (price_open - be_pad)
                candidates.append(round(be_sl, digits))
            if sig is not None and sig.action == pos["side"] and sig.stop_loss is not None:
                sig_sl = round(sig.stop_loss, digits)
                if (is_buy and sig_sl >= price_open) or (not is_buy and sig_sl <= price_open):
                    candidates.append(sig_sl)
        elif sig is not None and sig.action == pos["side"] and sig.stop_loss is not None:
            return None

        min_step = max(point * 10, min_dist * 0.25, init_risk * 0.08 if init_risk > 0 else 0.0)
        valid = [
            sl for sl in candidates
            if (is_buy and sl <= cur_px - min_dist and (old_sl <= 0 or sl > old_sl + min_step))
            or (not is_buy and sl >= cur_px + min_dist and (old_sl <= 0 or sl < old_sl - min_step))
        ]
        if not valid:
            return None
        return max(valid) if is_buy else min(valid)

    @staticmethod
    def _filling_modes(sym_info: Any) -> list[int]:
        mask = int(getattr(sym_info, "filling_mode", 0) or 0)
        modes: list[int] = []
        if mask & 2:
            modes.append(ORDER_FILLING_IOC)
        if mask & 1:
            modes.append(ORDER_FILLING_FOK)
        for fallback in (ORDER_FILLING_IOC, ORDER_FILLING_FOK, ORDER_FILLING_RETURN):
            if fallback not in modes:
                modes.append(fallback)
        return modes

    @staticmethod
    def _min_stop_distance(
        sym_info: Any,
        bid: float | None = None,
        ask: float | None = None,
        extra_points: int = 0,
    ) -> tuple[int, float, float]:
        digits = int(getattr(sym_info, "digits", 2) or 2)
        point = float(getattr(sym_info, "point", 10.0 ** -digits) or (10.0 ** -digits))
        stops_lvl = int(getattr(sym_info, "trade_stops_level", 0) or 0)
        freeze_lvl = int(getattr(sym_info, "trade_freeze_level", 0) or 0)
        info_spread = int(getattr(sym_info, "spread", 0) or 0)
        quote_spread = (
            int(round((ask - bid) / point))
            if (bid is not None and ask is not None and ask > bid and point > 0)
            else 0
        )
        spread_pts = max(info_spread, quote_spread, 0)
        min_points = max(stops_lvl, freeze_lvl, spread_pts, 10) + max(0, extra_points)
        return digits, point, min_points * point

    @staticmethod
    def _clamp_stops(
        side: str,
        ref_price: float,
        sl: float | None,
        tp: float | None,
        sym_info: Any,
        bid: float | None = None,
        ask: float | None = None,
        extra_points: int = 0,
    ) -> tuple[float, float]:
        digits, _, min_dist = MT5Trader._min_stop_distance(
            sym_info,
            bid=bid,
            ask=ask,
            extra_points=extra_points,
        )
        sl_val = 0.0
        tp_val = 0.0
        # MT5 validates BUY SL/TP against Bid/Ask and SELL SL against Ask (>= Ask + min_dist)
        if side == "BUY":
            sl_ref = min(ref_price, bid) if (bid is not None and bid > 0 and ref_price >= bid) else ref_price
            tp_ref = max(ref_price, ask) if (ask is not None and ask > 0 and ref_price <= ask) else ref_price
            if sl is not None and sl > 0:
                sl_val = round(min(sl, sl_ref - min_dist), digits)
            if tp is not None and tp > 0:
                tp_val = round(max(tp, tp_ref + min_dist), digits)
        else:
            sl_ref = max(ref_price, ask) if (ask is not None and ask > 0 and ref_price <= ask) else ref_price
            tp_ref = min(ref_price, bid) if (bid is not None and bid > 0 and ref_price >= bid) else ref_price
            if sl is not None and sl > 0:
                sl_val = round(max(sl, sl_ref + min_dist), digits)
            if tp is not None and tp > 0:
                tp_val = round(min(tp, tp_ref - min_dist), digits)
        return sl_val, tp_val

    def _send_with_filling_fallback(self, request: dict[str, Any], sym_info: Any) -> Any:
        mt5 = self._api()
        last_res = None
        for fmode in self._filling_modes(sym_info):
            req = {**request, "type_filling": fmode}
            res = mt5.order_send(req)
            last_res = res
            ret = int(getattr(res, "retcode", -1)) if res is not None else -1
            if ret in (TRADE_RETCODE_DONE, TRADE_RETCODE_PLACED):
                return res
            # 10030 = unsupported filling mode -> try next filling mode
            if ret != 10030:
                break
        return last_res

    def _fresh_bid_ask(self, broker_sym: str, fallback_bid: float, fallback_ask: float) -> tuple[float, float]:
        mt5 = self._api()
        tick = mt5.symbol_info_tick(broker_sym)
        if tick is not None:
            f_bid = float(getattr(tick, "bid", 0.0))
            f_ask = float(getattr(tick, "ask", 0.0))
            if f_bid > 0 and f_ask > 0:
                return f_bid, f_ask
        return fallback_bid, fallback_ask

    def _send_with_stops_recovery(
        self,
        req: dict[str, Any],
        sig: ScanSignal,
        sym_info: Any,
        bid: float,
        ask: float,
        is_limit: bool,
    ) -> tuple[Any, float, float, float]:
        """Submit order and automatically recover from broker 10016 Invalid stops rejections."""
        res = self._send_with_filling_fallback(req, sym_info)
        ret = int(getattr(res, "retcode", -1)) if res is not None else -1
        exec_px = float(req["price"])
        sl_val = float(req["sl"])
        tp_val = float(req["tp"])
        if ret != TRADE_RETCODE_INVALID_STOPS:
            return res, exec_px, sl_val, tp_val

        broker_sym = str(req["symbol"])
        bid, ask = self._fresh_bid_ask(broker_sym, bid, ask)
        if not is_limit:
            exec_px = ask if sig.action == "BUY" else bid
        _, point, _ = self._min_stop_distance(sym_info, bid=bid, ask=ask)
        spread_pts = int(round((ask - bid) / point)) if (ask > bid and point > 0) else 0
        extra_pts = max(50, spread_pts * 2)
        sl_val, tp_val = self._clamp_stops(
            sig.action, exec_px, sig.stop_loss, sig.target_3, sym_info, bid=bid, ask=ask, extra_points=extra_pts
        )
        retry_req = {**req, "price": exec_px, "sl": sl_val, "tp": tp_val}
        res = self._send_with_filling_fallback(retry_req, sym_info)
        ret = int(getattr(res, "retcode", -1)) if res is not None else -1
        if ret != TRADE_RETCODE_INVALID_STOPS or is_limit:
            return res, exec_px, sl_val, tp_val

        # Fallback: fill market order without inline stops, then attach SL/TP via TRADE_ACTION_SLTP
        res = self._send_with_filling_fallback({**retry_req, "sl": 0.0, "tp": 0.0}, sym_info)
        ret = int(getattr(res, "retcode", -1)) if res is not None else -1
        if ret not in (TRADE_RETCODE_DONE, TRADE_RETCODE_PLACED):
            return res, exec_px, sl_val, tp_val

        bid, ask = self._fresh_bid_ask(broker_sym, bid, ask)
        fill_px = ask if sig.action == "BUY" else bid
        sl_val, tp_val = self._clamp_stops(
            sig.action, fill_px, sig.stop_loss, sig.target_3, sym_info, bid=bid, ask=ask, extra_points=extra_pts
        )
        pos_match = next(
            (p for p in self.get_bot_positions() if p["symbol"] == broker_sym and p["side"] == sig.action),
            None,
        )
        target_ticket = pos_match["ticket"] if pos_match else int(getattr(res, "order", 0))
        if target_ticket > 0 and (sl_val > 0 or tp_val > 0):
            sltp_res = self._api().order_send(
                {"action": TRADE_ACTION_SLTP, "symbol": broker_sym, "position": int(target_ticket), "sl": sl_val, "tp": tp_val}
            )
            sltp_ret = int(getattr(sltp_res, "retcode", -1)) if sltp_res is not None else -1
            if sltp_ret not in (TRADE_RETCODE_DONE, TRADE_RETCODE_PLACED):
                logger.warning("MT5 post-fill SL/TP attach skipped for %s (%s): retcode=%s", broker_sym, sig.action, sltp_ret)
                return res, exec_px, 0.0, 0.0
        else:
            sl_val, tp_val = 0.0, 0.0
        return res, exec_px, sl_val, tp_val

    def get_bot_positions(self) -> list[dict[str, Any]]:
        """Return currently open MT5 positions opened by this bot."""
        mt5 = self._api()
        if not self._connected:
            return []
        positions = mt5.positions_get() or []
        out: list[dict[str, Any]] = []
        for pos in positions:
            if int(getattr(pos, "magic", 0)) != self.settings.mt5_magic_number:
                continue
            broker_sym = str(getattr(pos, "symbol", ""))
            ptype = int(getattr(pos, "type", 0))
            out.append(
                {
                    "ticket": int(getattr(pos, "ticket", 0)),
                    "symbol": broker_sym,
                    "bot_symbol": self._reverse_bot_symbol(broker_sym),
                    "side": "BUY" if ptype == ORDER_TYPE_BUY else "SELL",
                    "volume": float(getattr(pos, "volume", 0.0)),
                    "price_open": float(getattr(pos, "price_open", 0.0)),
                    "price_current": float(getattr(pos, "price_current", 0.0)),
                    "sl": float(getattr(pos, "sl", 0.0)),
                    "tp": float(getattr(pos, "tp", 0.0)),
                    "profit": float(getattr(pos, "profit", 0.0)),
                }
            )
        return out

    def get_recent_closed_deals(self, days: int = 35) -> list[dict[str, Any]]:
        """Return recent closed MT5 deals formatted for the dashboard Journal & PnL Calendar."""
        mt5 = self._api()
        if not self._connected or not hasattr(mt5, "history_deals_get"):
            return []
        try:
            now_dt = datetime.now(timezone.utc)
            start_dt = now_dt - timedelta(days=max(1, days))
            deals = mt5.history_deals_get(start_dt, now_dt) or []
        except Exception:
            return []
        entry_prices: dict[int, float] = {}
        out: list[dict[str, Any]] = []
        for d in deals:
            pos_id = int(getattr(d, "position_id", 0) or 0)
            entry_flag = int(getattr(d, "entry", 0) or 0)
            px = float(getattr(d, "price", 0.0) or 0.0)
            if entry_flag == 0 and pos_id > 0 and px > 0:
                entry_prices[pos_id] = px
                continue
            pnl = float(getattr(d, "profit", 0.0) or 0.0)
            if entry_flag != 1 and pnl == 0.0:
                continue
            broker_sym = str(getattr(d, "symbol", "") or "")
            if not broker_sym:
                continue
            dtype = int(getattr(d, "type", 0) or 0)
            # Closing deal type is opposite of original position side (SELL=1 closes BUY, BUY=0 closes SELL)
            orig_side = "BUY" if dtype == 1 else "SELL"
            ts_val = int(getattr(d, "time", 0) or 0)
            closed_iso = (
                datetime.fromtimestamp(ts_val, tz=timezone.utc).isoformat()
                if ts_val > 0
                else datetime.now(timezone.utc).isoformat()
            )
            cmt = str(getattr(d, "comment", "") or "").strip()
            out.append(
                {
                    "symbol": self._reverse_bot_symbol(broker_sym),
                    "side": orig_side,
                    "quantity": float(getattr(d, "volume", 0.0) or 0.0),
                    "entry_price": round(entry_prices.get(pos_id, px), 5),
                    "exit_price": round(px, 5),
                    "pnl_inr": round(pnl + float(getattr(d, "swap", 0.0) or 0.0) + float(getattr(d, "commission", 0.0) or 0.0), 2),
                    "reason": f"MT5: {cmt}" if cmt else "MT5 Closed Deal",
                    "closed_at": closed_iso,
                }
            )
        out.reverse()
        return out

    def _get_bot_pending_orders(self) -> list[Any]:
        mt5 = self._api()
        if not self._connected or not hasattr(mt5, "orders_get"):
            return []
        return [
            o for o in (mt5.orders_get() or [])
            if int(getattr(o, "magic", 0)) == self.settings.mt5_magic_number
        ]

    def _close_position(self, pos: dict[str, Any], reason: str) -> dict[str, Any] | None:
        mt5 = self._api()
        broker_sym = pos["symbol"]
        sym_info = mt5.symbol_info(broker_sym)
        tick = mt5.symbol_info_tick(broker_sym)
        if sym_info is None or tick is None:
            return None
        close_type = ORDER_TYPE_SELL if pos["side"] == "BUY" else ORDER_TYPE_BUY
        price = float(getattr(tick, "bid", 0.0) if close_type == ORDER_TYPE_SELL else getattr(tick, "ask", 0.0))
        req = {
            "action": TRADE_ACTION_DEAL,
            "symbol": broker_sym,
            "volume": float(pos["volume"]),
            "type": close_type,
            "position": int(pos["ticket"]),
            "price": price,
            "deviation": 30,
            "magic": self.settings.mt5_magic_number,
            "comment": f"dhan_close_{reason[:14]}",
            "type_time": ORDER_TIME_GTC,
        }
        res = self._send_with_filling_fallback(req, sym_info)
        ret = int(getattr(res, "retcode", -1)) if res is not None else -1
        if ret in (TRADE_RETCODE_DONE, TRADE_RETCODE_PLACED):
            ev = {
                "action": "CLOSE",
                "bot_symbol": pos["bot_symbol"],
                "mt5_symbol": broker_sym,
                "side": pos["side"],
                "ticket": pos["ticket"],
                "price": price,
                "profit": pos["profit"],
                "reason": reason,
            }
            self._audit("mt5_position_closed", ev)
            return ev
        logger.warning("MT5 close failed for %s (%s): retcode=%s", broker_sym, reason, ret)
        return None

    def _modify_sl(
        self,
        pos: dict[str, Any],
        new_sl: float,
        sym_info: Any,
        new_tp: float | None = None,
    ) -> dict[str, Any] | None:
        mt5 = self._api()
        digits = int(getattr(sym_info, "digits", 2) or 2)
        tp_val = float(pos["tp"]) if new_tp is None else round(new_tp, digits)
        req = {
            "action": TRADE_ACTION_SLTP,
            "symbol": pos["symbol"],
            "position": int(pos["ticket"]),
            "sl": round(new_sl, digits),
            "tp": tp_val,
        }
        res = mt5.order_send(req)
        ret = int(getattr(res, "retcode", -1)) if res is not None else -1
        if ret in (TRADE_RETCODE_DONE, TRADE_RETCODE_PLACED):
            ev = {
                "action": "TRAIL_SL",
                "bot_symbol": pos["bot_symbol"],
                "mt5_symbol": pos["symbol"],
                "side": pos["side"],
                "ticket": pos["ticket"],
                "old_sl": pos["sl"],
                "new_sl": round(new_sl, digits),
            }
            self._audit("mt5_sl_trailed", ev)
            return ev
        return None

    def _cancel_order(self, order: Any, reason: str) -> None:
        mt5 = self._api()
        ticket = int(getattr(order, "ticket", 0))
        req = {"action": TRADE_ACTION_REMOVE, "order": ticket}
        mt5.order_send(req)
        self._audit("mt5_order_cancelled", {"ticket": ticket, "symbol": getattr(order, "symbol", ""), "reason": reason})

    def sync_signals(
        self,
        signals: list[ScanSignal],
        allowed_bot_symbols: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Execute entries, dynamic risk-managed trailing SL, and exit reversed trades on connected MT5."""
        acct = self._ensure_trade_allowed()
        mt5 = self._api()
        allowed = allowed_bot_symbols if allowed_bot_symbols is not None else set(parse_mt5_symbols(self.settings.mt5_symbols))
        sig_by_sym = {s.symbol.upper(): s for s in signals if s.symbol.upper() in allowed}
        events: list[dict[str, Any]] = []

        # 1. Manage existing open MT5 positions (trail SL & close on opposite signal)
        open_positions = self.get_bot_positions()
        active_mt5_syms: set[str] = set()
        for pos in open_positions:
            active_mt5_syms.add(pos["symbol"])
            sig = sig_by_sym.get(pos["bot_symbol"])
            if sig is None:
                continue
            if sig.action == "WAIT" or (sig.action in ("BUY", "SELL") and sig.action != pos["side"] and sig.confidence >= 84 and sig.adx >= 20.0):
                closed = self._close_position(pos, f"reversal_{sig.action}" if sig.action != "WAIT" else "signal_WAIT")
                if closed:
                    events.append(closed)
                    active_mt5_syms.discard(pos["symbol"])
                continue
            sym_info = mt5.symbol_info(pos["symbol"])
            tick = mt5.symbol_info_tick(pos["symbol"])
            if sym_info is not None and tick is not None:
                ask_px = float(getattr(tick, "ask", 0.0))
                bid_px = float(getattr(tick, "bid", 0.0))
                target_sl = self._compute_risk_managed_trail_sl(pos, bid_px, ask_px, sym_info, sig)
                if target_sl is not None:
                    trailed = self._modify_sl(pos, target_sl, sym_info)
                    if trailed:
                        events.append(trailed)

        # 2. Cancel stale pending limit orders if signal disappeared or flipped
        pending_orders = self._get_bot_pending_orders()
        pending_mt5_syms: set[str] = set()
        for order in pending_orders:
            broker_sym = str(getattr(order, "symbol", ""))
            bot_sym = self._reverse_bot_symbol(broker_sym)
            otype = int(getattr(order, "type", 0))
            oside = "BUY" if otype in (ORDER_TYPE_BUY, ORDER_TYPE_BUY_LIMIT) else "SELL"
            sig = sig_by_sym.get(bot_sym)
            if sig is None or sig.action != oside:
                self._cancel_order(order, "signal_changed")
            else:
                pending_mt5_syms.add(broker_sym)

        # 3. Open fresh BUY/SELL trades for available MT5 symbols
        open_count = len(active_mt5_syms) + len(pending_mt5_syms)
        for bot_sym, sig in sig_by_sym.items():
            if sig.action not in ("BUY", "SELL") or sig.stop_loss is None or sig.target_3 is None:
                continue
            if sig.confidence < 74 or (sig.adx > 0 and sig.adx < 15.5):
                continue
            if open_count >= self.settings.mt5_max_open_positions:
                break
            broker_sym = self.resolve_symbol(bot_sym)
            if not broker_sym:
                # Gracefully skip symbols (e.g., BTC-USD/ETH-USD/SOL-USD) missing on this MT5 broker
                continue
            if broker_sym in active_mt5_syms or broker_sym in pending_mt5_syms:
                continue

            entry_ref = float(sig.entry_price or sig.price)
            sig_key = (bot_sym, sig.timeframe, sig.action, round(entry_ref, 5))
            if sig_key in self._executed_signal_keys:
                continue

            sym_info = mt5.symbol_info(broker_sym)
            tick = mt5.symbol_info_tick(broker_sym)
            if sym_info is None or tick is None:
                continue

            digits = int(getattr(sym_info, "digits", 2) or 2)
            ask = float(getattr(tick, "ask", 0.0))
            bid = float(getattr(tick, "bid", 0.0))
            if ask <= 0 or bid <= 0:
                continue

            is_limit = (
                self.settings.mt5_order_mode == "auto"
                and sig.entry_price is not None
                and (
                    (sig.action == "BUY" and sig.entry_price < bid - (ask - bid))
                    or (sig.action == "SELL" and sig.entry_price > ask + (ask - bid))
                )
            )
            if is_limit:
                order_type = ORDER_TYPE_BUY_LIMIT if sig.action == "BUY" else ORDER_TYPE_SELL_LIMIT
                exec_px = round(float(sig.entry_price), digits)
                action_type = TRADE_ACTION_PENDING
            else:
                order_type = ORDER_TYPE_BUY if sig.action == "BUY" else ORDER_TYPE_SELL
                exec_px = ask if sig.action == "BUY" else bid
                action_type = TRADE_ACTION_DEAL

            # Preserve intended SL risk distance relative to live MT5 fill price (handles Gold basis & spread)
            raw_sig_sl = float(sig.stop_loss)
            intended_risk = abs(entry_ref - raw_sig_sl)
            anchored_sl = (exec_px - intended_risk) if sig.action == "BUY" else (exec_px + intended_risk)
            if intended_risk > 0 and abs(exec_px - entry_ref) > max(1e-9, entry_ref * 0.0002):
                raw_sig_sl = anchored_sl
            sl_val, tp_val = self._clamp_stops(
                sig.action,
                exec_px,
                raw_sig_sl,
                sig.target_3,
                sym_info,
                bid=bid,
                ask=ask,
            )
            volume = self._risk_managed_volume(self.settings.mt5_lot_size, exec_px, sl_val, sym_info, acct)
            req: dict[str, Any] = {
                "action": action_type,
                "symbol": broker_sym,
                "volume": volume,
                "type": order_type,
                "price": exec_px,
                "sl": sl_val,
                "tp": tp_val,
                "deviation": 30,
                "magic": self.settings.mt5_magic_number,
                "comment": f"dhan_{sig.timeframe}_{sig.action}",
                "type_time": ORDER_TIME_GTC,
            }
            res, exec_px, sl_val, tp_val = self._send_with_stops_recovery(req, sig, sym_info, bid, ask, is_limit)
            ret = int(getattr(res, "retcode", -1)) if res is not None else -1
            if ret in (TRADE_RETCODE_DONE, TRADE_RETCODE_PLACED):
                self._executed_signal_keys.add(sig_key)
                order_ticket = int(getattr(res, "order", 0))
                if order_ticket > 0 and sl_val > 0:
                    self._initial_risks[order_ticket] = abs(exec_px - sl_val)
                open_count += 1
                ev = {
                    "action": f"{sig.action}_LIMIT" if is_limit else sig.action,
                    "bot_symbol": bot_sym,
                    "mt5_symbol": broker_sym,
                    "timeframe": sig.timeframe,
                    "volume": volume,
                    "price": exec_px,
                    "sl": sl_val,
                    "tp": tp_val,
                    "order_ticket": int(getattr(res, "order", 0)),
                }
                self._audit("mt5_order_sent", ev)
                events.append(ev)
            else:
                logger.warning(
                    "MT5 order rejected for %s (%s): retcode=%s comment=%s",
                    broker_sym,
                    sig.action,
                    ret,
                    getattr(res, "comment", ""),
                )
        return events
