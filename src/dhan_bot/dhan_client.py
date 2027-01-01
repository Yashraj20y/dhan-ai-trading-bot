"""DhanHQ v2 API client and public NSE intraday candle feed."""

import asyncio
import time
from datetime import datetime, timedelta
from typing import Any

import httpx
from pydantic import BaseModel

from dhan_bot.config import Settings
from dhan_bot.scanner import Candle


class WatchlistItem(BaseModel):
    """Instrument definition for scanning and optional Dhan order routing."""

    symbol: str
    display_name: str
    yahoo_symbol: str
    dhan_security_id: str | None = None
    dhan_segment: str = "NSE_EQ"
    dhan_instrument: str = "EQUITY"


DEFAULT_WATCHLIST: list[WatchlistItem] = [
    WatchlistItem(symbol="XAUUSD", display_name="Gold (Spot)", yahoo_symbol="GC=F", dhan_segment="COMMODITY", dhan_instrument="FUTCOM"),
    WatchlistItem(symbol="EURUSD", display_name="EUR / USD", yahoo_symbol="EURUSD=X", dhan_segment="FX", dhan_instrument="CURRENCY"),
    WatchlistItem(symbol="GBPUSD", display_name="GBP / USD", yahoo_symbol="GBPUSD=X", dhan_segment="FX", dhan_instrument="CURRENCY"),
    WatchlistItem(symbol="USDJPY", display_name="USD / JPY", yahoo_symbol="USDJPY=X", dhan_segment="FX", dhan_instrument="CURRENCY"),
    WatchlistItem(symbol="USDINR", display_name="USD / INR", yahoo_symbol="USDINR=X", dhan_segment="FX", dhan_instrument="CURRENCY"),
    WatchlistItem(symbol="BTC-USD", display_name="Bitcoin (24/7)", yahoo_symbol="BTC-USD", dhan_segment="CRYPTO", dhan_instrument="CRYPTO"),
    WatchlistItem(symbol="ETH-USD", display_name="Ethereum (24/7)", yahoo_symbol="ETH-USD", dhan_segment="CRYPTO", dhan_instrument="CRYPTO"),
    WatchlistItem(symbol="SOL-USD", display_name="Solana (24/7)", yahoo_symbol="SOL-USD", dhan_segment="CRYPTO", dhan_instrument="CRYPTO"),
    WatchlistItem(symbol="NIFTY50", display_name="NIFTY 50", yahoo_symbol="^NSEI", dhan_segment="IDX_I", dhan_instrument="INDEX"),
    WatchlistItem(symbol="BANKNIFTY", display_name="BANK NIFTY", yahoo_symbol="^NSEBANK", dhan_segment="IDX_I", dhan_instrument="INDEX"),
    WatchlistItem(symbol="RELIANCE", display_name="Reliance Ind.", yahoo_symbol="RELIANCE.NS"),
    WatchlistItem(symbol="TCS", display_name="TCS", yahoo_symbol="TCS.NS"),
    WatchlistItem(symbol="INFY", display_name="Infosys", yahoo_symbol="INFY.NS"),
    WatchlistItem(symbol="HDFCBANK", display_name="HDFC Bank", yahoo_symbol="HDFCBANK.NS"),
    WatchlistItem(symbol="ICICIBANK", display_name="ICICI Bank", yahoo_symbol="ICICIBANK.NS"),
    WatchlistItem(symbol="SBIN", display_name="SBI", yahoo_symbol="SBIN.NS"),
    WatchlistItem(symbol="ITC", display_name="ITC", yahoo_symbol="ITC.NS"),
    WatchlistItem(symbol="LT", display_name="Larsen & Toubro", yahoo_symbol="LT.NS"),
]

_DHAN_INTERVAL_MAP = {
    "1m": "1",
    "5m": "5",
    "15m": "15",
    "1h": "60",
}

_YAHOO_RANGE_MAP = {
    "1m": "5d",
    "5m": "15d",
    "15m": "1mo",
    "1h": "1mo",
}

_TIMEFRAME_SECONDS = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "1h": 3600,
}

# Swissquote real-time institutional BBO pairs (sub-second spot, zero Yahoo lag/429)
_SWISSQUOTE_PAIR_MAP: dict[str, tuple[str, int]] = {
    "GC=F": ("XAU/USD", 3),
    "SI=F": ("XAG/USD", 3),
    "EURUSD=X": ("EUR/USD", 5),
    "GBPUSD=X": ("GBP/USD", 5),
    "USDJPY=X": ("USD/JPY", 3),
    "AUDUSD=X": ("AUD/USD", 5),
    "USDCAD=X": ("USD/CAD", 5),
    "USDCHF=X": ("USD/CHF", 5),
}

_KRAKEN_FX_MAP: dict[str, str] = {
    "EURUSD=X": "EURUSD",
    "GBPUSD=X": "GBPUSD",
}

_KRAKEN_INTERVAL_MAP: dict[str, int] = {
    "1m": 1,
    "5m": 5,
    "15m": 15,
    "1h": 60,
}


class DhanAPIError(Exception):
    """Raised when DhanHQ v2 API returns an error or network failure."""


class DhanHQClient:
    """Async REST client for DhanHQ v2 APIs (https://api.dhan.co/v2)."""

    BASE_URL = "https://api.dhan.co/v2"

    def __init__(self, settings: Settings, http: httpx.AsyncClient | None = None) -> None:
        self.settings = settings
        self._owns_http = http is None
        self._http = http or httpx.AsyncClient(timeout=12.0)

    async def close(self) -> None:
        if self._owns_http:
            await self._http.aclose()

    def _headers(self) -> dict[str, str]:
        if not self.settings.has_dhan_credentials:
            raise DhanAPIError("DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN are not configured.")
        return {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "access-token": self.settings.dhan_access_token.strip(),
        }

    async def get_fund_limit(self) -> dict[str, Any]:
        """Fetch Dhan account available balance and margin limits."""
        resp = await self._http.get(f"{self.BASE_URL}/fundlimit", headers=self._headers())
        if resp.status_code >= 400:
            raise DhanAPIError(f"Dhan fundlimit error ({resp.status_code}): {resp.text}")
        return resp.json()

    async def get_positions(self) -> list[dict[str, Any]]:
        """Fetch active Dhan positions."""
        resp = await self._http.get(f"{self.BASE_URL}/positions", headers=self._headers())
        if resp.status_code >= 400:
            raise DhanAPIError(f"Dhan positions error ({resp.status_code}): {resp.text}")
        data = resp.json()
        return data if isinstance(data, list) else []

    async def fetch_intraday_candles(
        self,
        security_id: str,
        exchange_segment: str,
        instrument: str,
        timeframe: str = "5m",
    ) -> list[Candle]:
        """Fetch intraday candles from DhanHQ v2 `/charts/intraday`."""
        interval = _DHAN_INTERVAL_MAP.get(timeframe, "5")
        today = datetime.now().date()
        from_date = (today - timedelta(days=5)).isoformat()
        to_date = today.isoformat()

        payload = {
            "securityId": str(security_id),
            "exchangeSegment": exchange_segment,
            "instrument": instrument,
            "interval": interval,
            "oi": "false",
            "fromDate": from_date,
            "toDate": to_date,
        }
        resp = await self._http.post(
            f"{self.BASE_URL}/charts/intraday",
            headers=self._headers(),
            json=payload,
        )
        if resp.status_code >= 400:
            raise DhanAPIError(f"Dhan charts error ({resp.status_code}): {resp.text}")

        data = resp.json()
        opens = data.get("open", [])
        highs = data.get("high", [])
        lows = data.get("low", [])
        closes = data.get("close", [])
        volumes = data.get("volume", [])
        timestamps = data.get("timestamp", [])

        candles: list[Candle] = []
        for i in range(min(len(opens), len(highs), len(lows), len(closes), len(timestamps))):
            candles.append(
                Candle(
                    ts=int(timestamps[i]),
                    open=float(opens[i]),
                    high=float(highs[i]),
                    low=float(lows[i]),
                    close=float(closes[i]),
                    volume=float(volumes[i]) if i < len(volumes) else 0.0,
                )
            )
        return candles

    async def place_order(
        self,
        security_id: str,
        exchange_segment: str,
        transaction_type: str,
        quantity: int,
        product_type: str = "INTRADAY",
        order_type: str = "MARKET",
        price: float = 0.0,
    ) -> dict[str, Any]:
        """Place a live order on DhanHQ v2 `/orders`."""
        if not self.settings.allow_live_trading or self.settings.trading_mode != "live":
            raise DhanAPIError(
                "Live Dhan orders are blocked unless TRADING_MODE=live and ALLOW_LIVE_TRADING=true."
            )
        payload = {
            "dhanClientId": self.settings.dhan_client_id.strip(),
            "correlationId": f"scan_{int(datetime.now().timestamp())}",
            "transactionType": transaction_type.upper(),
            "exchangeSegment": exchange_segment,
            "productType": product_type,
            "orderType": order_type,
            "validity": "DAY",
            "securityId": str(security_id),
            "quantity": str(quantity),
            "disclosedQuantity": "",
            "price": str(price) if price > 0 else "",
            "triggerPrice": "",
            "afterMarketOrder": False,
            "amoTime": "",
            "boProfitValue": "",
            "boStopLossValue": "",
        }
        resp = await self._http.post(
            f"{self.BASE_URL}/orders",
            headers=self._headers(),
            json=payload,
        )
        if resp.status_code >= 400:
            raise DhanAPIError(f"Dhan order error ({resp.status_code}): {resp.text}")
        return resp.json()


class PublicNSEFeed:
    """Fetches public NSE & Crypto intraday candles with caching and cloud fallbacks."""

    def __init__(self, http: httpx.AsyncClient | None = None) -> None:
        self._owns_http = http is None
        self._http = http or httpx.AsyncClient(
            timeout=10.0,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/125.0.0.0 Safari/537.36",
                "Accept": "application/json,text/plain,*/*",
            },
        )
        self._sem = asyncio.Semaphore(12)
        self._cache: dict[tuple[str, str], tuple[float, list[Candle]]] = {}
        self._live_cache: dict[tuple[str, str], tuple[float, Candle]] = {}
        self._last_good_candles: dict[tuple[str, str], list[Candle]] = {}
        self._spot_cache: dict[str, tuple[float, float]] = {}
        self._bbo_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._taker_cache: dict[tuple[str, str], dict[int, dict[str, float | int]]] = {}
        self._micro_cache: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
        self._daily_cache: dict[str, tuple[float, list[Candle]]] = {}
        self._spot_bars: dict[tuple[str, str], Candle] = {}
        self._spot_history: dict[tuple[str, str], dict[int, Candle]] = {}

    async def _fetch_swissquote_mid(self, yahoo_symbol: str) -> float | None:
        """Fetch live institutional Spot bid/ask mid price for Gold, Silver, and major Forex pairs."""
        entry = _SWISSQUOTE_PAIR_MAP.get(yahoo_symbol)
        if not entry:
            return None
        pair_path, prec = entry
        now = time.time()
        cached = self._spot_cache.get(yahoo_symbol)
        if cached and (now - cached[0]) < 0.8:
            return cached[1]
        try:
            resp = await self._http.get(
                f"https://forex-data-feed.swissquote.com/public-quotes/bboquotes/instrument/{pair_path}",
                timeout=3.5,
            )
            if resp.status_code != 200:
                return cached[1] if (cached and (now - cached[0]) < 30.0) else None
            payload = resp.json()
            if not isinstance(payload, list) or not payload:
                return cached[1] if (cached and (now - cached[0]) < 30.0) else None
            profiles = payload[0].get("spreadProfilePrices") or []
            chosen = next((p for p in profiles if p.get("spreadProfile") == "standard"), None) or (profiles[0] if profiles else None)
            if not chosen:
                return cached[1] if (cached and (now - cached[0]) < 30.0) else None
            bid = float(chosen.get("bid") or 0.0)
            ask = float(chosen.get("ask") or 0.0)
            if bid > 0 and ask > 0:
                mid = round((bid + ask) / 2.0, prec)
                spread = round(ask - bid, prec + 1)
                spread_pct = round((spread / mid) * 100.0, 5) if mid > 0 else 0.0
                self._spot_cache[yahoo_symbol] = (time.time(), mid)
                self._bbo_cache[yahoo_symbol] = (
                    time.time(),
                    {
                        "available": True,
                        "bid": bid,
                        "ask": ask,
                        "mid": mid,
                        "spread": spread,
                        "spread_pct": spread_pct,
                        "source": "swissquote_bbo",
                    },
                )
                return mid
        except Exception:
            pass
        return cached[1] if (cached and (now - cached[0]) < 30.0) else None

    async def _fetch_spot_gold_mid(self) -> float | None:
        """Fetch live institutional Spot Gold (XAU/USD) mid price to remove COMEX futures basis."""
        return await self._fetch_swissquote_mid("GC=F")

    @staticmethod
    def _apply_basis(candles: list[Candle], spot_mid: float, prec: int = 2) -> list[Candle]:
        if not candles or spot_mid <= 0:
            return candles
        last_close = candles[-1].close
        if last_close <= 0 or abs(spot_mid - last_close) >= last_close * 0.08:
            return candles
        basis = round(spot_mid - last_close, prec)
        min_basis = 0.05 if prec <= 2 else (10.0 ** -prec)
        if abs(basis) < min_basis:
            return candles
        shifted = [
            Candle(
                ts=c.ts,
                open=round(c.open + basis, prec),
                high=round(c.high + basis, prec),
                low=round(c.low + basis, prec),
                close=round(c.close + basis, prec),
                volume=c.volume,
            )
            for c in candles
        ]
        last = shifted[-1]
        shifted[-1] = Candle(
            ts=last.ts,
            open=last.open,
            high=max(last.high, spot_mid),
            low=min(last.low, spot_mid),
            close=spot_mid,
            volume=last.volume,
        )
        return shifted

    @staticmethod
    def _merge_spot_tick(
        prev_bar: Candle | None,
        fallback_open: float | None,
        price: float,
        timeframe: str,
        now_ts: int | None = None,
    ) -> Candle:
        """Build or update the active wall-clock timeframe candle with a live price tick."""
        step = _TIMEFRAME_SECONDS.get(timeframe, 300)
        ts_val = int(now_ts if now_ts is not None else time.time())
        bucket = ts_val - (ts_val % step)
        if prev_bar is not None and prev_bar.ts == bucket:
            # Guard against cross-feed basis jumps creating a fake giant 1m candle
            jump_cap = max(prev_bar.open * (0.0025 if timeframe == "1m" else 0.005), 0.002)
            if abs(price - prev_bar.open) > jump_cap:
                return Candle(
                    ts=bucket,
                    open=price,
                    high=price,
                    low=price,
                    close=price,
                    volume=prev_bar.volume,
                )
            return Candle(
                ts=bucket,
                open=prev_bar.open,
                high=max(prev_bar.high, price),
                low=min(prev_bar.low, price),
                close=price,
                volume=prev_bar.volume,
            )
        open_px = fallback_open if fallback_open is not None else (prev_bar.close if prev_bar is not None else price)
        return Candle(
            ts=bucket,
            open=open_px,
            high=max(open_px, price),
            low=min(open_px, price),
            close=price,
            volume=0.0,
        )

    async def close(self) -> None:
        if self._owns_http:
            await self._http.aclose()

    @staticmethod
    def _binance_pair(yahoo_symbol: str) -> str | None:
        if yahoo_symbol.endswith("-USD"):
            return f"{yahoo_symbol.split('-', 1)[0].upper()}USDT"
        return None

    @staticmethod
    def _bucket_candles(candles: list[Candle], timeframe: str) -> list[Candle]:
        """Align candles to timeframe boundaries and merge off-grid live ticks into the active bar."""
        step = _TIMEFRAME_SECONDS.get(timeframe, 300)
        out: list[Candle] = []
        for c in sorted(candles, key=lambda x: x.ts):
            b_ts = c.ts - (c.ts % step)
            if out and out[-1].ts == b_ts:
                prev = out[-1]
                out[-1] = Candle(
                    ts=b_ts,
                    open=prev.open,
                    high=max(prev.high, c.high, c.close),
                    low=min(prev.low, c.low, c.close),
                    close=c.close,
                    volume=max(prev.volume, c.volume),
                )
            else:
                out.append(
                    Candle(
                        ts=b_ts,
                        open=c.open,
                        high=max(c.high, c.open, c.close),
                        low=min(c.low, c.open, c.close),
                        close=c.close,
                        volume=c.volume,
                    )
                )
        return out

    @staticmethod
    def _coinbase_pair(yahoo_symbol: str) -> str:
        sym = yahoo_symbol.strip().upper()
        if sym.endswith("-USD") and len(sym) > 4:
            return sym
        return ""

    async def _fetch_coinbase_crypto(self, yahoo_symbol: str, timeframe: str) -> list[Candle]:
        pair = self._coinbase_pair(yahoo_symbol)
        if not pair:
            raise DhanAPIError(f"Unsupported Coinbase pair for {yahoo_symbol}")
        granularity = _TIMEFRAME_SECONDS.get(timeframe, 300)
        url = f"https://api.exchange.coinbase.com/products/{pair}/candles?granularity={granularity}"
        resp, live_tick = await asyncio.gather(
            self._http.get(url, headers={"User-Agent": "dhan-scanner-bot/1.0"}),
            self._fetch_coinbase_tick(yahoo_symbol, timeframe),
            return_exceptions=True,
        )
        if isinstance(resp, Exception):
            raise resp
        if resp.status_code >= 400:
            raise DhanAPIError(f"Coinbase feed error ({resp.status_code}) for {pair}")
        rows = resp.json()
        if not isinstance(rows, list) or not rows:
            raise DhanAPIError(f"Empty Coinbase candles for {pair}")
        rows_sorted = sorted(rows, key=lambda r: int(r[0]))[-300:]
        candles = [
            Candle(
                ts=int(r[0]),
                open=float(r[3]),
                high=float(r[2]),
                low=float(r[1]),
                close=float(r[4]),
                volume=float(r[5]),
            )
            for r in rows_sorted
        ]
        # Fill any 1-5m lag gap at the tail of Coinbase /candles using real-time Binance bars
        now_ts = int(time.time())
        cur_bucket = now_ts - (now_ts % granularity)
        if candles and candles[-1].ts < cur_bucket:
            try:
                b_bars = await self._fetch_binance_crypto(yahoo_symbol, timeframe, limit=25)
                if b_bars:
                    anchor = next((b for b in reversed(b_bars) if b.ts <= candles[-1].ts), None)
                    if anchor is not None and abs(candles[-1].close - anchor.close) < max(candles[-1].close, 1e-6) * 0.05:
                        seam = candles[-1].close - anchor.close
                        missing = [
                            Candle(
                                ts=b.ts,
                                open=b.open + seam,
                                high=b.high + seam,
                                low=b.low + seam,
                                close=b.close + seam,
                                volume=b.volume,
                            )
                            for b in b_bars
                            if candles[-1].ts < b.ts <= cur_bucket
                        ]
                        if missing:
                            candles = (candles + missing)[-150:]
            except Exception:
                pass
        # Overlay current live spot price onto the current bucket because Coinbase /candles lags 1-4m
        if isinstance(live_tick, Candle) and candles:
            last = candles[-1]
            if abs(live_tick.close - last.close) < max(last.close, 1e-6) * 0.05:
                ckey = (yahoo_symbol, timeframe)
                if live_tick.ts == last.ts:
                    candles[-1] = Candle(
                        ts=last.ts,
                        open=last.open,
                        high=max(last.high, live_tick.close),
                        low=min(last.low, live_tick.close),
                        close=live_tick.close,
                        volume=max(last.volume, live_tick.volume),
                    )
                elif live_tick.ts > last.ts:
                    open_px = last.close
                    candles = (candles + [Candle(
                        ts=live_tick.ts,
                        open=open_px,
                        high=max(open_px, live_tick.close),
                        low=min(open_px, live_tick.close),
                        close=live_tick.close,
                        volume=live_tick.volume,
                    )])[-150:]
                self._spot_bars[ckey] = candles[-1]
        return candles

    async def _fetch_coinbase_tick(self, yahoo_symbol: str, timeframe: str) -> Candle | None:
        pair = self._coinbase_pair(yahoo_symbol)
        if not pair:
            return None
        url = f"https://api.exchange.coinbase.com/products/{pair}/ticker"
        price = 0.0
        try:
            resp = await self._http.get(url, headers={"User-Agent": "dhan-scanner-bot/1.0"})
            if resp.status_code < 400:
                data = resp.json()
                if isinstance(data, dict):
                    price = float(data.get("price") or 0)
                    if price <= 0:
                        bid = float(data.get("bid") or 0)
                        ask = float(data.get("ask") or 0)
                        if bid > 0 and ask > 0:
                            price = (bid + ask) / 2.0
        except Exception:
            price = 0.0

        vol = 0.0
        if price <= 0:
            try:
                b_bars = await self._fetch_binance_crypto(yahoo_symbol, timeframe, limit=10)
                if b_bars:
                    ckey = (yahoo_symbol, timeframe)
                    scan_cached = self._cache.get(ckey)
                    scan_bars = scan_cached[1] if scan_cached else self._last_good_candles.get(ckey)
                    seam = 0.0
                    if scan_bars:
                        anchor = next((b for b in reversed(b_bars) if b.ts <= scan_bars[-1].ts), None)
                        if anchor is not None and abs(scan_bars[-1].close - anchor.close) < max(scan_bars[-1].close, 1e-6) * 0.05:
                            seam = scan_bars[-1].close - anchor.close
                    price = b_bars[-1].close + seam
                    vol = b_bars[-1].volume
            except Exception:
                return None
        if price <= 0:
            return None
        ckey = (yahoo_symbol, timeframe)
        step = _TIMEFRAME_SECONDS.get(timeframe, 300)
        now_ts = int(time.time())
        cur_bucket = now_ts - (now_ts % step)
        prev_spot = self._spot_bars.get(ckey)
        fallback_open: float | None = None
        scan_cached = self._cache.get(ckey)
        scan_bars = scan_cached[1] if scan_cached else self._last_good_candles.get(ckey)
        if scan_bars:
            last_scan = scan_bars[-1]
            if last_scan.ts == cur_bucket and (prev_spot is None or prev_spot.ts != cur_bucket):
                prev_spot = last_scan
            elif last_scan.ts < cur_bucket:
                fallback_open = last_scan.close
        bar = self._merge_spot_tick(
            prev_spot,
            fallback_open,
            price,
            timeframe,
            now_ts=now_ts,
        )
        if vol > 0 and bar.volume == 0.0:
            bar = Candle(ts=bar.ts, open=bar.open, high=bar.high, low=bar.low, close=bar.close, volume=vol)
        return bar

    async def _fetch_binance_crypto(self, yahoo_symbol: str, timeframe: str, limit: int = 300) -> list[Candle]:
        pair = self._binance_pair(yahoo_symbol) or f"{yahoo_symbol.split('-', 1)[0].upper()}USDT"
        url = f"https://data-api.binance.vision/api/v3/klines?symbol={pair}&interval={timeframe}&limit={limit}"
        resp = await self._http.get(url)
        if resp.status_code >= 400:
            raise DhanAPIError(f"Binance data feed error ({resp.status_code}) for {pair}")
        rows = resp.json()
        if not isinstance(rows, list) or not rows:
            raise DhanAPIError(f"Empty Binance klines for {pair}")
        candles = [
            Candle(
                ts=int(int(r[0]) / 1000),
                open=float(r[1]),
                high=float(r[2]),
                low=float(r[3]),
                close=float(r[4]),
                volume=float(r[5]),
            )
            for r in rows
        ]
        # Store real Binance taker-buy base volume & trade counts (r[9], r[8]) without extra API calls
        self._taker_cache[(yahoo_symbol, timeframe)] = {
            int(int(r[0]) / 1000): {
                "total_vol": float(r[5]),
                "quote_vol": float(r[7]) if len(r) > 7 else 0.0,
                "trade_count": int(r[8]) if len(r) > 8 else 0,
                "taker_buy_vol": float(r[9]) if len(r) > 9 else 0.0,
            }
            for r in rows
        }
        return candles

    async def _fetch_gold_ohlc(self, timeframe: str, limit: int = 300) -> list[Candle]:
        """Fetch liquid institutional XAUUSDT futures OHLC first, falling back to PAXG-USD only if unavailable."""
        try:
            fetch_lim = max(limit, 600) if timeframe == "1m" else limit
            url = f"https://fapi.binance.com/fapi/v1/klines?symbol=XAUUSDT&interval={timeframe}&limit={fetch_lim}"
            resp = await self._http.get(url)
            if resp.status_code < 400:
                rows = resp.json()
                if isinstance(rows, list) and len(rows) >= 53:
                    bars = [
                        Candle(
                            ts=int(int(r[0]) / 1000),
                            open=float(r[1]),
                            high=float(r[2]),
                            low=float(r[3]),
                            close=float(r[4]),
                            volume=float(r[5]),
                        )
                        for r in rows
                    ]
                    if timeframe == "1m" and sum(1 for c in bars[-60:] if (c.high - c.low) <= 0.04) >= 20:
                        active = [c for c in bars if (c.high - c.low) > 0.04]
                        if len(active) >= 53:
                            return active[-limit:]
                    return bars[-limit:]
        except Exception:
            pass
        return await self._fetch_binance_crypto("PAXG-USD", timeframe, limit=limit)

    async def _fetch_kraken_ohlc(self, pair: str, timeframe: str) -> list[Candle]:
        """Fetch real 5-decimal intraday OHLC candles for major FX pairs (no flat Yahoo staircase bars)."""
        interval = _KRAKEN_INTERVAL_MAP.get(timeframe, 5)
        url = f"https://api.kraken.com/0/public/OHLC?pair={pair}&interval={interval}"
        resp = await self._http.get(url)
        if resp.status_code >= 400:
            raise DhanAPIError(f"Kraken OHLC error ({resp.status_code}) for {pair}")
        payload = resp.json()
        result = payload.get("result") or {}
        series = next((v for k, v in result.items() if k != "last" and isinstance(v, list)), None)
        if not series:
            raise DhanAPIError(f"Empty Kraken OHLC for {pair}")
        candles = [
            Candle(
                ts=int(row[0]),
                open=float(row[1]),
                high=float(row[2]),
                low=float(row[3]),
                close=float(row[4]),
                volume=float(row[6]) if len(row) > 6 else 0.0,
            )
            for row in series[-300:]
        ]
        return self._bucket_candles(candles, timeframe)

    async def _fetch_yahoo_chart(
        self,
        yahoo_symbol: str,
        timeframe: str,
        rng_override: str | None = None,
    ) -> list[Candle]:
        rng = rng_override or _YAHOO_RANGE_MAP.get(timeframe, "5d")
        step = _TIMEFRAME_SECONDS.get(timeframe, 300)
        last_err: Exception | None = None
        for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
            url = f"https://{host}/v8/finance/chart/{yahoo_symbol}?interval={timeframe}&range={rng}"
            try:
                resp = await self._http.get(url)
                if resp.status_code == 429:
                    last_err = DhanAPIError(f"Yahoo feed error (429) for {yahoo_symbol}")
                    await asyncio.sleep(0.35)
                    continue
                if resp.status_code >= 400:
                    last_err = DhanAPIError(f"Yahoo feed error ({resp.status_code}) for {yahoo_symbol}")
                    continue
                payload = resp.json()
                result_list = payload.get("chart", {}).get("result") or []
                if not result_list:
                    last_err = DhanAPIError(f"No candle data returned for {yahoo_symbol}")
                    continue

                chart = result_list[0]
                meta = chart.get("meta") or {}
                timestamps = chart.get("timestamp") or []
                quote = (chart.get("indicators", {}).get("quote") or [{}])[0]
                opens = quote.get("open") or []
                highs = quote.get("high") or []
                lows = quote.get("low") or []
                closes = quote.get("close") or []
                volumes = quote.get("volume") or []

                candles: list[Candle] = []
                for i in range(len(timestamps)):
                    if (
                        i >= len(opens)
                        or opens[i] is None
                        or highs[i] is None
                        or lows[i] is None
                        or closes[i] is None
                    ):
                        continue
                    candles.append(
                        Candle(
                            ts=int(timestamps[i]),
                            open=float(opens[i]),
                            high=float(highs[i]),
                            low=float(lows[i]),
                            close=float(closes[i]),
                            volume=float(volumes[i] or 0.0) if i < len(volumes) else 0.0,
                        )
                    )
                bucketed = self._bucket_candles(candles, timeframe) if candles else []
                reg_px_raw = meta.get("regularMarketPrice")
                reg_ts_raw = meta.get("regularMarketTime")
                if reg_px_raw is not None and reg_ts_raw is not None:
                    try:
                        reg_px = float(reg_px_raw)
                        reg_ts = int(reg_ts_raw)
                        if reg_px > 0 and reg_ts > 0:
                            reg_bucket = reg_ts - (reg_ts % step)
                            if not bucketed:
                                bucketed.append(
                                    Candle(ts=reg_bucket, open=reg_px, high=reg_px, low=reg_px, close=reg_px, volume=0.0)
                                )
                            elif reg_bucket > bucketed[-1].ts:
                                prev_c = bucketed[-1].close
                                bucketed.append(
                                    Candle(
                                        ts=reg_bucket,
                                        open=prev_c,
                                        high=max(prev_c, reg_px),
                                        low=min(prev_c, reg_px),
                                        close=reg_px,
                                        volume=0.0,
                                    )
                                )
                            elif reg_bucket == bucketed[-1].ts:
                                last = bucketed[-1]
                                bucketed[-1] = Candle(
                                    ts=last.ts,
                                    open=last.open,
                                    high=max(last.high, reg_px),
                                    low=min(last.low, reg_px),
                                    close=reg_px,
                                    volume=last.volume,
                                )
                    except (TypeError, ValueError):
                        pass
                if bucketed:
                    return bucketed[-250:]
            except Exception as exc:
                last_err = exc
        if last_err:
            raise DhanAPIError(str(last_err))
        raise DhanAPIError(f"Failed to fetch candles for {yahoo_symbol}")

    def _overlay_live_spot(
        self,
        candles: list[Candle],
        yahoo_symbol: str,
        timeframe: str,
        spot_mid: float,
    ) -> list[Candle]:
        """Align historical candles cleanly to institutional spot (v13) while blocking outlier wicks."""
        entry = _SWISSQUOTE_PAIR_MAP.get(yahoo_symbol)
        prec = entry[1] if entry else 2
        needs_basis = yahoo_symbol in ("GC=F", "SI=F") or (
            bool(candles)
            and candles[-1].close > 0
            and abs(spot_mid - candles[-1].close) > max(candles[-1].close * 0.0004, 0.0003)
        )
        aligned = self._apply_basis(candles, spot_mid, prec=prec) if needs_basis else list(candles)
        ckey = (yahoo_symbol, timeframe)
        step = _TIMEFRAME_SECONDS.get(timeframe, 300)
        now_ts = int(time.time())
        cur_bucket = now_ts - (now_ts % step)
        existing_spot = self._spot_bars.get(ckey)
        spot_hist = self._spot_history.get(ckey)
        if spot_hist:
            aligned = [spot_hist.get(b.ts, b) if b.ts < cur_bucket else b for b in aligned]
        recent_ranges = sorted(max(c.high - c.low, 0.0) for c in aligned[-20:]) if aligned else [0.0]
        med_range = recent_ranges[len(recent_ranges) // 2] if recent_ranges else 0.0
        pct_cap = 0.0006 if timeframe == "1m" else 0.0015
        max_dev = max(med_range * 2.5, spot_mid * pct_cap, 0.0015)

        if aligned and aligned[-1].ts >= cur_bucket:
            last = aligned[-1]
            # If last.open is far away from spot_mid (e.g. futures/spot seam jump), anchor cleanly to prev close or spot_mid
            prev_close = aligned[-2].close if len(aligned) >= 2 else spot_mid
            safe_open = last.open if abs(last.open - spot_mid) <= max_dev else prev_close
            if abs(safe_open - spot_mid) > max_dev:
                safe_open = spot_mid
            anchor_hi = max(safe_open, spot_mid)
            anchor_lo = min(safe_open, spot_mid)
            cand_hi = [anchor_hi]
            cand_lo = [anchor_lo]
            if abs(last.high - anchor_hi) <= max_dev:
                cand_hi.append(last.high)
            if abs(last.low - anchor_lo) <= max_dev:
                cand_lo.append(last.low)
            if existing_spot and existing_spot.ts == cur_bucket:
                if abs(existing_spot.high - anchor_hi) <= max_dev:
                    cand_hi.append(existing_spot.high)
                if abs(existing_spot.low - anchor_lo) <= max_dev:
                    cand_lo.append(existing_spot.low)
            live_bar = Candle(
                ts=cur_bucket,
                open=round(safe_open, prec),
                high=round(max(cand_hi), prec),
                low=round(min(cand_lo), prec),
                close=round(spot_mid, prec),
                volume=last.volume,
            )
            aligned[-1] = live_bar
            self._spot_bars[ckey] = live_bar
            return aligned

        if aligned and aligned[-1].ts < cur_bucket:
            if yahoo_symbol == "GC=F" and (cur_bucket - aligned[-1].ts) > max(step * 4, 900):
                return aligned
            gap_bars = (cur_bucket - aligned[-1].ts) > step * 2
            ref_open = (
                round(spot_mid, prec)
                if gap_bars or abs(spot_mid - aligned[-1].close) > max_dev
                else aligned[-1].close
            )
            live_bar = self._merge_spot_tick(
                existing_spot if existing_spot and existing_spot.ts == cur_bucket else None,
                ref_open,
                round(spot_mid, prec),
                timeframe,
                now_ts=now_ts,
            )
            self._spot_bars[ckey] = live_bar
            return aligned + [live_bar]

        return aligned

    @staticmethod
    def _has_active_ohlc(candles: list[Candle], min_moving: int = 12) -> bool:
        """Return True when recent candles have meaningful OHLC ranges rather than flat/micro-tick dashes."""
        if not candles:
            return False
        tail = candles[-30:]
        moving = sum(1 for c in tail if (c.high - c.low) >= max(abs(c.close) * 0.00008, 1e-5))
        return moving >= min(min_moving, max(3, len(tail) // 2))

    @classmethod
    def _is_market_closed(cls, yahoo_symbol: str, candles: list[Candle], step: int) -> bool:
        """Return True when a non-24x7 asset (Gold, FX, NSE) is on holiday/weekend or has no recent session bars."""
        if cls._coinbase_pair(yahoo_symbol) or cls._binance_pair(yahoo_symbol):
            return False
        is_global_fx_gold = (
            yahoo_symbol in ("GC=F", "SI=F")
            or yahoo_symbol in _SWISSQUOTE_PAIR_MAP
            or yahoo_symbol in _KRAKEN_FX_MAP
            or yahoo_symbol.endswith("=X")
        )
        if is_global_fx_gold:
            now_utc = datetime.utcnow()
            if (now_utc.month == 1 and now_utc.day == 1) or (now_utc.month == 12 and now_utc.day == 25):
                return True
            wd = now_utc.weekday()
            if wd == 5 or (wd == 4 and now_utc.hour >= 22) or (wd == 6 and now_utc.hour < 22):
                return True
        if not candles:
            return False
        return (int(time.time()) - candles[-1].ts) > max(step * 4, 900)

    @staticmethod
    def _is_nse_open_ist() -> bool:
        """Return True during Indian equity market hours (Mon-Fri 09:00-15:45 IST)."""
        ist = datetime.utcnow() + timedelta(hours=5, minutes=30)
        if ist.weekday() >= 5:
            return False
        mins = ist.hour * 60 + ist.minute
        return (9 * 60) <= mins <= (15 * 60 + 45)

    @staticmethod
    def _sanitize_outlier_candles(candles: list[Candle], prec: int = 3) -> list[Candle]:
        """Clamp isolated single-bar data glitches/seam jumps so normal candles stay readable on all pairs."""
        if len(candles) < 8:
            return candles
        non_zero = sorted(b.high - b.low for b in candles if b.high > b.low)
        if not non_zero:
            return candles
        med_range = non_zero[len(non_zero) // 2]
        ref_price = candles[-1].close or candles[0].close or 1.0
        spike_thresh = max(med_range * 4.0, ref_price * 0.0008)
        seam_thresh = max(med_range * 3.0, ref_price * 0.0010)
        wick_thresh = max(med_range * 3.5, ref_price * 0.0006)
        out: list[Candle] = [candles[0]]
        for i in range(1, len(candles)):
            b = candles[i]
            prev_b = out[-1]
            prev_c = prev_b.close
            o, h, l, c = b.open, b.high, b.low, b.close
            # 1) Smooth seam-open gap if open jumped far from prev_close while close stayed near prev_close
            if abs(o - prev_c) > seam_thresh and abs(c - prev_c) <= seam_thresh:
                o = round(prev_c, prec)
                h = round(max(o, c, min(h, max(o, c) + med_range * 1.5)), prec)
                l = round(min(o, c, max(l, min(o, c) - med_range * 1.5)), prec)
            # 2) Clamp isolated middle-bar flash spike or fake hammer wick that neither neighbor touched
            if i < len(candles) - 1:
                next_b = candles[i + 1]
                next_c = next_b.close
                if (h - l) > spike_thresh and abs(next_c - prev_c) < spike_thresh * 0.45:
                    band_hi = max(prev_c, next_c) + med_range * 1.5
                    band_lo = min(prev_c, next_c) - med_range * 1.5
                    if abs(c - prev_c) > spike_thresh * 0.8:
                        c = round((prev_c + next_c) / 2.0, prec)
                    if abs(o - prev_c) > spike_thresh * 0.8:
                        o = round(prev_c, prec)
                    h = round(max(o, c, min(h, band_hi)), prec)
                    l = round(min(o, c, max(l, band_lo)), prec)
                else:
                    body_hi = max(o, c)
                    body_lo = min(o, c)
                    if (h - body_hi) > wick_thresh and max(prev_b.high, next_b.high) < (h - med_range * 1.5):
                        h = round(max(body_hi, max(prev_b.high, next_b.high, body_hi) + med_range * 0.5), prec)
                    if (body_lo - l) > wick_thresh and min(prev_b.low, next_b.low) > (l + med_range * 1.5):
                        l = round(min(body_lo, min(prev_b.low, next_b.low, body_lo) - med_range * 0.5), prec)
            else:
                # 3) Clamp an unconfirmed giant spike on the very last bar relative to recent median range
                if (h - l) > max(med_range * 4.5, ref_price * 0.0022) and abs(o - prev_c) <= seam_thresh:
                    cap_hi = max(o, c, prev_c) + med_range * 1.8
                    cap_lo = min(o, c, prev_c) - med_range * 1.8
                    if abs(c - prev_c) > max(med_range * 4.5, ref_price * 0.0022):
                        c = round(prev_c, prec)
                    h = round(max(o, c, min(h, cap_hi)), prec)
                    l = round(min(o, c, max(l, cap_lo)), prec)
            out.append(Candle(ts=b.ts, open=o, high=h, low=l, close=c, volume=b.volume))
        return out

    async def fetch_candles(self, yahoo_symbol: str, timeframe: str = "5m") -> list[Candle]:
        ckey = (yahoo_symbol, timeframe)
        step = _TIMEFRAME_SECONDS.get(timeframe, 300)
        is_24x7 = bool(
            self._coinbase_pair(yahoo_symbol)
            or self._binance_pair(yahoo_symbol)
            or yahoo_symbol in _SWISSQUOTE_PAIR_MAP
            or yahoo_symbol in _KRAKEN_FX_MAP
            or yahoo_symbol == "GC=F"
        )
        cache_ttl = 2.0 if is_24x7 else (10.0 if self._is_nse_open_ist() else 60.0)
        now = time.time()
        cur_bucket = int(now) - (int(now) % step)
        cached = self._cache.get(ckey)
        if cached:
            age = now - cached[0]
            closed_cached = self._is_market_closed(yahoo_symbol, cached[1], step)
            eff_ttl = 30.0 if closed_cached else cache_ttl
            if age < eff_ttl and (closed_cached or not is_24x7 or not cached[1] or cached[1][-1].ts >= cur_bucket):
                return cached[1]

        async with self._sem:
            now_inner = time.time()
            cur_bucket_inner = int(now_inner) - (int(now_inner) % step)
            cached = self._cache.get(ckey)
            if cached:
                age_inner = now_inner - cached[0]
                closed_inner = self._is_market_closed(yahoo_symbol, cached[1], step)
                eff_ttl_inner = 30.0 if closed_inner else cache_ttl
                if age_inner < eff_ttl_inner and (closed_inner or not is_24x7 or not cached[1] or cached[1][-1].ts >= cur_bucket_inner):
                    return cached[1]

            if self._coinbase_pair(yahoo_symbol):
                try:
                    candles = self._sanitize_outlier_candles(
                        await self._fetch_coinbase_crypto(yahoo_symbol, timeframe), prec=2
                    )
                    self._last_good_candles[ckey] = candles
                    self._cache[ckey] = (time.time(), candles)
                    return candles
                except Exception:
                    pass

            if self._binance_pair(yahoo_symbol):
                try:
                    candles = self._sanitize_outlier_candles(
                        await self._fetch_binance_crypto(yahoo_symbol, timeframe), prec=2
                    )
                    self._last_good_candles[ckey] = candles
                    self._cache[ckey] = (time.time(), candles)
                    return candles
                except Exception:
                    pass

            candles: list[Candle] | None = None
            kraken_pair = _KRAKEN_FX_MAP.get(yahoo_symbol)
            if kraken_pair:
                try:
                    k_bars = await self._fetch_kraken_ohlc(kraken_pair, timeframe)
                    if len(k_bars) >= 55:
                        candles = k_bars
                except Exception:
                    candles = None

            if candles is None:
                try:
                    candles = await self._fetch_yahoo_chart(yahoo_symbol, timeframe)
                except Exception:
                    candles = None
                if yahoo_symbol == "GC=F":
                    flat_cnt = sum(1 for c in (candles or [])[-30:] if c.high <= c.low)
                    if not candles or len(candles) < 53 or flat_cnt >= 4:
                        try:
                            gold_bars = await self._fetch_gold_ohlc(timeframe)
                            if len(gold_bars) >= 53 and (self._has_active_ohlc(gold_bars, 8) or not candles or len(candles) < 53):
                                candles = gold_bars
                        except Exception:
                            pass
                if candles is None:
                    if ckey in self._last_good_candles:
                        candles = list(self._last_good_candles[ckey])
                    else:
                        raise DhanAPIError(f"Failed to fetch candles for {yahoo_symbol}")

            # Backfill missing earlier, mid-session gap, or delayed COMEX GC=F bars using continuous spot-gold PAXGUSDT candles (v13)
            if yahoo_symbol == "GC=F" and candles:
                step = _TIMEFRAME_SECONDS.get(timeframe, 300)
                cur_bucket = int(time.time()) - (int(time.time()) % step)
                gap_indices = [
                    i for i in range(max(1, len(candles) - 120), len(candles))
                    if (candles[i].ts - candles[i - 1].ts) > step * 10
                ]
                if gap_indices:
                    last_gap = gap_indices[-1]
                    post_gap = candles[last_gap:]
                    pre_gap = candles[:last_gap]
                    if len(post_gap) >= 25 and self._has_active_ohlc(post_gap, 6):
                        candles = post_gap
                    elif len(pre_gap) >= 25 and len(post_gap) <= 4:
                        # Drop isolated post-close 0-volume settlement stub so last real session candle is clean
                        candles = pre_gap
                has_big_gap = any(
                    (candles[i].ts - candles[i - 1].ts) > step * 10
                    for i in range(1, len(candles))
                )
                if len(candles) < 53 or candles[-1].ts < cur_bucket - step or has_big_gap:
                    try:
                        paxg = await self._fetch_gold_ohlc(timeframe)
                        if paxg and self._has_active_ohlc(paxg, 8):
                            if has_big_gap:
                                # Keep continuous recent PAXG-USD bars aligned to latest GC=F close to eliminate multi-hour holes & flat lines
                                seam_offset = round(candles[-1].close - paxg[-1].close, 3)
                                candles = [
                                    Candle(
                                        ts=b.ts,
                                        open=round(b.open + seam_offset, 3),
                                        high=round(b.high + seam_offset, 3),
                                        low=round(b.low + seam_offset, 3),
                                        close=round(b.close + seam_offset, 3),
                                        volume=b.volume,
                                    )
                                    for b in paxg[-250:]
                                ]
                            else:
                                def _shift_bars(src: list[Candle], offset: float) -> list[Candle]:
                                    return [
                                        Candle(
                                            ts=b.ts,
                                            open=round(b.open + offset, 3),
                                            high=round(b.high + offset, 3),
                                            low=round(b.low + offset, 3),
                                            close=round(b.close + offset, 3),
                                            volume=b.volume,
                                        )
                                        for b in src
                                    ]

                                lead_anchor = next((b for b in reversed(paxg) if b.ts <= candles[0].ts), paxg[0])
                                lead_offset = round(candles[0].open - lead_anchor.close, 3)
                                leading = _shift_bars([b for b in paxg if b.ts < candles[0].ts], lead_offset)
                                tail_anchor = next((b for b in reversed(paxg) if b.ts <= candles[-1].ts), paxg[0])
                                seam_offset = round(candles[-1].close - tail_anchor.close, 3)
                                trailing = (
                                    _shift_bars([b for b in paxg if b.ts > candles[-1].ts], seam_offset)
                                    if candles[-1].ts < cur_bucket - step
                                    else []
                                )
                                if leading or trailing:
                                    candles = (leading + candles + trailing)[-250:]
                    except Exception:
                        pass
            elif candles and len(candles) < 53 and ckey in self._last_good_candles and len(self._last_good_candles[ckey]) >= 53:
                candles = list(self._last_good_candles[ckey])

            if yahoo_symbol == "GC=F" and timeframe == "1m" and candles and len(candles) >= 2:
                smoothed = [candles[0]]
                for b in candles[1:]:
                    prev_b = smoothed[-1]
                    if (b.ts - prev_b.ts) > step * 4 and abs(b.close - b.open) > max(3.0, b.close * 0.0008):
                        c_px = round(b.close, 3)
                        smoothed.append(Candle(ts=b.ts, open=c_px, high=c_px, low=c_px, close=c_px, volume=b.volume))
                        continue
                    smoothed.append(b)
                candles = smoothed

            entry = _SWISSQUOTE_PAIR_MAP.get(yahoo_symbol)
            prec = entry[1] if entry else 3
            candles = self._sanitize_outlier_candles(candles, prec=prec)
            self._last_good_candles[ckey] = candles
            if yahoo_symbol in _SWISSQUOTE_PAIR_MAP:
                spot_mid = await self._fetch_swissquote_mid(yahoo_symbol)
                if spot_mid:
                    candles = self._overlay_live_spot(candles, yahoo_symbol, timeframe, spot_mid)
            self._cache[ckey] = (time.time(), candles)
            return candles

    async def fetch_live_tick(self, yahoo_symbol: str, timeframe: str = "1m") -> Candle | None:
        """Fetch only the latest live forming candle quickly (0.9s cache) for real-time chart updates."""
        ckey = (yahoo_symbol, timeframe)
        step = _TIMEFRAME_SECONDS.get(timeframe, 300)
        is_24x7 = bool(
            self._coinbase_pair(yahoo_symbol)
            or self._binance_pair(yahoo_symbol)
            or yahoo_symbol in _SWISSQUOTE_PAIR_MAP
            or yahoo_symbol in _KRAKEN_FX_MAP
            or yahoo_symbol == "GC=F"
        )
        now = time.time()
        cur_bucket = int(now) - (int(now) % step)
        cached = self._live_cache.get(ckey)
        if cached and (now - cached[0]) < 0.9 and (not is_24x7 or cached[1].ts >= cur_bucket):
            return cached[1]

        if self._coinbase_pair(yahoo_symbol):
            bar = await self._fetch_coinbase_tick(yahoo_symbol, timeframe)
            if bar is not None:
                self._spot_bars[ckey] = bar
                self._live_cache[ckey] = (time.time(), bar)
                return bar

        pair = self._binance_pair(yahoo_symbol)
        if pair:
            url = f"https://data-api.binance.vision/api/v3/klines?symbol={pair}&interval={timeframe}&limit=2"
            try:
                resp = await self._http.get(url)
                if resp.status_code < 400:
                    rows = resp.json()
                    if rows:
                        r = rows[-1]
                        bar = Candle(
                            ts=int(r[0]) // 1000,
                            open=float(r[1]),
                            high=float(r[2]),
                            low=float(r[3]),
                            close=float(r[4]),
                            volume=float(r[5]),
                        )
                        self._spot_bars[ckey] = bar
                        self._live_cache[ckey] = (time.time(), bar)
                        return bar
            except Exception:
                pass

        if yahoo_symbol in _SWISSQUOTE_PAIR_MAP:
            spot_mid = await self._fetch_swissquote_mid(yahoo_symbol)
            if spot_mid:
                step = _TIMEFRAME_SECONDS.get(timeframe, 300)
                now_ts = int(time.time())
                cur_bucket = now_ts - (now_ts % step)
                prev_spot = self._spot_bars.get(ckey)
                fallback_open: float | None = None
                scan_cached = self._cache.get(ckey)
                scan_bars = scan_cached[1] if scan_cached else self._last_good_candles.get(ckey)
                if scan_bars:
                    last_scan = scan_bars[-1]
                    if last_scan.ts == cur_bucket and (prev_spot is None or prev_spot.ts != cur_bucket):
                        prev_spot = last_scan
                    elif last_scan.ts < cur_bucket:
                        fallback_open = last_scan.close
                bar = self._merge_spot_tick(prev_spot, fallback_open, spot_mid, timeframe, now_ts=now_ts)
                if prev_spot is not None and prev_spot.ts < bar.ts:
                    hist = self._spot_history.setdefault(ckey, {})
                    hist[prev_spot.ts] = prev_spot
                    if len(hist) > 320:
                        for old_ts in sorted(hist)[:-300]:
                            hist.pop(old_ts, None)
                self._spot_bars[ckey] = bar
                self._live_cache[ckey] = (time.time(), bar)
                return bar
            # Never pollute Spot Gold/FX _spot_bars with unshifted raw COMEX futures ticks
            return self._spot_bars.get(ckey)

        try:
            # Lightweight 1m 1-day pull updates regularMarketPrice & active candle across 1m/5m/15m/1h without downloading 1mo
            bars_1m = await self._fetch_yahoo_chart(yahoo_symbol, "1m", rng_override="1d")
            if bars_1m:
                tick_bar = bars_1m[-1]
                step = _TIMEFRAME_SECONDS.get(timeframe, 300)
                cur_bucket = tick_bar.ts - (tick_bar.ts % step)
                prev_spot = self._spot_bars.get(ckey)
                fallback_open = None
                scan_cached = self._cache.get(ckey)
                scan_bars = scan_cached[1] if scan_cached else self._last_good_candles.get(ckey)
                if scan_bars:
                    last_scan = scan_bars[-1]
                    if last_scan.ts == cur_bucket and (prev_spot is None or prev_spot.ts != cur_bucket):
                        prev_spot = last_scan
                    elif last_scan.ts < cur_bucket:
                        fallback_open = last_scan.close
                if prev_spot is not None and prev_spot.ts == cur_bucket:
                    bar = Candle(
                        ts=cur_bucket,
                        open=prev_spot.open,
                        high=max(prev_spot.high, tick_bar.high, tick_bar.close),
                        low=min(prev_spot.low, tick_bar.low, tick_bar.close),
                        close=tick_bar.close,
                        volume=max(prev_spot.volume, tick_bar.volume),
                    )
                else:
                    open_px = fallback_open if fallback_open is not None else tick_bar.open
                    bar = Candle(
                        ts=cur_bucket,
                        open=open_px,
                        high=max(open_px, tick_bar.high, tick_bar.close),
                        low=min(open_px, tick_bar.low, tick_bar.close),
                        close=tick_bar.close,
                        volume=tick_bar.volume,
                    )
                self._spot_bars[ckey] = bar
                self._live_cache[ckey] = (time.time(), bar)
                return bar
        except Exception:
            pass
        return self._spot_bars.get(ckey)

    async def fetch_daily_history(self, yahoo_symbol: str) -> list[Candle]:
        """Fetch real daily bars (1d, ~45 days cached 300s) for authentic PDH/PWH/PMH/Open levels."""
        now = time.time()
        cached = self._daily_cache.get(yahoo_symbol)
        if cached and (now - cached[0]) < 300.0:
            return cached[1]
        bars: list[Candle] = []
        bpair = self._binance_pair(yahoo_symbol)
        if bpair:
            try:
                url = f"https://data-api.binance.vision/api/v3/klines?symbol={bpair}&interval=1d&limit=45"
                resp = await self._http.get(url, timeout=4.0)
                if resp.status_code == 200 and isinstance(resp.json(), list):
                    bars = [
                        Candle(
                            ts=int(int(r[0]) / 1000),
                            open=float(r[1]),
                            high=float(r[2]),
                            low=float(r[3]),
                            close=float(r[4]),
                            volume=float(r[5]),
                        )
                        for r in resp.json()
                    ]
            except Exception:
                bars = []
        if not bars:
            try:
                bars = await self._fetch_yahoo_chart(yahoo_symbol, "1d", rng_override="3mo")
            except Exception:
                bars = []
        if bars:
            entry = _SWISSQUOTE_PAIR_MAP.get(yahoo_symbol)
            if entry:
                bbo = self._bbo_cache.get(yahoo_symbol)
                if bbo and bbo[1].get("mid"):
                    bars = self._apply_basis(bars, float(bbo[1]["mid"]), prec=entry[1])
            self._daily_cache[yahoo_symbol] = (now, bars)
        return bars

    async def fetch_market_microstructure(self, yahoo_symbol: str, timeframe: str = "1m") -> dict[str, Any]:
        """Fetch real available microstructure, L2 depth, taker flow, derivatives, daily bars, and benchmark bars."""
        now = time.time()
        ckey = (yahoo_symbol, timeframe)
        cached = self._micro_cache.get(ckey)
        if cached and (now - cached[0]) < 12.0:
            return cached[1]

        out: dict[str, Any] = {
            "bbo": {"available": False, "reason": "No live BBO quote feed for this instrument"},
            "depth": {"available": False, "reason": "Order book depth not supplied by connected feed"},
            "taker_bars": self._taker_cache.get(ckey) or {},
            "agg_trades": {"available": False, "reason": "Tick/AggTrade stream only available on spot exchange feed"},
            "derivatives": {"available": False, "reason": "Futures OI/Funding only available for supported derivatives pairs"},
            "options": {"available": False, "reason": "Options chain / PCR / GEX feed not connected"},
            "liquidation": {"available": False, "reason": "Authenticated exchange liquidation stream not connected"},
            "daily_bars": [],
            "peer_symbol": "",
            "peer_candles": [],
        }

        bbo_cached = self._bbo_cache.get(yahoo_symbol)
        if bbo_cached and (now - bbo_cached[0]) < 60.0:
            out["bbo"] = dict(bbo_cached[1])

        bpair = self._binance_pair(yahoo_symbol)
        peer_sym = (
            "ETH-USD" if yahoo_symbol == "BTC-USD"
            else ("BTC-USD" if bpair else ("EURUSD=X" if yahoo_symbol == "GC=F" else ("GC=F" if yahoo_symbol in _SWISSQUOTE_PAIR_MAP else "^NSEI")))
        )
        out["peer_symbol"] = peer_sym

        async def _safe_daily() -> list[Candle]:
            return await self.fetch_daily_history(yahoo_symbol)

        async def _safe_peer() -> list[Candle]:
            pc = self._cache.get((peer_sym, timeframe))
            if pc and (now - pc[0]) < 120.0:
                return pc[1]
            if peer_sym != yahoo_symbol:
                try:
                    return await self.fetch_candles(peer_sym, timeframe=timeframe)
                except Exception:
                    return []
            return []

        async def _safe_binance_micro() -> None:
            if not bpair:
                return
            try:
                d_req = self._http.get(f"https://data-api.binance.vision/api/v3/depth?symbol={bpair}&limit=20", timeout=3.5)
                t_req = self._http.get(f"https://data-api.binance.vision/api/v3/aggTrades?symbol={bpair}&limit=160", timeout=3.5)
                p_req = self._http.get(f"https://fapi.binance.com/fapi/v1/premiumIndex?symbol={bpair}", timeout=3.5)
                oi_req = self._http.get(f"https://fapi.binance.com/futures/data/openInterestHist?symbol={bpair}&period=5m&limit=12", timeout=3.5)
                ls_req = self._http.get(f"https://fapi.binance.com/futures/data/globalLongShortAccountRatio?symbol={bpair}&period=5m&limit=1", timeout=3.5)
                k_req = None if out["taker_bars"] else self._http.get(f"https://data-api.binance.vision/api/v3/klines?symbol={bpair}&interval={timeframe}&limit=120", timeout=3.5)
                tasks = [d_req, t_req, p_req, oi_req, ls_req] + ([k_req] if k_req is not None else [])
                resps = await asyncio.gather(*tasks, return_exceptions=True)

                d_res = resps[0]
                if not isinstance(d_res, Exception) and d_res.status_code == 200:
                    dj = d_res.json()
                    bids = [(float(px), float(qty)) for px, qty in (dj.get("bids") or [])[:20] if float(qty) > 0]
                    asks = [(float(px), float(qty)) for px, qty in (dj.get("asks") or [])[:20] if float(qty) > 0]
                    if bids and asks:
                        best_bid, best_ask = bids[0][0], asks[0][0]
                        mid = (best_bid + best_ask) / 2.0
                        spread = round(best_ask - best_bid, 6)
                        bid_vol = sum(q for _, q in bids)
                        ask_vol = sum(q for _, q in asks)
                        tot_q = bid_vol + ask_vol
                        imb = round((bid_vol - ask_vol) / tot_q, 4) if tot_q > 0 else 0.0
                        top_bid_wall = max(bids, key=lambda x: x[1])
                        top_ask_wall = max(asks, key=lambda x: x[1])
                        out["bbo"] = {
                            "available": True,
                            "bid": best_bid,
                            "ask": best_ask,
                            "mid": mid,
                            "spread": spread,
                            "spread_pct": round((spread / mid) * 100.0, 5) if mid > 0 else 0.0,
                            "source": "binance_depth",
                        }
                        out["depth"] = {
                            "available": True,
                            "bid_depth_qty": round(bid_vol, 4),
                            "ask_depth_qty": round(ask_vol, 4),
                            "imbalance": imb,
                            "top_bid_wall": {"price": top_bid_wall[0], "qty": round(top_bid_wall[1], 4)},
                            "top_ask_wall": {"price": top_ask_wall[0], "qty": round(top_ask_wall[1], 4)},
                            "source": "binance_depth_20",
                        }

                t_res = resps[1]
                if not isinstance(t_res, Exception) and t_res.status_code == 200 and isinstance(t_res.json(), list):
                    trades = t_res.json()
                    if trades:
                        out["agg_trades"] = {
                            "available": True,
                            "trades": [
                                {
                                    "price": float(tr["p"]),
                                    "qty": float(tr["q"]),
                                    "ts": int(tr["T"] // 1000),
                                    "is_sell_aggressor": bool(tr.get("m", False)),
                                }
                                for tr in trades
                            ],
                            "source": "binance_aggTrades",
                        }

                p_res, oi_res, ls_res = resps[2], resps[3], resps[4]
                deriv_data: dict[str, Any] = {"available": False, "reason": "Binance Futures unavailable"}
                if not isinstance(p_res, Exception) and p_res.status_code == 200:
                    pj = p_res.json()
                    mark = float(pj.get("markPrice") or 0.0)
                    index_px = float(pj.get("indexPrice") or 0.0)
                    funding_pct = round(float(pj.get("lastFundingRate") or 0.0) * 100.0, 5)
                    basis_pct = round(((mark - index_px) / index_px) * 100.0, 5) if index_px > 0 and mark > 0 else 0.0
                    deriv_data = {
                        "available": True,
                        "source": "binance_futures",
                        "mark_price": mark,
                        "index_price": index_px,
                        "funding_rate_pct": funding_pct,
                        "futures_basis_pct": basis_pct,
                    }
                    if not isinstance(oi_res, Exception) and oi_res.status_code == 200 and isinstance(oi_res.json(), list) and oi_res.json():
                        oi_rows = oi_res.json()
                        cur_oi = float(oi_rows[-1].get("sumOpenInterest") or 0.0)
                        prev_oi = float(oi_rows[0].get("sumOpenInterest") or 0.0)
                        oi_chg = round(((cur_oi - prev_oi) / prev_oi) * 100.0, 3) if prev_oi > 0 else 0.0
                        deriv_data["open_interest"] = round(cur_oi, 2)
                        deriv_data["open_interest_usd"] = round(float(oi_rows[-1].get("sumOpenInterestValue") or cur_oi * mark), 2)
                        deriv_data["oi_change_pct"] = oi_chg
                    if not isinstance(ls_res, Exception) and ls_res.status_code == 200 and isinstance(ls_res.json(), list) and ls_res.json():
                        long_r = float(ls_res.json()[0].get("longAccount") or 0.5)
                        deriv_data["long_pct"] = round(long_r * 100.0, 1)
                        deriv_data["short_pct"] = round((1.0 - long_r) * 100.0, 1)
                    out["derivatives"] = deriv_data

                if k_req is not None and len(resps) > 5:
                    k_res = resps[5]
                    if not isinstance(k_res, Exception) and k_res.status_code == 200 and isinstance(k_res.json(), list):
                        self._taker_cache[ckey] = {
                            int(int(r[0]) / 1000): {
                                "total_vol": float(r[5]),
                                "quote_vol": float(r[7]) if len(r) > 7 else 0.0,
                                "trade_count": int(r[8]) if len(r) > 8 else 0,
                                "taker_buy_vol": float(r[9]) if len(r) > 9 else 0.0,
                            }
                            for r in k_res.json()
                        }
                        out["taker_bars"] = self._taker_cache[ckey]
            except Exception:
                pass

        daily_res, peer_res, _ = await asyncio.gather(_safe_daily(), _safe_peer(), _safe_binance_micro(), return_exceptions=True)
        out["daily_bars"] = daily_res if isinstance(daily_res, list) else []
        out["peer_candles"] = peer_res if isinstance(peer_res, list) else []
        self._micro_cache[ckey] = (now, out)
        return out
