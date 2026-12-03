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
    "1m": "1d",
    "5m": "5d",
    "15m": "5d",
    "1h": "1mo",
}

_TIMEFRAME_SECONDS = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "1h": 3600,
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
        self._sem = asyncio.Semaphore(4)
        self._cache: dict[tuple[str, str], tuple[float, list[Candle]]] = {}
        self._live_cache: dict[tuple[str, str], tuple[float, Candle]] = {}
        self._spot_gold_cache: tuple[float, float] | None = None

    async def _fetch_spot_gold_mid(self) -> float | None:
        """Fetch live institutional Spot Gold (XAU/USD) mid price to remove COMEX futures basis."""
        now = time.time()
        if self._spot_gold_cache and (now - self._spot_gold_cache[0]) < 1.0:
            return self._spot_gold_cache[1]
        try:
            resp = await self._http.get(
                "https://forex-data-feed.swissquote.com/public-quotes/bboquotes/instrument/XAU/USD",
                timeout=3.0,
            )
            if resp.status_code != 200:
                return self._spot_gold_cache[1] if self._spot_gold_cache else None
            payload = resp.json()
            if not isinstance(payload, list) or not payload:
                return self._spot_gold_cache[1] if self._spot_gold_cache else None
            profiles = payload[0].get("spreadProfilePrices") or []
            chosen = next((p for p in profiles if p.get("spreadProfile") == "standard"), None) or (profiles[0] if profiles else None)
            if not chosen:
                return self._spot_gold_cache[1] if self._spot_gold_cache else None
            bid = float(chosen.get("bid") or 0.0)
            ask = float(chosen.get("ask") or 0.0)
            if bid > 0 and ask > 0:
                mid = round((bid + ask) / 2.0, 2)
                self._spot_gold_cache = (time.time(), mid)
                return mid
        except Exception:
            pass
        return self._spot_gold_cache[1] if self._spot_gold_cache else None

    @staticmethod
    def _apply_basis(candles: list[Candle], spot_mid: float) -> list[Candle]:
        if not candles or spot_mid <= 0:
            return candles
        last_close = candles[-1].close
        if last_close <= 0 or abs(spot_mid - last_close) >= last_close * 0.05:
            return candles
        basis = round(spot_mid - last_close, 2)
        if abs(basis) < 0.05:
            return candles
        shifted = [
            Candle(
                ts=c.ts,
                open=round(c.open + basis, 2),
                high=round(c.high + basis, 2),
                low=round(c.low + basis, 2),
                close=round(c.close + basis, 2),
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

    async def _fetch_binance_crypto(self, yahoo_symbol: str, timeframe: str) -> list[Candle]:
        pair = self._binance_pair(yahoo_symbol) or f"{yahoo_symbol.split('-', 1)[0].upper()}USDT"
        url = f"https://data-api.binance.vision/api/v3/klines?symbol={pair}&interval={timeframe}&limit=150"
        resp = await self._http.get(url)
        if resp.status_code >= 400:
            raise DhanAPIError(f"Binance data feed error ({resp.status_code}) for {pair}")
        rows = resp.json()
        if not isinstance(rows, list) or not rows:
            raise DhanAPIError(f"Empty Binance klines for {pair}")
        return [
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

    async def _fetch_yahoo_chart(self, yahoo_symbol: str, timeframe: str) -> list[Candle]:
        rng = _YAHOO_RANGE_MAP.get(timeframe, "5d")
        last_err: Exception | None = None
        for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
            url = f"https://{host}/v8/finance/chart/{yahoo_symbol}?interval={timeframe}&range={rng}"
            try:
                resp = await self._http.get(url)
                if resp.status_code >= 400:
                    last_err = DhanAPIError(f"Yahoo feed error ({resp.status_code}) for {yahoo_symbol}")
                    continue
                payload = resp.json()
                result_list = payload.get("chart", {}).get("result") or []
                if not result_list:
                    last_err = DhanAPIError(f"No candle data returned for {yahoo_symbol}")
                    continue

                chart = result_list[0]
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
                if candles:
                    return self._bucket_candles(candles, timeframe)
            except Exception as exc:
                last_err = exc
        if last_err:
            raise DhanAPIError(str(last_err))
        raise DhanAPIError(f"Failed to fetch candles for {yahoo_symbol}")

    async def fetch_candles(self, yahoo_symbol: str, timeframe: str = "5m") -> list[Candle]:
        ckey = (yahoo_symbol, timeframe)
        now = time.time()
        cached = self._cache.get(ckey)
        if cached and (now - cached[0]) < 1.8:
            return cached[1]

        async with self._sem:
            cached = self._cache.get(ckey)
            if cached and (time.time() - cached[0]) < 1.8:
                return cached[1]

            if self._binance_pair(yahoo_symbol):
                try:
                    candles = await self._fetch_binance_crypto(yahoo_symbol, timeframe)
                    self._cache[ckey] = (time.time(), candles)
                    return candles
                except Exception:
                    pass

            candles = await self._fetch_yahoo_chart(yahoo_symbol, timeframe)
            if yahoo_symbol == "GC=F":
                spot_mid = await self._fetch_spot_gold_mid()
                if spot_mid:
                    candles = self._apply_basis(candles, spot_mid)
            self._cache[ckey] = (time.time(), candles)
            return candles

    async def fetch_live_tick(self, yahoo_symbol: str, timeframe: str = "1m") -> Candle | None:
        """Fetch only the latest live forming candle quickly (1.2s cache) for real-time chart updates."""
        ckey = (yahoo_symbol, timeframe)
        now = time.time()
        cached = self._live_cache.get(ckey)
        if cached and (now - cached[0]) < 1.2:
            return cached[1]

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
                        self._live_cache[ckey] = (time.time(), bar)
                        return bar
            except Exception:
                pass

        try:
            candles = await self._fetch_yahoo_chart(yahoo_symbol, timeframe)
            if candles:
                if yahoo_symbol == "GC=F":
                    spot_mid = await self._fetch_spot_gold_mid()
                    if spot_mid:
                        candles = self._apply_basis(candles, spot_mid)
                self._live_cache[ckey] = (time.time(), candles[-1])
                return candles[-1]
        except Exception:
            pass
        return None
