"""DhanHQ v2 API client and public NSE intraday candle feed."""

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
    """Fetches public NSE intraday candles as a zero-key scanner feed."""

    def __init__(self, http: httpx.AsyncClient | None = None) -> None:
        self._owns_http = http is None
        self._http = http or httpx.AsyncClient(
            timeout=10.0,
            headers={"User-Agent": "Mozilla/5.0"},
        )

    async def close(self) -> None:
        if self._owns_http:
            await self._http.aclose()

    async def fetch_candles(self, yahoo_symbol: str, timeframe: str = "5m") -> list[Candle]:
        rng = _YAHOO_RANGE_MAP.get(timeframe, "5d")
        url = (
            f"https://query1.finance.yahoo.com/v8/finance/chart/{yahoo_symbol}"
            f"?interval={timeframe}&range={rng}"
        )
        resp = await self._http.get(url)
        if resp.status_code >= 400:
            raise DhanAPIError(f"Public NSE feed error ({resp.status_code}) for {yahoo_symbol}")

        payload = resp.json()
        result_list = payload.get("chart", {}).get("result") or []
        if not result_list:
            raise DhanAPIError(f"No candle data returned for {yahoo_symbol}")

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
        return candles
