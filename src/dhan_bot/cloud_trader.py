"""24/7 Cloud/Mobile Auto-Trading clients (MetaApi MT5 Cloud, OANDA v20 & Delta Exchange India)."""

import asyncio
import hashlib
import hmac
import json
import logging
import math
import re
import time
import uuid
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx

from dhan_bot.config import Settings
from dhan_bot.mt5_client import SYMBOL_CANDIDATES, parse_mt5_symbols
from dhan_bot.scanner import ScanSignal

logger = logging.getLogger("dhan_bot.cloud")

_OANDA_INSTRUMENT_MAP: dict[str, str] = {
    "XAUUSD": "XAU_USD",
    "EURUSD": "EUR_USD",
    "GBPUSD": "GBP_USD",
    "USDJPY": "USD_JPY",
}
_OANDA_REVERSE_MAP: dict[str, str] = {v: k for k, v in _OANDA_INSTRUMENT_MAP.items()}
_OANDA_PRECISION: dict[str, int] = {
    "XAU_USD": 2,
    "EUR_USD": 5,
    "GBP_USD": 5,
    "USD_JPY": 3,
}


METAAPI_PROVISIONING_BASE = "https://mt-provisioning-api-v1.agiliumtrade.agiliumtrade.ai"
DELTA_DEMO_BASE = "https://cdn-ind.testnet.deltaex.org"
DELTA_LIVE_BASE = "https://api.india.delta.exchange"

_DELTA_SYMBOL_MAP: dict[str, str] = {
    "XAUUSD": "PAXGUSD",
    "BTC-USD": "BTCUSD",
    "ETH-USD": "ETHUSD",
    "SOL-USD": "SOLUSD",
}
_DELTA_REVERSE_MAP: dict[str, str] = {v: k for k, v in _DELTA_SYMBOL_MAP.items()}
_DELTA_REVERSE_MAP["XAUTUSD"] = "XAUUSD"


def _delta_tick_precision(tick_size: float) -> int:
    if tick_size <= 0:
        return 2
    txt = f"{tick_size:.8f}".rstrip("0")
    return len(txt.split(".")[1]) if "." in txt else 0


def _delta_round_tick(price: float, tick_size: float) -> str:
    prec = _delta_tick_precision(tick_size)
    if tick_size > 0:
        stepped = round(round(price / tick_size) * tick_size, prec)
        return f"{stepped:.{prec}f}"
    return f"{price:.2f}"


class CloudTraderError(Exception):
    """Raised when Cloud MT5 (MetaApi) or OANDA configuration/execution fails."""


def _metaapi_err_text(resp: httpx.Response) -> str:
    try:
        data = resp.json()
        if isinstance(data, dict):
            msg = data.get("message") or data.get("details") or data.get("error")
            if msg:
                return str(msg)[:200]
    except Exception:
        pass
    return resp.text[:200]


def _extract_valid_account_id(created: Any) -> str:
    """Return MetaApi account UUID/ID only when payload is not an error or 202 Accepted wrapper."""
    if not isinstance(created, dict) or created.get("error"):
        return ""
    raw = created.get("_id") or created.get("id")
    if not isinstance(raw, str):
        return ""
    val = raw.strip()
    if not val or val.isdigit():
        return ""
    return val


def _parse_retry_after_seconds(resp: httpx.Response, body: Any = None, default: float = 62.0) -> int:
    """Parse MetaApi Retry-After header or recommendedRetryTime into bounded wait seconds."""
    if isinstance(body, dict):
        meta = body.get("metadata")
        rec = meta.get("recommendedRetryTime") if isinstance(meta, dict) else None
        if isinstance(rec, str) and rec.strip():
            try:
                target_dt = datetime.fromisoformat(rec.strip().replace("Z", "+00:00"))
                delta = (target_dt - datetime.now(timezone.utc)).total_seconds()
                return max(1, min(120, math.ceil(delta) + 1))
            except Exception:
                pass
    hdr = str(resp.headers.get("retry-after") or "").strip()
    if hdr:
        if hdr.isdigit():
            return max(1, min(120, int(hdr) + 1))
        try:
            target_dt = parsedate_to_datetime(hdr)
            if target_dt.tzinfo is None:
                target_dt = target_dt.replace(tzinfo=timezone.utc)
            delta = (target_dt - datetime.now(timezone.utc)).total_seconds()
            return max(1, min(120, math.ceil(delta) + 1))
        except Exception:
            pass
    return int(default)


def _metaapi_trade_rejection(resp: httpx.Response) -> str | None:
    """Return broker rejection details when MetaApi `/trade` fails or returns an error code."""
    if resp.status_code >= 400:
        return f"HTTP {resp.status_code}: {_metaapi_err_text(resp)}"
    try:
        data = resp.json()
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    scode = str(data.get("stringCode") or "").strip().upper()
    ncode = data.get("numericCode")
    ok_scodes = {"", "TRADE_RETCODE_DONE", "TRADE_RETCODE_PLACED", "TRADE_RETCODE_DONE_PARTIAL"}
    if scode and scode not in ok_scodes:
        msg = str(data.get("message") or scode)[:160]
        return f"{scode}: {msg}" if msg != scode else scode
    if isinstance(ncode, int) and ncode not in (0, 10008, 10009, 10010):
        return f"Code {ncode}: {str(data.get('message') or scode or 'rejected')[:160]}"
    return None


def _metaapi_match_symbol(bot_symbol: str, broker_symbols: list[str]) -> str | None:
    sym_u = bot_symbol.strip().upper()
    by_upper = {s.upper(): s for s in broker_symbols}
    for cand in SYMBOL_CANDIDATES.get(sym_u, (sym_u, sym_u.replace("-", ""))):
        if cand in broker_symbols:
            return cand
        if cand.upper() in by_upper:
            return by_upper[cand.upper()]
    prefixes = {
        "XAUUSD": ("XAUUSD", "GOLD"),
        "BTC-USD": ("BTCUSD", "XBTUSD", "BITCOIN"),
        "ETH-USD": ("ETHUSD", "ETHEREUM"),
        "SOL-USD": ("SOLUSD", "SOLANA"),
        "EURUSD": ("EURUSD",),
        "GBPUSD": ("GBPUSD",),
        "USDJPY": ("USDJPY",),
    }.get(sym_u, (sym_u.replace("-", ""),))
    for bs in broker_symbols:
        bu = bs.upper()
        if any(bu.startswith(p) for p in prefixes):
            return bs
    return None


def _metaapi_reverse_symbol(broker_sym: str) -> str:
    bu = broker_sym.strip().upper()
    for bot_sym, cands in SYMBOL_CANDIDATES.items():
        if any(bu == c.upper() or bu.startswith(c.upper()) for c in cands[:2]):
            return bot_sym
    if bu.startswith("XAU") or bu.startswith("GOLD"):
        return "XAUUSD"
    if bu.startswith("BTC") or bu.startswith("XBT"):
        return "BTC-USD"
    if bu.startswith("ETH"):
        return "ETH-USD"
    if bu.startswith("SOL"):
        return "SOL-USD"
    return broker_sym


class CloudTrader:
    """Executes automated trades over HTTPS from Render 24/7 so users trade straight from mobile."""

    def __init__(self, settings: Settings, http: httpx.AsyncClient | None = None) -> None:
        self.settings = settings
        self._owns_http = http is None
        self._http = http or httpx.AsyncClient(timeout=httpx.Timeout(65.0, connect=15.0))
        self._op_lock = asyncio.Lock()
        self._prov_lock = asyncio.Lock()
        self._executed_keys: set[tuple[str, str, str, float]] = set()
        self._symbol_map: dict[str, str] = {}
        self._metaapi_verified_ids: set[str] = set()
        self._metaapi_wait_deploy_ids: set[str] = set()
        self._metaapi_429_until: float = 0.0
        self._deploy_blocked_cache: dict[str, tuple[float, str]] = {}
        self._delta_products_cache: dict[str, tuple[float, dict[str, dict[str, Any]]]] = {}
        self.audit_file: Path = settings.data_dir / "cloud_trades.jsonl"
        self.last_error: str | None = None

    @staticmethod
    def _clean_token(raw: str) -> str:
        tok = "".join((raw or "").split())
        if tok.lower().startswith("bearer"):
            tok = tok[6:]
        return tok.strip()

    async def _req(self, method: str, url: str, action_label: str, **kwargs: Any) -> httpx.Response:
        max_tries = 2 if method.upper() == "GET" else 1
        for idx in range(max_tries):
            try:
                return await self._http.request(method, url, **kwargs)
            except (httpx.TimeoutException, httpx.ConnectError) as exc:
                if idx + 1 < max_tries:
                    await asyncio.sleep(0.3)
                    continue
                if isinstance(exc, httpx.TimeoutException):
                    raise CloudTraderError(f"{action_label} timed out — MetaApi server was slow. Try Save & Connect again.") from exc
                msg = str(exc).strip() or type(exc).__name__
                raise CloudTraderError(f"{action_label} network error ({msg})") from exc
            except httpx.HTTPError as exc:
                msg = str(exc).strip() or type(exc).__name__
                raise CloudTraderError(f"{action_label} network error ({msg})") from exc
        raise CloudTraderError(f"{action_label} failed unexpectedly.")

    @staticmethod
    def _raise_if_deploy_blocked(resp: httpx.Response, action_label: str) -> None:
        if resp.status_code < 400:
            return
        err_txt = _metaapi_err_text(resp)
        low = err_txt.lower()
        if resp.status_code == 403 or "top up" in low or "forbiddenerror" in low:
            raise CloudTraderError(
                f"MetaApi account blocked (403): {err_txt} Open app.metaapi.cloud -> Billing to add credit/plan before deploying."
            )
        if resp.status_code != 404:
            raise CloudTraderError(f"{action_label} failed ({resp.status_code}): {err_txt}")

    def _clear_caches(self) -> None:
        self._metaapi_verified_ids.clear()
        self._metaapi_wait_deploy_ids.clear()
        self._metaapi_429_until = 0.0
        self._deploy_blocked_cache.clear()
        self.last_error = None

    @staticmethod
    def _safe_json(resp: httpx.Response, default: Any = None) -> Any:
        try:
            return resp.json()
        except Exception:
            return default

    async def close(self) -> None:
        if self._owns_http:
            await self._http.aclose()

    @property
    def is_configured(self) -> bool:
        if self.settings.cloud_provider == "oanda":
            return bool(self.settings.oanda_api_token.strip() and self.settings.oanda_account_id.strip())
        if self.settings.cloud_provider == "delta":
            return bool(self.settings.delta_api_key.strip() and self.settings.delta_api_secret.strip())
        return bool(self.settings.metaapi_token.strip() and self.settings.metaapi_account_id.strip())

    def _audit(self, event: str, payload: dict[str, Any]) -> None:
        self.audit_file.parent.mkdir(parents=True, exist_ok=True)
        entry = {"timestamp": datetime.now(timezone.utc).isoformat(), "event": event, **payload}
        with self.audit_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, default=str) + "\n")

    def _metaapi_base(self) -> str:
        region = (self.settings.metaapi_region or "new-york").strip().lower()
        return f"https://mt-client-api-v1.{region}.agiliumtrade.ai/users/current/accounts/{self.settings.metaapi_account_id.strip()}"

    def _metaapi_headers(self) -> dict[str, str]:
        return {
            "auth-token": self._clean_token(self.settings.metaapi_token),
            "Accept": "application/json",
            "Content-Type": "application/json",
        }

    def _oanda_base(self) -> str:
        host = "api-fxtrade.oanda.com" if self.settings.oanda_env == "live" else "api-fxpractice.oanda.com"
        return f"https://{host}/v3/accounts/{self.settings.oanda_account_id.strip()}"

    def _oanda_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.settings.oanda_api_token.strip()}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }

    async def verify_connection(self) -> dict[str, Any]:
        """Verify MetaApi MT5 Cloud, OANDA v20, or Delta Exchange India credentials."""
        if not self.is_configured:
            raise CloudTraderError(
                "Cloud credentials missing. Enter MetaApi Token + Account ID (or MT5 Login/Password/Server), OANDA, or Delta API credentials."
            )
        async with self._op_lock:
            if self.settings.cloud_provider == "oanda":
                return await self._verify_oanda()
            if self.settings.cloud_provider == "delta":
                return await self._verify_delta()
            return await self._verify_metaapi()

    @staticmethod
    def _match_account(
        listed: Any,
        login_clean: str,
        server_name: str | None = None,
    ) -> dict[str, Any] | None:
        if not isinstance(listed, list):
            return None
        srv_low = server_name.lower() if server_name else None
        for item in listed:
            if not isinstance(item, dict):
                continue
            if str(item.get("login") or "").strip() != login_clean:
                continue
            item_srv = str(item.get("server") or "").strip().lower()
            if srv_low is None or item_srv == srv_low:
                return item
        return None

    async def _lookup_account(
        self,
        headers: dict[str, str],
        login_clean: str,
        server_name: str | None = None,
        *,
        strict: bool = False,
    ) -> tuple[list[Any], dict[str, Any] | None]:
        list_resp = await self._req(
            "GET",
            f"{METAAPI_PROVISIONING_BASE}/users/current/accounts",
            "MetaApi account check",
            headers=headers,
            params={"query": login_clean},
        )
        if list_resp.status_code >= 400:
            if strict:
                raise CloudTraderError(f"MetaApi token check failed ({list_resp.status_code}): {_metaapi_err_text(list_resp)}")
            return [], None
        listed_json = self._safe_json(list_resp, [])
        listed = listed_json if isinstance(listed_json, list) else []
        return listed, self._match_account(listed, login_clean, server_name)

    async def _create_account_resilient(
        self,
        headers: dict[str, str],
        payload: dict[str, Any],
        login_clean: str,
        *,
        tx_id: str = "",
        wait_for_accepted: bool = True,
    ) -> tuple[httpx.Response | None, dict[str, Any] | None, dict[str, Any] | None]:
        active_tx_id = tx_id.strip() or uuid.uuid4().hex
        req_headers = {**headers, "transaction-id": active_tx_id}
        last_timeout: CloudTraderError | None = None
        accepted_retries = 0
        attempt = 0
        while attempt < 2:
            try:
                resp = await self._req(
                    "POST",
                    f"{METAAPI_PROVISIONING_BASE}/users/current/accounts",
                    "MetaApi MT5 auto-connect",
                    headers=req_headers,
                    json=payload,
                    timeout=65.0,
                )
                body_json = self._safe_json(resp, None)
                is_accepted = resp.status_code == 202 or (
                    isinstance(body_json, dict) and str(body_json.get("error") or "") == "AcceptedError"
                )
                if not is_accepted:
                    return resp, None, None
                retry_sec = _parse_retry_after_seconds(resp, body_json, default=62.0)
                if not wait_for_accepted or accepted_retries >= 2:
                    return resp, None, {"tx_id": active_tx_id, "retry_after_sec": retry_sec}
                accepted_retries += 1
                await asyncio.sleep(float(retry_sec))
                _, recovered = await self._lookup_account(headers, login_clean, str(payload.get("server") or ""))
                if not recovered:
                    _, recovered = await self._lookup_account(headers, login_clean, None)
                if _extract_valid_account_id(recovered):
                    return None, recovered, None
                attempt = 0
                continue
            except CloudTraderError as exc:
                if "timed out" not in str(exc).lower():
                    raise
                last_timeout = exc
                _, recovered = await self._lookup_account(headers, login_clean, str(payload.get("server") or ""))
                if not recovered:
                    _, recovered = await self._lookup_account(headers, login_clean, None)
                if _extract_valid_account_id(recovered):
                    return None, recovered, None
                attempt += 1
                if attempt == 1:
                    await asyncio.sleep(0.5)
        if last_timeout is not None:
            raise last_timeout
        return None, None, None

    def _pending_validation_result(
        self,
        login_clean: str,
        server_clean: str,
        pending_info: dict[str, Any],
    ) -> dict[str, Any]:
        wait_sec = int(pending_info["retry_after_sec"])
        msg = f"MT5 Login #{login_clean} ({server_clean}) queued on MetaApi — completing validation in ~{wait_sec}s..."
        self.last_error = msg
        return {
            "connected": False,
            "deploying": True,
            "validation_pending": True,
            "provisioned": False,
            "provider": "metaapi",
            "metaapi_account_id": "",
            "metaapi_tx_id": pending_info["tx_id"],
            "retry_after_sec": wait_sec,
            "mt5_login": login_clean,
            "mt5_server": server_clean,
            "message": msg,
        }

    async def provision_metaapi_account(
        self,
        login: str,
        password: str,
        server: str,
        region: str = "",
        *,
        transaction_id: str = "",
        wait_for_accepted: bool = True,
    ) -> dict[str, Any]:
        """Auto-link an MT5 Login ID + Password + Broker Server via MetaApi Provisioning API."""
        async with self._prov_lock:
            token = self._clean_token(self.settings.metaapi_token)
            self.settings.metaapi_token = token
            if not token:
                raise CloudTraderError(
                    "MetaApi Auth Token missing. Paste your 1-time token from app.metaapi.cloud/token (or set METAAPI_TOKEN on Render)."
                )
            login_clean = login.strip()
            server_clean = re.sub(r"(?i)metaquotex", "MetaQuotes", server.strip())
            if server_clean.lower() == "metaquotes-demo":
                server_clean = "MetaQuotes-Demo"
            elif server_clean.lower() == "metaquotes-data":
                server_clean = "MetaQuotes-Data"
            region_clean = region.strip().lower()
            if not login_clean or not password or not server_clean:
                raise CloudTraderError("Please enter MT5 Login ID, Password, and Broker Server name.")

            headers = {"auth-token": token, "Accept": "application/json", "Content-Type": "application/json"}
            listed, matched_acct = await self._lookup_account(headers, login_clean, server_clean, strict=True)

            account_id = _extract_valid_account_id(matched_acct)
            reused_existing = bool(account_id)
            if not account_id:
                payload: dict[str, Any] = {
                    "login": login_clean,
                    "password": password,
                    "server": server_clean,
                    "name": f"DhanBot MT5 {login_clean}",
                    "platform": "mt5",
                    "type": "cloud-g2",
                    "magic": 0,
                    "manualTrades": True,
                }
                if region_clean:
                    payload["region"] = region_clean
                create_resp, recovered_acct, pending_info = await self._create_account_resilient(
                    headers,
                    payload,
                    login_clean,
                    tx_id=transaction_id,
                    wait_for_accepted=wait_for_accepted,
                )
                if pending_info is not None:
                    return self._pending_validation_result(login_clean, server_clean, pending_info)
                if recovered_acct:
                    matched_acct = recovered_acct
                    account_id = _extract_valid_account_id(recovered_acct)
                if not account_id and create_resp is not None and create_resp.status_code >= 400:
                    err_txt = _metaapi_err_text(create_resp)
                    retried = False
                    m_sug = re.search(r"Suggested server names:\s*([^.\n]+)", err_txt, flags=re.IGNORECASE)
                    if m_sug:
                        suggested = m_sug.group(1).split(",")[0].strip()
                        if suggested and suggested.lower() != server_clean.lower():
                            server_clean = suggested
                            matched_sug = self._match_account(listed, login_clean, server_clean)
                            if matched_sug:
                                matched_acct = matched_sug
                                account_id = _extract_valid_account_id(matched_sug)
                                retried = bool(account_id)
                            if not account_id:
                                payload["server"] = server_clean
                                create_resp, recovered_acct, pending_info = await self._create_account_resilient(
                                    headers,
                                    payload,
                                    login_clean,
                                    wait_for_accepted=wait_for_accepted,
                                )
                                if pending_info is not None:
                                    return self._pending_validation_result(login_clean, server_clean, pending_info)
                                if recovered_acct:
                                    matched_acct = recovered_acct
                                    account_id = _extract_valid_account_id(recovered_acct)
                                retried = True
                    if not account_id and create_resp is not None and (not retried or create_resp.status_code >= 400) and ".dat file" in err_txt.lower():
                        prof_resp = await self._req(
                            "GET",
                            f"{METAAPI_PROVISIONING_BASE}/users/current/provisioning-profiles",
                            "MetaApi provisioning profiles",
                            headers=headers,
                        )
                        prof_list = self._safe_json(prof_resp, []) if prof_resp.status_code < 400 else []
                        if isinstance(prof_list, list):
                            prof = next(
                                (
                                    p
                                    for p in prof_list
                                    if str(p.get("name") or "").strip().lower() in (server_clean.lower(), server_clean.split("-", 1)[0].lower())
                                    and int(p.get("version") or 5) == 5
                                ),
                                None,
                            )
                            if prof and (prof.get("_id") or prof.get("id")):
                                payload["provisioningProfileId"] = str(prof.get("_id") or prof.get("id"))
                                create_resp, recovered_acct, pending_info = await self._create_account_resilient(
                                    headers,
                                    payload,
                                    login_clean,
                                    wait_for_accepted=wait_for_accepted,
                                )
                                if pending_info is not None:
                                    return self._pending_validation_result(login_clean, server_clean, pending_info)
                                if recovered_acct:
                                    matched_acct = recovered_acct
                                    account_id = _extract_valid_account_id(recovered_acct)
                    if not account_id and create_resp is not None and create_resp.status_code >= 400:
                        raise CloudTraderError(
                            f"MetaApi MT5 auto-connect failed ({create_resp.status_code}): {_metaapi_err_text(create_resp)}"
                        )
                if not account_id and create_resp is not None:
                    created = self._safe_json(create_resp, {})
                    account_id = _extract_valid_account_id(created)
                if not account_id:
                    _, recovered = await self._lookup_account(headers, login_clean, None)
                    if _extract_valid_account_id(recovered):
                        matched_acct = recovered
                        account_id = _extract_valid_account_id(recovered)
                if not account_id:
                    raise CloudTraderError("MetaApi accepted request but Account ID is not ready yet. Try again in 10 seconds.")

            detail_resp = await self._req(
                "GET",
                f"{METAAPI_PROVISIONING_BASE}/users/current/accounts/{account_id}",
                "MetaApi account details",
                headers=headers,
            )
            detail_json = self._safe_json(detail_resp, {}) if detail_resp.status_code < 400 else {}
            acct_obj: dict[str, Any] = detail_json if isinstance(detail_json, dict) and detail_json else (matched_acct or {})
            state = str(acct_obj.get("state") or "DEPLOYED").upper()
            conn_status = str(acct_obj.get("connectionStatus") or "DISCONNECTED").upper()
            resolved_region = str(acct_obj.get("region") or region_clean or self.settings.metaapi_region or "new-york").strip().lower()

            self.settings.metaapi_account_id = account_id
            self.settings.metaapi_region = resolved_region
            self._deploy_blocked_cache.pop(account_id, None)

            if reused_existing and (state != "DEPLOYED" or conn_status != "CONNECTED"):
                upd_resp = await self._req(
                    "PUT",
                    f"{METAAPI_PROVISIONING_BASE}/users/current/accounts/{account_id}",
                    "MetaApi password sync",
                    headers=headers,
                    json={"name": f"DhanBot MT5 {login_clean}", "password": password, "server": server_clean},
                )
                if upd_resp.status_code >= 400 and upd_resp.status_code != 404:
                    raise CloudTraderError(f"MetaApi account update failed ({upd_resp.status_code}): {_metaapi_err_text(upd_resp)}")
                action = "deploy" if state == "UNDEPLOYED" else "redeploy"
                redep_resp = await self._req(
                    "POST",
                    f"{METAAPI_PROVISIONING_BASE}/users/current/accounts/{account_id}/{action}",
                    f"MetaApi {action}",
                    headers=headers,
                )
                self._raise_if_deploy_blocked(redep_resp, f"MetaApi {action}")
                if redep_resp.status_code < 400:
                    state = "DEPLOYING"
                    conn_status = "CONNECTING"
            elif state not in ("DEPLOYED", "DEPLOYING"):
                dep_resp = await self._req(
                    "POST",
                    f"{METAAPI_PROVISIONING_BASE}/users/current/accounts/{account_id}/deploy",
                    "MetaApi deploy",
                    headers=headers,
                )
                self._raise_if_deploy_blocked(dep_resp, "MetaApi deploy")
                state = "DEPLOYING"

            if state != "DEPLOYED" or conn_status != "CONNECTED":
                self._metaapi_verified_ids.discard(account_id)
                self._metaapi_wait_deploy_ids.add(account_id)
                self.last_error = f"MetaApi provisioning state: {state} ({conn_status})"
                return {
                    "connected": False,
                    "deploying": True,
                    "provisioned": True,
                    "provider": "metaapi",
                    "metaapi_account_id": account_id,
                    "metaapi_region": resolved_region,
                    "mt5_server": server_clean,
                    "state": state,
                    "connection_status": conn_status,
                    "message": (
                        f"MT5 Login #{login_clean} ({server_clean}) linked! "
                        f"MetaApi cloud terminal is {state}/{conn_status} — auto-checking cleanly..."
                    ),
                }

            self._metaapi_wait_deploy_ids.discard(account_id)
            try:
                conn = await self._verify_metaapi(skip_prov_check=True)
                return {
                    **conn,
                    "provisioned": True,
                    "metaapi_account_id": account_id,
                    "metaapi_region": resolved_region,
                    "mt5_server": server_clean,
                    "state": state,
                    "connection_status": conn_status or "CONNECTED",
                }
            except CloudTraderError as exc:
                self._metaapi_verified_ids.discard(account_id)
                self._metaapi_wait_deploy_ids.add(account_id)
                self.last_error = str(exc) if "429" in str(exc) else f"MetaApi provisioning state: {state} ({conn_status})"
                return {
                    "connected": False,
                    "deploying": "429" not in str(exc),
                    "provisioned": True,
                    "provider": "metaapi",
                    "metaapi_account_id": account_id,
                    "metaapi_region": resolved_region,
                    "mt5_server": server_clean,
                    "state": state,
                    "connection_status": conn_status,
                    "last_error": self.last_error,
                    "message": (
                        str(exc)
                        if "429" in str(exc)
                        else f"MT5 Login #{login_clean} ({server_clean}) linked! Starting real broker terminal — auto-verifying..."
                    ),
                }

    async def _check_metaapi_account_ready(self, acct_id: str, headers: dict[str, str]) -> None:
        now = time.monotonic()
        if now < self._metaapi_429_until:
            rem = max(1, int(self._metaapi_429_until - now))
            raise CloudTraderError(
                f"MetaApi rate-limit cooldown ({rem}s remaining) — paused client calls cleanly so MetaApi unlocks."
            )
        if acct_id in self._metaapi_verified_ids and acct_id not in self._metaapi_wait_deploy_ids:
            return
        detail_resp = await self._req(
            "GET",
            f"{METAAPI_PROVISIONING_BASE}/users/current/accounts/{acct_id}",
            "MetaApi account readiness",
            headers=headers,
        )
        if detail_resp.status_code == 429:
            self._metaapi_429_until = time.monotonic() + 65.0
            raise CloudTraderError("MetaApi rate-limit cooldown (65s) — pausing automatically so MetaApi unlocks.")
        if detail_resp.status_code == 404:
            err_json = self._safe_json(detail_resp, None)
            if isinstance(err_json, dict) and err_json:
                self._metaapi_verified_ids.discard(acct_id)
                self._metaapi_wait_deploy_ids.discard(acct_id)
                self.settings.metaapi_account_id = ""
                raise CloudTraderError(
                    "MetaApi Account ID not found on server (deleted or wrong workspace). Re-enter MT5 Login & Server and click Save & Connect."
                )
            return
        if detail_resp.status_code >= 400:
            return
        acct_obj = self._safe_json(detail_resp, {})
        if not isinstance(acct_obj, dict) or not acct_obj:
            return
        region = str(acct_obj.get("region") or "").strip().lower()
        if region:
            self.settings.metaapi_region = region
        state = str(acct_obj.get("state") or "").upper()
        conn_status = str(acct_obj.get("connectionStatus") or "").upper()
        if state == "UNDEPLOYED":
            cached = self._deploy_blocked_cache.get(acct_id)
            if cached and now < cached[0]:
                raise CloudTraderError(cached[1])
            dep_resp = await self._req(
                "POST",
                f"{METAAPI_PROVISIONING_BASE}/users/current/accounts/{acct_id}/deploy",
                "MetaApi auto-deploy",
                headers=headers,
            )
            self._metaapi_verified_ids.discard(acct_id)
            if dep_resp.status_code >= 400:
                self._metaapi_wait_deploy_ids.discard(acct_id)
                try:
                    self._raise_if_deploy_blocked(dep_resp, "MetaApi auto-deploy")
                except CloudTraderError as exc:
                    if "(403)" in str(exc) or "top up" in str(exc).lower():
                        self._deploy_blocked_cache[acct_id] = (time.monotonic() + 60.0, str(exc))
                    raise
            self._deploy_blocked_cache.pop(acct_id, None)
            self._metaapi_wait_deploy_ids.add(acct_id)
            raise CloudTraderError("MetaApi account was UNDEPLOYED — auto-deploying terminal now (~20s).")
        if (state and state != "DEPLOYED") or (conn_status and conn_status != "CONNECTED"):
            self._metaapi_verified_ids.discard(acct_id)
            self._metaapi_wait_deploy_ids.add(acct_id)
            raise CloudTraderError(
                f"MetaApi terminal starting ({state or 'DEPLOYING'}/{conn_status or 'CONNECTING'}) — waiting cleanly without hitting broker API."
            )
        self._metaapi_wait_deploy_ids.discard(acct_id)

    async def _verify_metaapi(self, *, skip_prov_check: bool = False) -> dict[str, Any]:
        acct_id = self.settings.metaapi_account_id.strip()
        headers = self._metaapi_headers()
        if not skip_prov_check and acct_id:
            await self._check_metaapi_account_ready(acct_id, headers)
        elif time.monotonic() < self._metaapi_429_until:
            rem = max(1, int(self._metaapi_429_until - time.monotonic()))
            raise CloudTraderError(f"MetaApi rate-limit cooldown ({rem}s remaining) — paused client calls cleanly.")

        base = self._metaapi_base()
        acct_resp = await self._req("GET", f"{base}/account-information", "MetaApi account check", headers=headers)
        if acct_resp.status_code >= 400:
            err_msg = _metaapi_err_text(acct_resp)
            low_err = err_msg.lower()
            if acct_resp.status_code == 429:
                self._metaapi_verified_ids.discard(acct_id)
                self._metaapi_wait_deploy_ids.add(acct_id)
                self._metaapi_429_until = time.monotonic() + 65.0
            elif acct_resp.status_code in (404, 504) or "undeployed" in low_err or "unexisting" in low_err or "notfound" in low_err:
                self._metaapi_verified_ids.discard(acct_id)
                if acct_id:
                    self._metaapi_wait_deploy_ids.add(acct_id)
            raise CloudTraderError(f"MetaApi account error ({acct_resp.status_code}): {err_msg}")
        acct = self._safe_json(acct_resp)
        if not isinstance(acct, dict):
            raise CloudTraderError(f"MetaApi returned invalid account response ({acct_resp.status_code}).")
        trade_mode_raw = str(acct.get("type") or "ACCOUNT_TRADE_MODE_DEMO").upper()
        trade_mode = "real" if "REAL" in trade_mode_raw else "demo"
        if not bool(acct.get("tradeAllowed", True)):
            raise CloudTraderError("MetaApi connected, but trading is disabled on this MT5 account.")

        sym_resp = await self._req("GET", f"{base}/symbols", "MetaApi symbols lookup", headers=headers)
        sym_json = self._safe_json(sym_resp, []) if sym_resp.status_code < 400 else []
        broker_syms: list[str] = sym_json if isinstance(sym_json, list) else []
        requested = parse_mt5_symbols(self.settings.cloud_symbols)
        available: dict[str, str] = {}
        missing: list[str] = []
        self._symbol_map.clear()
        for bs in requested:
            matched = _metaapi_match_symbol(bs, broker_syms) if broker_syms else bs.replace("-", "")
            if matched:
                available[bs] = matched
                self._symbol_map[bs] = matched
            else:
                missing.append(bs)

        self._metaapi_verified_ids.add(acct_id)
        self._metaapi_wait_deploy_ids.discard(acct_id)
        self.last_error = None
        return {
            "connected": True,
            "provider": "metaapi",
            "trade_mode": trade_mode,
            "account_login": acct.get("login"),
            "broker": acct.get("broker"),
            "server": acct.get("server"),
            "balance": float(acct.get("balance") or 0.0),
            "equity": float(acct.get("equity") or 0.0),
            "currency": str(acct.get("currency") or "USD"),
            "available_symbols": available,
            "missing_symbols": missing,
        }

    async def _verify_oanda(self) -> dict[str, Any]:
        base = self._oanda_base()
        headers = self._oanda_headers()
        resp = await self._req("GET", f"{base}/summary", "OANDA verify", headers=headers)
        if resp.status_code >= 400:
            raise CloudTraderError(f"OANDA error ({resp.status_code}): {resp.text[:180]}")
        acct_json = self._safe_json(resp, {})
        acct = (acct_json.get("account") if isinstance(acct_json, dict) else None) or {}
        requested = parse_mt5_symbols(self.settings.cloud_symbols)
        available = {s: _OANDA_INSTRUMENT_MAP[s] for s in requested if s in _OANDA_INSTRUMENT_MAP}
        missing = [s for s in requested if s not in _OANDA_INSTRUMENT_MAP]
        self._symbol_map = dict(available)
        self.last_error = None
        return {
            "connected": True,
            "provider": "oanda",
            "trade_mode": "real" if self.settings.oanda_env == "live" else "demo",
            "account_login": acct.get("id"),
            "broker": "OANDA v20",
            "server": self.settings.oanda_env,
            "balance": float(acct.get("balance") or 0.0),
            "equity": float(acct.get("NAV") or acct.get("balance") or 0.0),
            "currency": str(acct.get("currency") or "USD"),
            "available_symbols": available,
            "missing_symbols": missing,
        }

    async def sync_signals(self, signals: list[ScanSignal]) -> list[dict[str, Any]]:
        """Auto-execute entries, trailing SL updates, and reversal exits over Cloud REST API."""
        if not self.settings.cloud_enabled or not self.is_configured:
            return []
        async with self._op_lock:
            if self.settings.cloud_provider == "oanda":
                return await self._sync_oanda(signals)
            if self.settings.cloud_provider == "delta":
                return await self._sync_delta(signals)
            return await self._sync_metaapi(signals)

    async def _sync_metaapi(self, signals: list[ScanSignal]) -> list[dict[str, Any]]:
        info = await self._verify_metaapi()
        if info["trade_mode"] == "real" and not self.settings.cloud_allow_live_trading:
            raise CloudTraderError("Cloud Real MT5 trading blocked unless CLOUD_ALLOW_LIVE_TRADING=true.")

        base = self._metaapi_base()
        headers = self._metaapi_headers()
        pos_resp = await self._http.get(f"{base}/positions", headers=headers)
        if pos_resp.status_code >= 400:
            raise CloudTraderError(f"MetaApi positions error ({pos_resp.status_code}): {pos_resp.text[:160]}")
        raw_positions = pos_resp.json() if isinstance(pos_resp.json(), list) else []

        raw_orders: list[dict[str, Any]] = []
        ord_resp = await self._http.get(f"{base}/orders", headers=headers)
        if ord_resp.status_code < 400 and isinstance(ord_resp.json(), list):
            raw_orders = ord_resp.json()

        allowed = set(parse_mt5_symbols(self.settings.cloud_symbols))
        sig_by_sym = {s.symbol.upper(): s for s in signals if s.symbol.upper() in allowed}
        events: list[dict[str, Any]] = []
        active_syms: set[str] = set()
        trade_errors: list[str] = []

        for ord_item in raw_orders:
            broker_sym = str(ord_item.get("symbol") or "")
            bot_sym = _metaapi_reverse_symbol(broker_sym)
            comment = str(ord_item.get("comment") or "")
            if not comment.startswith("dhan_"):
                continue
            ord_id = str(ord_item.get("id") or "")
            otype = str(ord_item.get("type") or "").upper()
            side = "BUY" if "BUY" in otype else "SELL"
            sig = sig_by_sym.get(bot_sym)
            if sig is not None and ord_id and sig.action in ("BUY", "SELL") and sig.action != side:
                cancel_res = await self._http.post(
                    f"{base}/trade",
                    headers=headers,
                    json={"actionType": "ORDER_CANCEL", "orderId": ord_id},
                )
                if cancel_res.status_code < 400:
                    continue
            active_syms.add(bot_sym)

        for pos in raw_positions:
            broker_sym = str(pos.get("symbol") or "")
            bot_sym = _metaapi_reverse_symbol(broker_sym)
            comment = str(pos.get("comment") or "")
            if not comment.startswith("dhan_"):
                continue
            active_syms.add(bot_sym)
            pos_id = str(pos.get("id") or "")
            ptype = str(pos.get("type") or "").upper()
            side = "BUY" if "BUY" in ptype else "SELL"
            sig = sig_by_sym.get(bot_sym)
            if sig is None or not pos_id:
                continue

            if sig.action in ("BUY", "SELL") and sig.action != side:
                close_res = await self._http.post(
                    f"{base}/trade",
                    headers=headers,
                    json={"actionType": "POSITION_CLOSE_ID", "positionId": pos_id, "slippage": 15},
                )
                if close_res.status_code < 400:
                    ev = {"action": "CLOSE", "provider": "metaapi", "symbol": broker_sym, "side": side, "position_id": pos_id}
                    self._audit("cloud_closed", ev)
                    events.append(ev)
                    active_syms.discard(bot_sym)
                else:
                    trade_errors.append(f"{broker_sym} close rejected ({_metaapi_err_text(close_res)})")
                continue

            if sig.action == side and sig.stop_loss is not None:
                cur_sl = float(pos.get("stopLoss") or 0.0)
                cur_px = float(pos.get("currentPrice") or pos.get("openPrice") or 0.0)
                open_px = float(pos.get("openPrice") or 0.0)
                cur_tp = float(pos.get("takeProfit") or (sig.target_3 or 0.0))
                prec = 2 if "XAU" in broker_sym.upper() or "BTC" in broker_sym.upper() else (3 if "JPY" in broker_sym.upper() else 5)
                init_risk = abs(float(sig.entry_price or sig.price) - float(sig.stop_loss))
                gain = ((cur_px - open_px) if side == "BUY" else (open_px - cur_px)) if (cur_px > 0 and open_px > 0) else 0.0
                min_step = max((10.0 ** -prec) * 5, init_risk * 0.08)
                improved = (
                    gain >= max(init_risk * 0.85, 1e-9)
                    and (
                        (side == "BUY" and (cur_sl <= 0 or sig.stop_loss > cur_sl + min_step))
                        or (side == "SELL" and (cur_sl <= 0 or sig.stop_loss < cur_sl - min_step))
                    )
                )
                if improved:
                    mod_payload: dict[str, Any] = {
                        "actionType": "POSITION_MODIFY",
                        "positionId": pos_id,
                        "stopLoss": round(float(sig.stop_loss), prec),
                    }
                    if cur_tp > 0:
                        mod_payload["takeProfit"] = round(float(cur_tp), prec)
                    mod_res = await self._http.post(f"{base}/trade", headers=headers, json=mod_payload)
                    if mod_res.status_code < 400:
                        ev = {"action": "TRAIL_SL", "provider": "metaapi", "symbol": broker_sym, "new_sl": sig.stop_loss}
                        self._audit("cloud_trailed", ev)
                        events.append(ev)

        open_count = len(active_syms)
        for bot_sym, sig in sig_by_sym.items():
            if sig.action not in ("BUY", "SELL") or sig.stop_loss is None or sig.target_3 is None:
                continue
            if open_count >= self.settings.cloud_max_open_positions or bot_sym in active_syms:
                continue
            broker_sym = self._symbol_map.get(bot_sym)
            if not broker_sym:
                continue
            entry_ref = float(sig.entry_price or sig.price)
            sig_key = (bot_sym, sig.timeframe, sig.action, round(entry_ref, 5))
            if sig_key in self._executed_keys:
                continue

            is_limit = sig.entry_price is not None and (
                (sig.action == "BUY" and sig.entry_price < sig.price)
                or (sig.action == "SELL" and sig.entry_price > sig.price)
            )
            payload: dict[str, Any] = {
                "actionType": (
                    ("ORDER_TYPE_BUY_LIMIT" if sig.action == "BUY" else "ORDER_TYPE_SELL_LIMIT")
                    if is_limit
                    else ("ORDER_TYPE_BUY" if sig.action == "BUY" else "ORDER_TYPE_SELL")
                ),
                "symbol": broker_sym,
                "volume": float(self.settings.cloud_lot_size),
                "stopLoss": round(float(sig.stop_loss), 5),
                "takeProfit": round(float(sig.target_3), 5),
                "comment": f"dhan_{sig.timeframe}_{sig.action}",
            }
            if is_limit:
                payload["openPrice"] = round(float(sig.entry_price), 5)
            trade_res = await self._http.post(f"{base}/trade", headers=headers, json=payload)
            rej = _metaapi_trade_rejection(trade_res)
            if rej is None:
                self._executed_keys.add(sig_key)
                open_count += 1
                ev = {
                    "action": f"{sig.action}_LIMIT" if is_limit else sig.action,
                    "provider": "metaapi",
                    "symbol": broker_sym,
                    "volume": self.settings.cloud_lot_size,
                    "price": entry_ref,
                    "sl": sig.stop_loss,
                    "tp": sig.target_3,
                }
                self._audit("cloud_order", ev)
                events.append(ev)
            else:
                err_txt = f"{broker_sym} {sig.action} failed ({rej})"
                logger.warning("MetaApi trade rejected: %s", err_txt)
                self._audit("cloud_order_rejected", {"symbol": broker_sym, "action": sig.action, "error": rej})
                trade_errors.append(err_txt)

        if trade_errors:
            combined = "; ".join(trade_errors[:3])
            self.last_error = combined
            if not events:
                raise CloudTraderError(combined)
        return events

    async def _sync_oanda(self, signals: list[ScanSignal]) -> list[dict[str, Any]]:
        if self.settings.oanda_env == "live" and not self.settings.cloud_allow_live_trading:
            raise CloudTraderError("OANDA Live trading blocked unless CLOUD_ALLOW_LIVE_TRADING=true.")
        base = self._oanda_base()
        headers = self._oanda_headers()
        tr_resp = await self._http.get(f"{base}/openTrades", headers=headers)
        if tr_resp.status_code >= 400:
            raise CloudTraderError(f"OANDA openTrades error ({tr_resp.status_code}): {tr_resp.text[:160]}")
        open_trades = tr_resp.json().get("trades") or []

        allowed = set(parse_mt5_symbols(self.settings.cloud_symbols))
        sig_by_sym = {s.symbol.upper(): s for s in signals if s.symbol.upper() in allowed}
        events: list[dict[str, Any]] = []
        active_syms: set[str] = set()

        for tr in open_trades:
            inst = str(tr.get("instrument") or "")
            bot_sym = _OANDA_REVERSE_MAP.get(inst, inst)
            trade_id = str(tr.get("id") or "")
            units = float(tr.get("currentUnits") or 0.0)
            side = "BUY" if units > 0 else "SELL"
            active_syms.add(bot_sym)
            sig = sig_by_sym.get(bot_sym)
            if sig is None or not trade_id:
                continue

            if sig.action in ("BUY", "SELL") and sig.action != side:
                c_res = await self._http.put(f"{base}/trades/{trade_id}/close", headers=headers, json={"units": "ALL"})
                if c_res.status_code < 400:
                    ev = {"action": "CLOSE", "provider": "oanda", "symbol": inst, "side": side, "trade_id": trade_id}
                    self._audit("cloud_closed", ev)
                    events.append(ev)
                    active_syms.discard(bot_sym)
                continue

            if sig.action == side and sig.stop_loss is not None:
                sl_obj = tr.get("stopLossOrder") or {}
                cur_sl = float(sl_obj.get("price") or 0.0)
                open_px = float(tr.get("price") or 0.0)
                cur_px = float(sig.price or 0.0)
                prec = _OANDA_PRECISION.get(inst, 2)
                init_risk = abs(float(sig.entry_price or sig.price) - float(sig.stop_loss))
                gain = ((cur_px - open_px) if side == "BUY" else (open_px - cur_px)) if (cur_px > 0 and open_px > 0) else 0.0
                min_step = max((10.0 ** -prec) * 5, init_risk * 0.08)
                improved = (
                    gain >= max(init_risk * 0.85, 1e-9)
                    and (
                        (side == "BUY" and (cur_sl <= 0 or sig.stop_loss > cur_sl + min_step))
                        or (side == "SELL" and (cur_sl <= 0 or sig.stop_loss < cur_sl - min_step))
                    )
                )
                if improved:
                    prec = _OANDA_PRECISION.get(inst, 2)
                    u_res = await self._http.put(
                        f"{base}/trades/{trade_id}/orders",
                        headers=headers,
                        json={"stopLoss": {"price": f"{sig.stop_loss:.{prec}f}", "timeInForce": "GTC"}},
                    )
                    if u_res.status_code < 400:
                        ev = {"action": "TRAIL_SL", "provider": "oanda", "symbol": inst, "new_sl": sig.stop_loss}
                        self._audit("cloud_trailed", ev)
                        events.append(ev)

        open_count = len(active_syms)
        # Convert lot size (0.01 standard lot -> 1 unit for Gold XAU_USD, 1000 units for FX)
        for bot_sym, sig in sig_by_sym.items():
            if sig.action not in ("BUY", "SELL") or sig.stop_loss is None or sig.target_3 is None:
                continue
            if open_count >= self.settings.cloud_max_open_positions or bot_sym in active_syms:
                continue
            inst = _OANDA_INSTRUMENT_MAP.get(bot_sym)
            if not inst:
                continue
            entry_ref = float(sig.entry_price or sig.price)
            sig_key = (bot_sym, sig.timeframe, sig.action, round(entry_ref, 5))
            if sig_key in self._executed_keys:
                continue

            prec = _OANDA_PRECISION.get(inst, 2)
            base_units = max(1, int(round(self.settings.cloud_lot_size * (100.0 if inst == "XAU_USD" else 100_000.0))))
            signed_units = str(base_units if sig.action == "BUY" else -base_units)
            is_limit = sig.entry_price is not None and (
                (sig.action == "BUY" and sig.entry_price < sig.price)
                or (sig.action == "SELL" and sig.entry_price > sig.price)
            )
            order_body: dict[str, Any] = {
                "type": "LIMIT" if is_limit else "MARKET",
                "instrument": inst,
                "units": signed_units,
                "timeInForce": "GTC" if is_limit else "FOK",
                "positionFill": "DEFAULT",
                "stopLossOnFill": {"price": f"{sig.stop_loss:.{prec}f}", "timeInForce": "GTC"},
                "takeProfitOnFill": {"price": f"{sig.target_3:.{prec}f}", "timeInForce": "GTC"},
            }
            if is_limit:
                order_body["price"] = f"{float(sig.entry_price):.{prec}f}"
            res = await self._http.post(f"{base}/orders", headers=headers, json={"order": order_body})
            if res.status_code < 400:
                self._executed_keys.add(sig_key)
                open_count += 1
                ev = {
                    "action": f"{sig.action}_LIMIT" if is_limit else sig.action,
                    "provider": "oanda",
                    "symbol": inst,
                    "units": signed_units,
                    "price": entry_ref,
                    "sl": sig.stop_loss,
                    "tp": sig.target_3,
                }
                self._audit("cloud_order", ev)
                events.append(ev)
        return events

    def _delta_base(self) -> str:
        return DELTA_LIVE_BASE if self.settings.delta_env == "live" else DELTA_DEMO_BASE

    async def _delta_req(
        self,
        method: str,
        path: str,
        action_label: str,
        *,
        params: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
        auth: bool = True,
    ) -> dict[str, Any]:
        base = self._delta_base()
        query_str = ("?" + urlencode(sorted(params.items()))) if params else ""
        body_str = json.dumps(body, separators=(",", ":")) if body is not None else ""
        headers: dict[str, str] = {"Accept": "application/json", "Content-Type": "application/json"}
        if auth:
            key = "".join((self.settings.delta_api_key or "").split())
            secret = "".join((self.settings.delta_api_secret or "").split())
            self.settings.delta_api_key = key
            self.settings.delta_api_secret = secret
            ts = str(int(time.time()))
            sig_payload = f"{method.upper()}{ts}{path}{query_str}{body_str}"
            sig = hmac.new(secret.encode("utf-8"), sig_payload.encode("utf-8"), hashlib.sha256).hexdigest()
            headers["api-key"] = key
            headers["timestamp"] = ts
            headers["signature"] = sig
        url = f"{base}{path}{query_str}"
        resp = await self._req(
            method,
            url,
            action_label,
            headers=headers,
            content=body_str.encode("utf-8") if body is not None else None,
        )
        data = self._safe_json(resp, {})
        if resp.status_code >= 400 or (isinstance(data, dict) and data.get("success") is False):
            err_obj = data.get("error") if isinstance(data, dict) else None
            if isinstance(err_obj, dict):
                err_code = str(err_obj.get("code") or "")
                err_msg = str(err_obj.get("message") or err_code or resp.text[:180])
                detail = f"{err_code}: {err_msg}" if err_code and err_code not in err_msg else err_msg
            else:
                detail = str(err_obj or _metaapi_err_text(resp))
            raise CloudTraderError(f"Delta {action_label} error ({resp.status_code}): {detail}")
        return data if isinstance(data, dict) else {}

    async def _load_delta_products(self, force: bool = False) -> dict[str, dict[str, Any]]:
        env = self.settings.delta_env
        now = time.monotonic()
        cached = self._delta_products_cache.get(env)
        if not force and cached and (now - cached[0]) < 300.0:
            return cached[1]
        data = await self._delta_req("GET", "/v2/products", "products lookup", auth=False)
        items = data.get("result") or []
        by_sym: dict[str, dict[str, Any]] = {}
        for prod in items:
            if not isinstance(prod, dict):
                continue
            sym = str(prod.get("symbol") or "").strip().upper()
            if not sym or str(prod.get("trading_status") or "operational").lower() != "operational":
                continue
            try:
                pid = int(prod["id"])
            except Exception:
                continue
            by_sym[sym] = {
                "id": pid,
                "symbol": sym,
                "tick_size": float(prod.get("tick_size") or 0.01),
                "contract_value": float(prod.get("contract_value") or 0.001),
            }
        self._delta_products_cache[env] = (now, by_sym)
        return by_sym

    async def _verify_delta(self) -> dict[str, Any]:
        wal = await self._delta_req("GET", "/v2/wallet/balances", "wallet verify")
        balances = wal.get("result") or []
        chosen: dict[str, Any] | None = None
        if isinstance(balances, list):
            for preferred in ("USD", "USDT", "INR"):
                chosen = next((b for b in balances if isinstance(b, dict) and str(b.get("asset_symbol") or "").upper() == preferred), None)
                if chosen is not None:
                    break
            if chosen is None and balances:
                chosen = next((b for b in balances if isinstance(b, dict)), None)
        balance = float((chosen or {}).get("available_balance") or (chosen or {}).get("balance") or 0.0)
        equity = float((chosen or {}).get("balance") or balance)
        currency = str((chosen or {}).get("asset_symbol") or "USD").upper()

        products = await self._load_delta_products()
        requested = parse_mt5_symbols(self.settings.cloud_symbols)
        available: dict[str, str] = {}
        missing: list[str] = []
        self._symbol_map.clear()
        for bs in requested:
            mapped = _DELTA_SYMBOL_MAP.get(bs)
            if mapped and mapped in products:
                available[bs] = mapped
                self._symbol_map[bs] = mapped
            elif bs == "XAUUSD" and "XAUTUSD" in products:
                available[bs] = "XAUTUSD"
                self._symbol_map[bs] = "XAUTUSD"
            else:
                missing.append(bs)

        self.last_error = None
        return {
            "connected": True,
            "provider": "delta",
            "trade_mode": "real" if self.settings.delta_env == "live" else "demo",
            "account_login": "Delta India Live" if self.settings.delta_env == "live" else "Delta Demo",
            "broker": "Delta Exchange India",
            "server": self._delta_base().replace("https://", ""),
            "balance": round(balance, 2),
            "equity": round(equity, 2),
            "currency": currency,
            "available_symbols": available,
            "missing_symbols": missing,
        }

    async def _sync_delta(self, signals: list[ScanSignal]) -> list[dict[str, Any]]:
        if self.settings.delta_env == "live" and not self.settings.cloud_allow_live_trading:
            raise CloudTraderError("Delta India Live trading blocked unless CLOUD_ALLOW_LIVE_TRADING=true.")
        products = await self._load_delta_products()
        if not self._symbol_map:
            for bs in parse_mt5_symbols(self.settings.cloud_symbols):
                mapped = _DELTA_SYMBOL_MAP.get(bs)
                if mapped and mapped in products:
                    self._symbol_map[bs] = mapped
                elif bs == "XAUUSD" and "XAUTUSD" in products:
                    self._symbol_map[bs] = "XAUTUSD"

        pos_data = await self._delta_req("GET", "/v2/positions/margined", "positions")
        raw_positions = pos_data.get("result") or []
        ord_data = await self._delta_req("GET", "/v2/orders", "orders", params={"states": "open,pending"})
        raw_orders = ord_data.get("result") or []

        allowed = set(parse_mt5_symbols(self.settings.cloud_symbols))
        sig_by_sym = {s.symbol.upper(): s for s in signals if s.symbol.upper() in allowed}
        events: list[dict[str, Any]] = []
        active_syms: set[str] = set()
        sl_orders_by_pid: dict[int, dict[str, Any]] = {}
        orders_by_pid: dict[int, list[dict[str, Any]]] = {}
        trade_errors: list[str] = []

        for ord_item in raw_orders:
            if not isinstance(ord_item, dict):
                continue
            pid = int(ord_item.get("product_id") or 0)
            orders_by_pid.setdefault(pid, []).append(ord_item)
            delta_sym = str(ord_item.get("product_symbol") or "")
            bot_sym = _DELTA_REVERSE_MAP.get(delta_sym, delta_sym)
            is_stop_sl = str(ord_item.get("stop_order_type") or "") == "stop_loss_order" or bool(ord_item.get("stop_price"))
            if is_stop_sl and ord_item.get("reduce_only"):
                sl_orders_by_pid[pid] = ord_item
                continue
            cid = str(ord_item.get("client_order_id") or "")
            if not cid.startswith("dhan_"):
                continue
            ord_side = "BUY" if str(ord_item.get("side") or "").lower() == "buy" else "SELL"
            sig = sig_by_sym.get(bot_sym)
            if sig is not None and sig.action in ("BUY", "SELL") and sig.action != ord_side:
                try:
                    await self._delta_req(
                        "DELETE",
                        "/v2/orders",
                        "cancel order",
                        body={"id": ord_item["id"], "product_id": pid},
                    )
                    continue
                except CloudTraderError as exc:
                    trade_errors.append(str(exc))
            active_syms.add(bot_sym)

        ticker_cache: dict[str, float] = {}

        async def _get_mark_px(dsym: str) -> float:
            if dsym in ticker_cache:
                return ticker_cache[dsym]
            try:
                tk = await self._delta_req("GET", f"/v2/tickers/{dsym}", f"{dsym} ticker", auth=False)
                res = tk.get("result") or {}
                px = float(res.get("mark_price") or res.get("close") or 0.0)
                ticker_cache[dsym] = px
                return px
            except CloudTraderError:
                ticker_cache[dsym] = 0.0
                return 0.0

        for pos in raw_positions:
            if not isinstance(pos, dict):
                continue
            size_val = int(float(pos.get("size") or 0))
            if size_val == 0:
                continue
            pid = int(pos.get("product_id") or 0)
            delta_sym = str(pos.get("product_symbol") or "")
            bot_sym = _DELTA_REVERSE_MAP.get(delta_sym, delta_sym)
            side = "BUY" if size_val > 0 else "SELL"
            active_syms.add(bot_sym)
            sig = sig_by_sym.get(bot_sym)
            if sig is None:
                continue

            if sig.action in ("BUY", "SELL") and sig.action != side:
                for o in orders_by_pid.get(pid, []):
                    try:
                        await self._delta_req(
                            "DELETE",
                            "/v2/orders",
                            "cancel bracket order",
                            body={"id": o["id"], "product_id": pid},
                        )
                    except CloudTraderError:
                        pass
                try:
                    close_side = "sell" if side == "BUY" else "buy"
                    await self._delta_req(
                        "POST",
                        "/v2/orders",
                        f"{delta_sym} close",
                        body={
                            "product_id": pid,
                            "product_symbol": delta_sym,
                            "size": abs(size_val),
                            "side": close_side,
                            "order_type": "market_order",
                            "reduce_only": True,
                            "client_order_id": f"dhan_cls_{pid}"[:32],
                        },
                    )
                    ev = {"action": "CLOSE", "provider": "delta", "symbol": delta_sym, "side": side, "product_id": pid}
                    self._audit("cloud_closed", ev)
                    events.append(ev)
                    active_syms.discard(bot_sym)
                except CloudTraderError as exc:
                    trade_errors.append(str(exc))
                continue

            if sig.action == side and sig.stop_loss is not None:
                prod_meta = products.get(delta_sym, {})
                tick = float(prod_meta.get("tick_size") or 0.01)
                sl_ord = sl_orders_by_pid.get(pid)
                cur_sl = float((sl_ord or {}).get("stop_price") or 0.0)
                new_sl_val = float(sig.stop_loss)
                mark_px = await _get_mark_px(delta_sym)
                entry_ref = float(sig.entry_price or sig.price)
                sl_dist = abs(entry_ref - new_sl_val)
                if mark_px > 0 and entry_ref > 0 and abs(mark_px - entry_ref) / entry_ref > 0.0005:
                    new_sl_val = (mark_px - sl_dist) if side == "BUY" else (mark_px + sl_dist)
                open_px = float(pos.get("entry_price") or 0.0)
                gain = ((mark_px - open_px) if side == "BUY" else (open_px - mark_px)) if (mark_px > 0 and open_px > 0) else 0.0
                min_step = max(tick * 5, sl_dist * 0.08)
                improved = (
                    gain >= max(sl_dist * 0.85, 1e-9)
                    and (
                        (side == "BUY" and (cur_sl <= 0 or new_sl_val > cur_sl + min_step))
                        or (side == "SELL" and (cur_sl <= 0 or new_sl_val < cur_sl - min_step))
                    )
                )
                if improved and sl_ord is not None:
                    sl_str = _delta_round_tick(new_sl_val, tick)
                    try:
                        await self._delta_req(
                            "PUT",
                            "/v2/orders",
                            f"{delta_sym} trail SL",
                            body={"id": sl_ord["id"], "product_id": pid, "stop_price": sl_str},
                        )
                        ev = {"action": "TRAIL_SL", "provider": "delta", "symbol": delta_sym, "new_sl": float(sl_str)}
                        self._audit("cloud_trailed", ev)
                        events.append(ev)
                    except CloudTraderError as exc:
                        trade_errors.append(str(exc))

        open_count = len(active_syms)
        contracts = max(1, int(round(self.settings.cloud_lot_size * 100.0)))
        for bot_sym, sig in sig_by_sym.items():
            if sig.action not in ("BUY", "SELL") or sig.stop_loss is None or sig.target_3 is None:
                continue
            if open_count >= self.settings.cloud_max_open_positions or bot_sym in active_syms:
                continue
            delta_sym = self._symbol_map.get(bot_sym)
            prod_meta = products.get(delta_sym or "")
            if not delta_sym or not prod_meta:
                continue
            entry_ref = float(sig.entry_price or sig.price)
            sig_key = (bot_sym, sig.timeframe, sig.action, round(entry_ref, 5))
            if sig_key in self._executed_keys:
                continue

            tick = float(prod_meta.get("tick_size") or 0.01)
            mark_px = await _get_mark_px(delta_sym)
            reanchored = mark_px > 0 and entry_ref > 0 and abs(mark_px - entry_ref) / entry_ref > 0.0005
            sl_val = float(sig.stop_loss)
            tp_val = float(sig.target_3)
            exec_entry = entry_ref
            if reanchored:
                sl_dist = abs(entry_ref - sl_val)
                tp_dist = abs(tp_val - entry_ref)
                sl_val = (mark_px - sl_dist) if sig.action == "BUY" else (mark_px + sl_dist)
                tp_val = (mark_px + tp_dist) if sig.action == "BUY" else (mark_px - tp_dist)
                exec_entry = mark_px

            is_limit = (not reanchored) and sig.entry_price is not None and (
                (sig.action == "BUY" and sig.entry_price < sig.price)
                or (sig.action == "SELL" and sig.entry_price > sig.price)
            )
            order_payload: dict[str, Any] = {
                "product_id": prod_meta["id"],
                "product_symbol": delta_sym,
                "size": contracts,
                "side": "buy" if sig.action == "BUY" else "sell",
                "order_type": "limit_order" if is_limit else "market_order",
                "stop_trigger_method": "mark_price",
                "bracket_stop_loss_price": _delta_round_tick(sl_val, tick),
                "bracket_take_profit_price": _delta_round_tick(tp_val, tick),
                "client_order_id": f"dhan_{delta_sym[:6]}_{int(time.time())}"[:32],
            }
            if is_limit:
                order_payload["limit_price"] = _delta_round_tick(float(sig.entry_price), tick)
                order_payload["time_in_force"] = "gtc"
            try:
                await self._delta_req("POST", "/v2/orders", f"{delta_sym} order", body=order_payload)
                self._executed_keys.add(sig_key)
                open_count += 1
                ev = {
                    "action": f"{sig.action}_LIMIT" if is_limit else sig.action,
                    "provider": "delta",
                    "symbol": delta_sym,
                    "contracts": contracts,
                    "price": round(exec_entry, _delta_tick_precision(tick)),
                    "sl": float(order_payload["bracket_stop_loss_price"]),
                    "tp": float(order_payload["bracket_take_profit_price"]),
                }
                self._audit("cloud_order", ev)
                events.append(ev)
            except CloudTraderError as exc:
                self._audit("cloud_order_rejected", {"symbol": delta_sym, "action": sig.action, "error": str(exc)})
                trade_errors.append(str(exc))

        if trade_errors:
            combined = "; ".join(trade_errors[:3])
            self.last_error = combined
            if not events:
                raise CloudTraderError(combined)
        return events
