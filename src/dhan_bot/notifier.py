"""Async Telegram alert notifier for new signals, reversals, and SL/Target hits."""

import asyncio
import logging
import re

import httpx

from dhan_bot.config import Settings

logger = logging.getLogger("dhan_bot.notifier")


class TelegramNotifier:
    """Sends formatted trading alerts to a configured Telegram chat."""

    def __init__(self, settings: Settings, http: httpx.AsyncClient | None = None) -> None:
        self.settings = settings
        self._owns_http = http is None
        self._http = http or httpx.AsyncClient(timeout=10.0)
        self.last_error: str | None = None

    async def close(self) -> None:
        if self._owns_http:
            await self._http.aclose()

    @property
    def is_configured(self) -> bool:
        return bool(
            self.settings.telegram_bot_token.strip()
            and self.settings.telegram_chat_id.strip()
        )

    async def send_message(self, text: str) -> bool:
        """Send a plain/HTML message to Telegram with retry on rate-limits/transient failures."""
        if not self.is_configured:
            return False

        token = self.settings.telegram_bot_token.strip()
        chat_id = self.settings.telegram_chat_id.strip()
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        payload = {
            "chat_id": chat_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
            "disable_notification": False,
        }
        for attempt in range(3):
            try:
                resp = await self._http.post(url, json=payload)
                if resp.status_code == 429 and attempt < 2:
                    retry_after = 1.0
                    try:
                        retry_after = float((resp.json().get("parameters") or {}).get("retry_after") or 1.0)
                    except Exception:
                        pass
                    await asyncio.sleep(min(max(retry_after, 0.25), 2.5))
                    continue
                if resp.status_code >= 500 and attempt < 2:
                    await asyncio.sleep(0.35)
                    continue
                if resp.status_code >= 400:
                    err_text = resp.text[:160]
                    if resp.status_code == 400 and "can't parse entities" in resp.text and "parse_mode" in payload and attempt < 2:
                        # Fallback to plain text if any dynamic text breaks Telegram HTML parsing
                        payload = {
                            "chat_id": chat_id,
                            "text": re.sub(r"<[^>]+>", "", text),
                            "disable_web_page_preview": True,
                        }
                        continue
                    self.last_error = f"HTTP {resp.status_code}: {err_text}"
                    logger.warning("Telegram send failed (%s): %s", resp.status_code, resp.text)
                    return False
                self.last_error = None
                return True
            except Exception as exc:
                self.last_error = str(exc)
                if attempt < 2:
                    await asyncio.sleep(0.35)
                    continue
                logger.warning("Telegram request error: %s", exc)
                return False
        return False
