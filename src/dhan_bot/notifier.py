"""Async Telegram alert notifier for new signals, reversals, and SL/Target hits."""

import logging

import httpx

from dhan_bot.config import Settings

logger = logging.getLogger("dhan_bot.notifier")


class TelegramNotifier:
    """Sends formatted trading alerts to a configured Telegram chat."""

    def __init__(self, settings: Settings, http: httpx.AsyncClient | None = None) -> None:
        self.settings = settings
        self._owns_http = http is None
        self._http = http or httpx.AsyncClient(timeout=10.0)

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
        """Send a plain/HTML message to Telegram. Returns True if sent."""
        if not self.is_configured:
            return False

        token = self.settings.telegram_bot_token.strip()
        chat_id = self.settings.telegram_chat_id.strip()
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        try:
            resp = await self._http.post(
                url,
                json={
                    "chat_id": chat_id,
                    "text": text,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                },
            )
            if resp.status_code >= 400:
                logger.warning("Telegram send failed (%s): %s", resp.status_code, resp.text)
                return False
            return True
        except Exception as exc:
            logger.warning("Telegram request error: %s", exc)
            return False
