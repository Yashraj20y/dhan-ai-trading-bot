"""Configuration and safety settings for the Dhan Market Scanner Dashboard."""

from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from `.env` and environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    dhan_client_id: str = ""
    dhan_access_token: str = ""

    trading_mode: Literal["paper", "live"] = "paper"
    allow_live_trading: bool = False

    server_host: str = "0.0.0.0"
    server_port: int = Field(default=8080, ge=1, le=65535)
    dashboard_pin: str = ""
    qp_access_key: str = ""
    auth_email: str = ""
    google_client_id: str = ""
    google_client_secret: str = ""
    google_redirect_uri: str = ""
    allowed_google_emails: str = ""
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    telegram_verify_bot_token: str = ""
    telegram_verify_chat_id: str = ""
    enable_background_scanner: bool = True
    on_demand_scan_only: bool = False
    background_scan_sec: int = Field(default=20, ge=10)
    scan_timeframe: Literal["1m", "5m", "15m", "1h"] = "1m"
    default_qty: int = Field(default=1, ge=1)
    paper_capital_inr: float = Field(default=100_000.0, gt=0.0)
    data_dir: Path = Path("data")

    # Optional MetaTrader 5 (Windows local terminal) automated trading
    mt5_enabled: bool = False
    mt5_allow_live_trading: bool = False
    mt5_login: int = Field(default=0, ge=0)
    mt5_password: str = ""
    mt5_server: str = ""
    mt5_terminal_path: str = ""
    mt5_lot_size: float = Field(default=0.01, gt=0.0)
    mt5_max_risk_pct: float = Field(default=2.0, ge=0.0)
    mt5_symbols: str = "XAUUSD,BTC-USD,ETH-USD,SOL-USD"
    mt5_timeframe: Literal["1m", "5m", "15m", "1h"] = "5m"
    mt5_max_open_positions: int = Field(default=3, ge=1)
    mt5_magic_number: int = 202612
    mt5_order_mode: Literal["auto", "market"] = "auto"
    mt5_bridge_source_url: str = "https://dhan-ai-trading-bot.onrender.com"

    # Cloud/Mobile 24/7 Auto-Trading (runs directly from Render over HTTPS — no laptop needed)
    cloud_enabled: bool = False
    cloud_provider: Literal["metaapi", "oanda", "delta"] = "metaapi"
    cloud_allow_live_trading: bool = False
    cloud_lot_size: float = Field(default=0.01, gt=0.0)
    cloud_symbols: str = "XAUUSD,BTC-USD,ETH-USD,SOL-USD"
    cloud_timeframe: Literal["sync", "1m", "5m", "15m", "1h"] = "5m"
    cloud_max_open_positions: int = Field(default=3, ge=1)
    # MetaApi (MT5 Cloud -> visible live in MT5 Mobile App)
    metaapi_token: str = ""
    metaapi_account_id: str = ""
    metaapi_region: str = "new-york"
    # OANDA v20 (Free Practice Demo & Live Gold/FX REST API)
    oanda_api_token: str = ""
    oanda_account_id: str = ""
    oanda_env: Literal["practice", "live"] = "practice"
    # Delta Exchange India (Free Demo Testnet & Live FIU-Registered REST API)
    delta_api_key: str = ""
    delta_api_secret: str = ""
    delta_env: Literal["demo", "live"] = "demo"

    @model_validator(mode="after")
    def validate_live_safety(self) -> "Settings":
        """Block live Dhan order execution unless explicitly enabled with credentials."""
        if self.trading_mode == "live":
            if not self.allow_live_trading:
                raise ValueError(
                    "TRADING_MODE=live requires ALLOW_LIVE_TRADING=true."
                )
            if not self.has_dhan_credentials:
                raise ValueError(
                    "DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN are required for live trading."
                )
        return self

    @property
    def has_dhan_credentials(self) -> bool:
        return bool(self.dhan_client_id.strip() and self.dhan_access_token.strip())

    @property
    def paper_state_file(self) -> Path:
        return self.data_dir / "paper_state.json"

    @property
    def trades_log_file(self) -> Path:
        return self.data_dir / "trades.jsonl"
