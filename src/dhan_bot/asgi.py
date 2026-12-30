"""ASGI entrypoint for cloud hosts (Render, Railway, Fly.io, Vercel, Termux)."""

import os
from pathlib import Path

from dhan_bot.config import Settings
from dhan_bot.security_engine import ensure_owner_lock_or_raise
from dhan_bot.server import create_app

ensure_owner_lock_or_raise()

if os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV"):
    tmp_dir = Path("/tmp/dhan_bot_data")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    _cfg = Settings(
        data_dir=tmp_dir,
        paper_state_file=tmp_dir / "paper_state.json",
        trades_log_file=tmp_dir / "trades_log.csv",
        enable_background_scanner=False,
        on_demand_scan_only=True,
    )
    app = create_app(_cfg, env_path=tmp_dir / ".env")
else:
    app = create_app()
