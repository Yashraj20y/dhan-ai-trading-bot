"""CLI launcher that starts the Dhan scanner server and opens Chrome automatically."""

import argparse
import asyncio
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser

import uvicorn

from dhan_bot.config import Settings
from dhan_bot.mt5_bridge import run_mt5_bridge_loop
from dhan_bot.server import create_app


def _detect_lan_ip() -> str | None:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return None


def _open_in_chrome(url: str) -> None:
    """Open the dashboard URL in Google Chrome if installed, else default browser."""
    time.sleep(1.2)
    candidates = [
        shutil.which("chrome"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
    ]
    for path in candidates:
        if path and os.path.exists(path):
            subprocess.Popen([path, url])
            return
    webbrowser.open(url)


def _cmd_start(args: argparse.Namespace) -> int:
    settings = Settings()
    host = args.host or settings.server_host
    port = args.port or settings.server_port
    local_host = "127.0.0.1" if host == "0.0.0.0" else host
    url = f"http://{local_host}:{port}"

    lan_ip = _detect_lan_ip() if host == "0.0.0.0" else None
    print(f"PC URL:    {url}")
    if lan_ip:
        print(f"Phone URL: http://{lan_ip}:{port}  (Same Wi-Fi / Hotspot)")

    if not args.no_browser:
        threading.Thread(target=_open_in_chrome, args=(url,), daemon=True).start()

    app = create_app(settings=settings)
    uvicorn.run(app, host=host, port=port, log_level="info")
    return 0


def _cmd_mt5_bridge(args: argparse.Namespace) -> int:
    settings = Settings()
    if args.symbols:
        settings.mt5_symbols = args.symbols
    if args.timeframe:
        settings.mt5_timeframe = args.timeframe
    if args.lot:
        settings.mt5_lot_size = args.lot
    if args.order_mode:
        settings.mt5_order_mode = args.order_mode
    if args.allow_live:
        settings.mt5_allow_live_trading = True
    if args.pin:
        settings.dashboard_pin = args.pin
    if args.terminal_path:
        settings.mt5_terminal_path = args.terminal_path
    return asyncio.run(
        run_mt5_bridge_loop(
            settings=settings,
            source_url=args.source_url,
            timeframe=args.timeframe,
            poll_sec=args.poll_sec,
            once=args.once,
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="dhan-bot",
        description="Dhan Market Scanner & Chrome Trading Dashboard",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    start_p = sub.add_parser("start", help="Launch dashboard server and open in Chrome")
    start_p.add_argument("--host", help="Bind host")
    start_p.add_argument("--port", type=int, help="Bind port (default 8080)")
    start_p.add_argument("--no-browser", action="store_true", help="Do not auto-open Chrome")
    start_p.set_defaults(func=_cmd_start)

    mt5_p = sub.add_parser("mt5-bridge", help="Auto-trade Gold/Crypto/FX on local Windows MetaTrader 5")
    mt5_p.add_argument("--symbols", default="XAUUSD,BTC-USD,ETH-USD,SOL-USD", help="Comma-separated symbols (auto-skips symbols absent on broker)")
    mt5_p.add_argument("--timeframe", choices=["1m", "5m", "15m", "1h"], default="5m", help="Signal timeframe")
    mt5_p.add_argument("--lot", type=float, default=0.01, help="Order volume in MT5 lots (default 0.01)")
    mt5_p.add_argument("--order-mode", choices=["auto", "market"], default="auto", help="auto=Limit on pullback/Market on spot; market=always Market")
    mt5_p.add_argument("--source-url", default=None, help="Signal server URL (default Render URL, or '' for local scan)")
    mt5_p.add_argument("--pin", help="Dashboard PIN if required by source URL")
    mt5_p.add_argument("--terminal-path", help="Optional path to terminal64.exe")
    mt5_p.add_argument("--poll-sec", type=float, default=5.0, help="Polling interval in seconds")
    mt5_p.add_argument("--allow-live", action="store_true", help="Allow real-money MT5 accounts (Demo is always allowed)")
    mt5_p.add_argument("--once", action="store_true", help="Run one sync cycle and exit")
    mt5_p.set_defaults(func=_cmd_mt5_bridge)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
