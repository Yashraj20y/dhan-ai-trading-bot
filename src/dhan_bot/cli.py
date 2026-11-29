"""CLI launcher that starts the Dhan scanner server and opens Chrome automatically."""

import argparse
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

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
