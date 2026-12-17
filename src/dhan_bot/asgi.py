"""ASGI entrypoint for cloud hosts (Render, Railway, Fly.io, Docker, Termux)."""

from dhan_bot.server import create_app

app = create_app()
