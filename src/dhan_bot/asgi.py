"""ASGI entrypoint for cloud hosts (Render, Railway, Fly.io, Docker)."""

from dhan_bot.server import create_app

app = create_app()
