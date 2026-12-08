@echo off
cd /d "%~dp0"
set PYTHONPATH=%~dp0src
D:\venvs\ibkr-tv-webhook-bot\Scripts\python.exe -m dhan_bot.cli start
pause
