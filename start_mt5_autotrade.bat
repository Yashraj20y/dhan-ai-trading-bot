@echo off
cd /d "%~dp0"
set PYTHONPATH=%~dp0src
echo ============================================================
echo   Dhan AI Bot - MetaTrader 5 (MT5) Gold & Crypto Auto-Trader
echo ============================================================
echo Make sure MetaTrader 5 is OPEN and Algo Trading is ON in MT5.
echo Auto-trades Gold (XAUUSD) and any BTC/ETH/SOL symbols visible in your MT5 account.
echo.
D:\venvs\ibkr-tv-webhook-bot\Scripts\python.exe -m dhan_bot.cli mt5-bridge --symbols XAUUSD,BTC-USD,ETH-USD,SOL-USD --timeframe 5m --lot 0.01
pause