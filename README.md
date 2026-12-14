---
title: Dhan Deep AI Trading Bot
emoji: 📈
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8080
pinned: false
---

# Dhan Deep AI Market Scanner & Trading Dashboard

NSE + 24/7 Crypto Market Scanner & Chrome/Mobile Trading Dashboard with **DhanHQ v2 API**, **EMA(9/21/50) + MACD + RSI + ADX + VWAP + Pullback Confluence**, **OHLC Candlestick Chart**, **Auto Trailing Stop-Loss (`T1 -> Entry`, `T2 -> T1`)**, and **24/7 Background Scanner**.

## Run on PC & Phone (Same Wi-Fi / Hotspot)

```powershell
cd C:\Users\ADMIN\.gemini\antigravity\scratch\dhan-scanner-bot
D:\venvs\ibkr-tv-webhook-bot\Scripts\python.exe -m dhan_bot.cli start
```

Or double-click `start_dashboard.bat`. It prints both:
- **PC URL:** `http://127.0.0.1:8080`
- **Phone URL:** `http://<your-wifi-ip>:8080` (open in mobile Chrome and tap **Add to Home screen**)

## 24/7 Background Monitoring & Cloud Deployment (Use Anywhere Without Laptop)

1. The server runs a built-in **Background Scanner** (`ENABLE_BACKGROUND_SCANNER=true`, every `45s`) so Stop-Loss, Auto Trailing SL, and Target 3 exits keep running even when no browser tab is open.
2. To run 24/7 in the cloud (accessible anywhere on mobile data without your laptop):
   - Push this folder (`dhan-scanner-bot`) to a private GitHub repository.
   - Deploy on **Render** (uses included `render.yaml` + `Dockerfile` automatically and generates a `DASHBOARD_PIN` security code) or **Railway / Koyeb** (`Dockerfile`).
   - Open your Render HTTPS URL on your phone, enter `DASHBOARD_PIN` once, and add it to your Home Screen.

> Note: Before hosting publicly, always keep a strong `DASHBOARD_PIN` set and verify `TRADING_MODE=paper` until you are ready for live Dhan orders.
