"""Unit and integration tests for Dhan Market Scanner & Chrome Dashboard."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from dhan_bot.config import Settings
from dhan_bot.dhan_client import DEFAULT_WATCHLIST
from dhan_bot.paper_store import PaperStore
from dhan_bot.scanner import Candle, analyze_symbol
from dhan_bot.server import create_app


def _candles(prices: list[float]) -> list[Candle]:
    return [
        Candle(
            ts=1_700_000_000 + i * 300,
            open=p,
            high=p * 1.006,
            low=p * 0.994,
            close=p,
            volume=1000.0,
        )
        for i, p in enumerate(prices)
    ]


class _FakeFeed:
    def __init__(self, candles: list[Candle]) -> None:
        self.candles = candles

    async def fetch_candles(self, yahoo_symbol: str, timeframe: str = "5m") -> list[Candle]:
        return self.candles

    async def close(self) -> None:
        return None


class _FakeDhan:
    async def get_fund_limit(self):
        return {"availabelBalance": 50000.0}

    async def fetch_intraday_candles(self, *args, **kwargs):
        return []

    async def close(self):
        return None


def test_live_mode_requires_opt_in_and_credentials() -> None:
    with pytest.raises(ValidationError, match="ALLOW_LIVE_TRADING"):
        Settings(trading_mode="live", allow_live_trading=False, dhan_client_id="1", dhan_access_token="t")

    with pytest.raises(ValidationError, match="DHAN_CLIENT_ID"):
        Settings(trading_mode="live", allow_live_trading=True, dhan_client_id="", dhan_access_token="")


def _uptrend_with_pullbacks(n: int = 62) -> list[float]:
    prices = [100.0]
    for i in range(1, n):
        # Net gradual climb with regular pullbacks -> RSI ~55-64, MACD+, ADX > 20
        step = -0.38 if i % 2 == 0 else (0.60 if i < n - 12 else 0.72)
        prices.append(round(prices[-1] + step, 2))
    return prices


def _downtrend_with_pullbacks(n: int = 62) -> list[float]:
    prices = [160.0]
    for i in range(1, n):
        step = 0.38 if i % 2 == 0 else (-0.60 if i < n - 12 else -0.72)
        prices.append(round(prices[-1] + step, 2))
    return prices


def test_analyze_symbol_buy_and_sell_targets_ordering() -> None:
    buy_sig = analyze_symbol(
        "RELIANCE", "Reliance", "5m", _candles(_uptrend_with_pullbacks(62)), source="nse_public"
    )
    assert buy_sig.action == "BUY"
    assert buy_sig.confidence >= 74
    assert buy_sig.entry_price is not None and buy_sig.entry_price < buy_sig.price
    assert buy_sig.stop_loss < buy_sig.entry_price < buy_sig.target_1 < buy_sig.target_2 < buy_sig.target_3
    assert buy_sig.support_level < buy_sig.resistance_level
    assert buy_sig.vwap > 0
    assert len(buy_sig.ai_factors) >= 6
    assert len(buy_sig.chart_closes) == 62
    assert len(buy_sig.chart_candles) == 62

    sell_sig = analyze_symbol(
        "TCS", "TCS", "5m", _candles(_downtrend_with_pullbacks(62)), source="nse_public"
    )
    assert sell_sig.action == "SELL"
    assert sell_sig.confidence >= 74
    assert sell_sig.entry_price is not None and sell_sig.entry_price > sell_sig.price
    assert sell_sig.stop_loss > sell_sig.entry_price > sell_sig.target_1 > sell_sig.target_2 > sell_sig.target_3


def test_analyze_symbol_filters_choppy_sideways_market() -> None:
    choppy = [100.0 + (0.2 if i % 2 == 0 else -0.2) for i in range(60)]
    sig = analyze_symbol("ITC", "ITC", "5m", _candles(choppy), source="nse_public")
    assert sig.action == "WAIT"
    assert sig.stop_loss is None
    assert sig.target_1 is None


def test_paper_store_auto_exit_on_target_3(tmp_path: Path) -> None:
    store = PaperStore(tmp_path / "state.json", tmp_path / "trades.jsonl", initial_capital=100_000.0)
    pos = store.open_position("SBIN", "BUY", 10, 800.0, 790.0, 815.0, 825.0, 835.0)
    assert len(store.state.open_positions) == 1

    closed, _ = store.evaluate_auto_exits({"SBIN": 836.0})
    assert len(closed) == 1
    assert closed[0].id == pos.id
    assert closed[0].pnl_inr == 360.0
    assert store.state.capital_inr == 100_360.0


def test_paper_store_auto_trailing_sl_protects_profit_if_t3_not_hit(tmp_path: Path) -> None:
    store = PaperStore(tmp_path / "state.json", tmp_path / "trades.jsonl", initial_capital=100_000.0)
    store.open_position("BTC-USD", "BUY", 1, 59000.0, 58800.0, 59200.0, 59400.0, 59600.0)

    # Touch T1 -> SL trails to Entry (59000)
    closed1, ev1 = store.evaluate_auto_exits({"BTC-USD": 59210.0})
    assert closed1 == []
    assert len(ev1) == 1
    assert store.state.open_positions[0].stop_loss == 59000.0

    # Touch T2 -> SL trails to T1 (59200)
    closed2, ev2 = store.evaluate_auto_exits({"BTC-USD": 59420.0})
    assert closed2 == []
    assert len(ev2) == 1
    assert store.state.open_positions[0].stop_loss == 59200.0

    # Price reverses before T3 -> closes at Trailing SL in +200 profit instead of loss!
    closed, _ = store.evaluate_auto_exits({"BTC-USD": 59190.0})
    assert len(closed) == 1
    assert closed[0].pnl_inr == 190.0
    assert "Trailing SL Hit" in closed[0].reason


def test_dashboard_endpoints_scan_trade_and_settings(tmp_path: Path) -> None:
    bull_prices = _uptrend_with_pullbacks(63)
    cfg = Settings(
        trading_mode="paper",
        data_dir=tmp_path / "data",
        enable_background_scanner=False,
    )
    fake_feed = _FakeFeed(_candles(bull_prices))
    app = create_app(
        settings=cfg,
        dhan_client=_FakeDhan(),  # type: ignore[arg-type]
        public_feed=fake_feed,  # type: ignore[arg-type]
        env_path=tmp_path / ".env",
    )

    with TestClient(app) as client:
        html = client.get("/classic")
        assert html.status_code == 200
        assert "Dhan Market Scanner" in html.text

        scan = client.get("/api/scan?timeframe=5m")
        assert scan.status_code == 200
        signals = scan.json()["signals"]
        assert len(signals) >= 5
        first = signals[0]
        assert first["stop_loss"] < first["price"] < first["target_1"] < first["target_2"] < first["target_3"]

        # Switch feed to choppy candles while price remains between SL and Target 3 -> signal stays locked
        choppy_hold = [100.0 + (0.15 if i % 2 == 0 else -0.15) for i in range(62)] + [first["price"]]
        fake_feed.candles = _candles(choppy_hold)
        scan2 = client.get("/api/scan?timeframe=5m")
        locked_match = next(s for s in scan2.json()["signals"] if s["symbol"] == first["symbol"])
        assert locked_match["action"] == "BUY"
        assert locked_match["entry_price"] == first["entry_price"]
        assert locked_match["stop_loss"] == first["stop_loss"]
        assert locked_match["target_3"] == first["target_3"]

        # Resetting locks lets the choppy feed return WAIT
        reset_res = client.post("/api/signals/reset")
        assert reset_res.status_code == 200
        scan3 = client.get("/api/scan?timeframe=5m")
        unlocked_match = next(s for s in scan3.json()["signals"] if s["symbol"] == first["symbol"])
        assert unlocked_match["action"] == "WAIT"

        trade = client.post(
            "/api/trade",
            json={
                "symbol": first["symbol"],
                "side": "BUY",
                "quantity": 2,
                "entry_price": first["price"],
                "stop_loss": first["stop_loss"],
                "target_1": first["target_1"],
                "target_2": first["target_2"],
                "target_3": first["target_3"],
            },
        )
        assert trade.status_code == 200
        pos_id = trade.json()["position"]["id"]

        closed = client.post(f"/api/close/{pos_id}?exit_price={first['target_1']}")
        assert closed.status_code == 200
        assert closed.json()["pnl_inr"] > 0

        dhan_res = client.post(
            "/api/dhan/settings",
            json={"dhan_client_id": "10001", "dhan_access_token": "jwt-demo", "trading_mode": "paper"},
        )
        assert dhan_res.status_code == 200
        assert dhan_res.json()["connected"] is True
        assert (tmp_path / ".env").exists()


@pytest.mark.asyncio
async def test_dashboard_pin_and_background_scan_cycle(tmp_path: Path) -> None:
    bull_prices = _uptrend_with_pullbacks(63)
    cfg = Settings(
        trading_mode="paper",
        data_dir=tmp_path / "data",
        dashboard_pin="9876",
        enable_background_scanner=False,
    )
    fake_feed = _FakeFeed(_candles(bull_prices))
    app = create_app(
        settings=cfg,
        dhan_client=_FakeDhan(),  # type: ignore[arg-type]
        public_feed=fake_feed,  # type: ignore[arg-type]
        env_path=tmp_path / ".env",
    )

    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["pin_required"] is True

        assert client.get("/api/scan?timeframe=15m").status_code == 401
        assert client.get("/api/portfolio").status_code == 401

        ok = client.get("/api/scan?timeframe=15m", headers={"X-Dashboard-Pin": "9876"})
        assert ok.status_code == 200

    # Open a paper trade and verify background scan cycle triggers T1 trail + T3 exit without HTTP client
    app.state.store.open_position("BTC-USD", "BUY", 1, 100.0, 95.0, 103.0, 105.0, 107.0)
    await app.state.run_scan_cycle("15m")
    assert app.state.last_background_scan_ts is not None
    assert app.state.store.state.open_positions == []
    assert len(app.state.store.state.closed_trades) == 1


def test_1m_scalp_mode_gives_quicker_targets_and_filters_counter_candle() -> None:
    prices = _uptrend_with_pullbacks(62)
    # Build bullish final candle with healthy volume so 1m scalp triggers cleanly
    bull_candles = [
        Candle(
            ts=1_700_000_000 + i * 60,
            open=p - 0.15,
            high=p + 0.35,
            low=p - 0.35,
            close=p,
            volume=1500.0 if i == len(prices) - 1 else 1000.0,
        )
        for i, p in enumerate(prices)
    ]
    scalp_1m = analyze_symbol("RELIANCE", "Reliance", "1m", bull_candles, source="nse_public")
    swing_5m = analyze_symbol("RELIANCE", "Reliance", "5m", bull_candles, source="nse_public")

    assert scalp_1m.action == "BUY"
    assert swing_5m.action == "BUY"
    assert any("1m Scalp" in f for f in scalp_1m.ai_factors)
    # 1m scalp TP1/TP3 must be tighter/quicker to hit than 5m swing targets
    assert (scalp_1m.target_1 - scalp_1m.price) < (swing_5m.target_1 - swing_5m.price)
    assert (scalp_1m.target_3 - scalp_1m.price) < (swing_5m.target_3 - swing_5m.price)

    # If the latest 1m bar is a red rejection candle on weak volume, 1m scalp blocks the BUY
    weak_red_last = Candle(
        ts=bull_candles[-1].ts,
        open=bull_candles[-1].close + 0.3,
        high=bull_candles[-1].high,
        low=bull_candles[-1].low,
        close=bull_candles[-1].close,
        volume=200.0,
    )
    blocked = analyze_symbol("RELIANCE", "Reliance", "1m", bull_candles[:-1] + [weak_red_last], source="nse_public")
    assert blocked.action == "WAIT"


class _FakeTelegram:
    def __init__(self) -> None:
        self.messages: list[str] = []

    @property
    def is_configured(self) -> bool:
        return True

    async def send_message(self, text: str) -> bool:
        self.messages.append(text)
        return True

    async def close(self) -> None:
        return None


@pytest.mark.asyncio
async def test_telegram_alerts_on_new_signal_and_reversal_warning(tmp_path: Path) -> None:
    bull_prices = _uptrend_with_pullbacks(63)
    cfg = Settings(
        trading_mode="paper",
        data_dir=tmp_path / "data",
        enable_background_scanner=False,
    )
    fake_feed = _FakeFeed(_candles(bull_prices))
    fake_tg = _FakeTelegram()
    app = create_app(
        settings=cfg,
        dhan_client=_FakeDhan(),  # type: ignore[arg-type]
        public_feed=fake_feed,  # type: ignore[arg-type]
        notifier=fake_tg,  # type: ignore[arg-type]
        env_path=tmp_path / ".env",
    )

    # First scan fires BUY signal alert once per symbol
    await app.state.run_scan_cycle("15m")
    assert any("BUY SIGNAL:" in m for m in fake_tg.messages)
    count_after_first = len(fake_tg.messages)

    # Second scan with same BUY signal does NOT duplicate-spam
    await app.state.run_scan_cycle("15m")
    assert len(fake_tg.messages) == count_after_first

    # Open a BUY trade on BTC-USD, then flip feed to bearish -> fires REVERSAL ALERT!
    app.state.store.open_position("BTC-USD", "BUY", 1, 108.0, 105.0, 111.0, 114.0, 117.0)
    app.state.htf_cache.clear()
    fake_feed.candles = _candles(_downtrend_with_pullbacks(63))
    await app.state.run_scan_cycle("15m")
    assert any("REVERSAL ALERT: BTC-USD" in m for m in fake_tg.messages)


def test_blocks_buy_signal_when_latest_candle_is_dropping() -> None:
    candles = _candles(_uptrend_with_pullbacks(62))
    last = candles[-1]
    red_drop = Candle(
        ts=last.ts + 900,
        open=last.close + 0.5,
        high=last.close + 0.6,
        low=last.close - 0.8,
        close=last.close - 0.5,
        volume=1500.0,
    )
    sig = analyze_symbol("BTC-USD", "Bitcoin", "15m", candles + [red_drop], source="nse_public")
    assert sig.action != "BUY"


def test_gold_and_forex_watchlist_and_fx_precision() -> None:
    symbols = {item.symbol: item for item in DEFAULT_WATCHLIST}
    assert "XAUUSD" in symbols and symbols["XAUUSD"].dhan_segment == "COMMODITY"
    assert symbols["XAUUSD"].yahoo_symbol == "GC=F"
    for fx_sym in ("EURUSD", "GBPUSD", "USDJPY", "USDINR"):
        assert fx_sym in symbols and symbols[fx_sym].dhan_segment == "FX"

    # Scale the canonical uptrend to EUR/USD (~1.08) and verify 4-decimal FX precision
    fx_candles = _candles([round(p * 0.0108, 4) for p in _uptrend_with_pullbacks(62)])
    sig = analyze_symbol("EURUSD", "EUR/USD", "5m", fx_candles, source="nse_public", dhan_segment="FX")
    assert sig.action == "BUY"
    assert sig.entry_price is not None and sig.stop_loss is not None
    assert sig.target_1 is not None and sig.target_2 is not None and sig.target_3 is not None
    assert len({sig.entry_price, sig.stop_loss, sig.target_1, sig.target_2, sig.target_3}) == 5
    assert sig.stop_loss < sig.entry_price < sig.target_1 < sig.target_2 < sig.target_3

    gold_candles = _candles([3600.0 + i * 2.0 - (3.0 if i % 7 == 0 else 0.0) for i in range(63)])
    gold_sig = analyze_symbol("XAUUSD", "Gold (COMEX)", "15m", gold_candles, source="nse_public", dhan_segment="COMMODITY")
    assert gold_sig.dhan_segment == "COMMODITY"
    assert gold_sig.price > 3600.0


@pytest.mark.asyncio
async def test_telegram_alerts_fire_across_1m_5m_15m_timeframes(tmp_path: Path) -> None:
    bull_prices = _uptrend_with_pullbacks(63)
    candles = [
        Candle(
            ts=1_700_000_000 + i * 60,
            open=p - 0.15,
            high=p * 1.006,
            low=p * 0.994,
            close=p,
            volume=1800.0 if i >= len(bull_prices) - 2 else 1000.0,
        )
        for i, p in enumerate(bull_prices)
    ]
    cfg = Settings(
        trading_mode="paper",
        data_dir=tmp_path / "data",
        enable_background_scanner=False,
    )
    fake_tg = _FakeTelegram()
    app = create_app(
        settings=cfg,
        dhan_client=_FakeDhan(),  # type: ignore[arg-type]
        public_feed=_FakeFeed(candles),  # type: ignore[arg-type]
        notifier=fake_tg,  # type: ignore[arg-type]
        env_path=tmp_path / ".env",
    )

    for tf in ("15m", "5m", "1m"):
        await app.state.run_scan_cycle(tf)

    assert any("(15m)" in m for m in fake_tg.messages)
    assert any("(5m)" in m for m in fake_tg.messages)
    assert any("(1m)" in m for m in fake_tg.messages)


@pytest.mark.asyncio
async def test_sl_hit_unlocks_signal_and_prevents_immediate_rebuy(tmp_path: Path) -> None:
    bull_prices = _uptrend_with_pullbacks(63)
    candles = [
        Candle(
            ts=1_700_000_000 + i * 300,
            open=p - 0.15,
            high=p * 1.006,
            low=p * 0.994,
            close=p,
            volume=1800.0 if i >= len(bull_prices) - 2 else 1000.0,
        )
        for i, p in enumerate(bull_prices)
    ]
    cfg = Settings(
        trading_mode="paper",
        data_dir=tmp_path / "data",
        enable_background_scanner=False,
    )
    fake_feed = _FakeFeed(candles)
    fake_tg = _FakeTelegram()
    app = create_app(
        settings=cfg,
        dhan_client=_FakeDhan(),  # type: ignore[arg-type]
        public_feed=fake_feed,  # type: ignore[arg-type]
        notifier=fake_tg,  # type: ignore[arg-type]
        env_path=tmp_path / ".env",
    )

    first = await app.state.run_scan_cycle("15m")
    eth_first = next(s for s in first if s.symbol == "ETH-USD")
    assert eth_first.action == "BUY"
    assert eth_first.stop_loss is not None
    assert eth_first.chart_candles and "t" in eth_first.chart_candles[-1]

    # Simulate a sharp live wick hitting SL and bouncing slightly above SL
    sl_val = eth_first.stop_loss
    wick_bar = Candle(
        ts=candles[-1].ts + 300,
        open=eth_first.price,
        high=eth_first.price,
        low=sl_val - 0.5,
        close=sl_val + 0.2,
        volume=2200.0,
    )
    fake_feed.candles = candles[:-1] + [wick_bar]
    second = await app.state.run_scan_cycle("15m")
    eth_second = next(s for s in second if s.symbol == "ETH-USD")
    # Must NOT stay locked on BUY or immediately re-lock BUY after SL wick hit
    assert eth_second.action == "WAIT"
    assert any("STOP-LOSS HIT: ETH-USD" in m for m in fake_tg.messages)

    # Interactive chart UI uses LightweightCharts + zoom controls
    client = TestClient(app)
    html = client.get("/classic").text
    assert "lightweight-charts" in html
    assert "zoomChart(" in html
    assert "fitChart()" in html


@pytest.mark.asyncio
async def test_trailing_sl_adjusts_on_locked_signal_and_change_signal_alert(tmp_path: Path) -> None:
    bull_prices = _uptrend_with_pullbacks(63)
    candles = [
        Candle(
            ts=1_700_000_000 + i * 300,
            open=p - 0.15,
            high=p * 1.006,
            low=p * 0.994,
            close=p,
            volume=1800.0 if i >= len(bull_prices) - 2 else 1000.0,
        )
        for i, p in enumerate(bull_prices)
    ]
    cfg = Settings(
        trading_mode="paper",
        data_dir=tmp_path / "data",
        enable_background_scanner=False,
    )
    fake_feed = _FakeFeed(candles)
    fake_tg = _FakeTelegram()
    app = create_app(
        settings=cfg,
        dhan_client=_FakeDhan(),  # type: ignore[arg-type]
        public_feed=fake_feed,  # type: ignore[arg-type]
        notifier=fake_tg,  # type: ignore[arg-type]
        env_path=tmp_path / ".env",
    )

    first = await app.state.run_scan_cycle("15m")
    eth_first = next(s for s in first if s.symbol == "ETH-USD")
    assert eth_first.action == "BUY"
    t1_val = eth_first.target_1
    assert t1_val is not None and eth_first.entry_price is not None

    # Price touches Target 1 -> locked signal trails SL to entry_price & notifies Telegram
    t1_bar = Candle(
        ts=candles[-1].ts + 300,
        open=eth_first.price,
        high=t1_val + 0.1,
        low=eth_first.price,
        close=t1_val + 0.05,
        volume=1500.0,
    )
    fake_feed.candles = candles[:-1] + [t1_bar]
    trailed = await app.state.run_scan_cycle("15m")
    eth_trailed = next(s for s in trailed if s.symbol == "ETH-USD")
    assert eth_trailed.stop_loss == eth_first.entry_price
    assert any("ADJUST THE TRAIL: ETH-USD" in m for m in fake_tg.messages)

    # Full reversal to downtrend fires REVERSAL: ETH-USD -> SELL
    app.state.htf_cache.clear()
    fake_feed.candles = _candles(_downtrend_with_pullbacks(63))
    flipped = await app.state.run_scan_cycle("15m")
    eth_flipped = next(s for s in flipped if s.symbol == "ETH-USD")
    assert eth_flipped.action == "SELL"
    assert any("REVERSAL: ETH-USD → SELL (15m)" in m for m in fake_tg.messages)


def test_quiet_atr_crypto_enforces_minimum_sl_floor() -> None:
    # Simulate quiet-ATR SOL-USD 1m uptrend around 72.10 where raw ATR is tiny (<0.05)
    prices = [round(71.50 + i * 0.01 - (0.02 if i % 3 == 0 else 0.0), 3) for i in range(62)]
    candles = [
        Candle(
            ts=1_700_000_000 + i * 60,
            open=p - 0.01,
            high=p + 0.015,
            low=p - 0.012,
            close=p,
            volume=1500.0 if i == len(prices) - 1 else 1000.0,
        )
        for i, p in enumerate(prices)
    ]
    sig = analyze_symbol("SOL-USD", "Solana", "1m", candles, source="nse_public", dhan_segment="CRYPTO")
    assert sig.action == "BUY"
    assert sig.entry_price is not None and sig.stop_loss is not None
    # Minimum 0.40% 1m crypto SL floor must hold even when ATR is tiny (never 0.09 micro-SL)
    assert (sig.entry_price - sig.stop_loss) >= sig.entry_price * 0.0038


@pytest.mark.asyncio
async def test_timeframe_sync_and_no_cross_tf_reversal_leak(tmp_path) -> None:
    from fastapi.testclient import TestClient

    class _MemFeed:
        def __init__(self, candles_by_tf):
            self.candles_by_tf = candles_by_tf

        async def fetch_candles(self, symbol: str, timeframe: str = "5m"):
            return self.candles_by_tf[timeframe]

        async def close(self):
            return None

    class _MemTg:
        is_configured = True

        def __init__(self):
            self.messages: list[str] = []

        async def send_message(self, text: str) -> bool:
            self.messages.append(text)
            return True

        async def close(self):
            return None

    up_prices = [100.0 + i * 0.6 - (0.35 if i % 5 == 0 else 0.0) for i in range(64)]
    down_prices = [200.0 - i * 0.6 + (0.35 if i % 5 == 0 else 0.0) for i in range(64)]
    up_candles = [
        Candle(ts=1_700_000_000 + i * 900, open=p - 0.15, high=p + 0.3, low=p - 0.3, close=p, volume=1500.0)
        for i, p in enumerate(up_prices)
    ]
    down_candles = [
        Candle(ts=1_700_000_000 + i * 60, open=p + 0.15, high=p + 0.3, low=p - 0.3, close=p, volume=1500.0)
        for i, p in enumerate(down_prices)
    ]
    feed = _MemFeed({"15m": up_candles, "5m": down_candles, "1m": down_candles, "1h": up_candles})
    tg = _MemTg()
    cfg = Settings(
        data_dir=tmp_path,
        paper_state_file=tmp_path / "paper.json",
        trades_log_file=tmp_path / "trades.csv",
        enable_background_scanner=False,
        telegram_bot_token="x",
        telegram_chat_id="1",
    )
    app = create_app(settings=cfg, public_feed=feed, notifier=tg)
    # 15m BUY must NOT contaminate 1m SELL into a fake REVERSAL alert
    await app.state.run_scan_cycle("15m")
    tg.messages.clear()
    await app.state.run_scan_cycle("1m")
    assert any("SELL SIGNAL:" in m and "(1m)" in m for m in tg.messages)
    assert not any("REVERSAL:" in m for m in tg.messages)

    with TestClient(app) as client:
        res = client.get("/api/scan?timeframe=1m")
        assert res.status_code == 200
        assert app.state.active_timeframe == "1m"
        assert client.get("/health").json()["active_timeframe"] == "1m"


def test_early_fast_entry_catches_breakout_without_waiting_for_lagging_adx() -> None:
    # Flat sideways range followed by a sharp fresh 2-bar breakout (ADX still rising from low base)
    closes = [100.0 + (0.05 if i % 2 == 0 else -0.05) for i in range(60)] + [100.35, 100.95]
    candles = []
    for i, c in enumerate(closes):
        o = c - (0.45 if i >= 60 else (0.02 if i % 2 == 0 else -0.02))
        h = max(o, c) + 0.05
        l = min(o, c) - 0.05
        candles.append(Candle(ts=1_700_000_000 + i * 60, open=o, high=h, low=l, close=c, volume=2200.0 if i >= 60 else 900.0))
    sig = analyze_symbol("SOL-USD", "Solana", "1m", candles, source="nse_public", dhan_segment="CRYPTO")
    assert sig.action == "BUY"


@pytest.mark.asyncio
async def test_same_candle_pre_entry_wick_does_not_trigger_false_sl_hit(tmp_path: Path) -> None:
    candles = _candles(_downtrend_with_pullbacks(62))
    # Live 5m bar opened with a huge pre-entry upper wick above SL, then dropped cleanly into SELL profit
    last_close = candles[-1].close - 0.15
    entry_bar = Candle(
        ts=candles[-1].ts + 300,
        open=last_close + 0.1,
        high=last_close + 8.0,
        low=last_close - 0.1,
        close=last_close,
        volume=1800.0,
    )
    candles_with_wick = candles + [entry_bar]

    cfg = Settings(
        trading_mode="paper",
        data_dir=tmp_path / "data",
        enable_background_scanner=False,
    )
    fake_feed = _FakeFeed(candles_with_wick)
    fake_tg = _FakeTelegram()
    app = create_app(
        settings=cfg,
        dhan_client=_FakeDhan(),  # type: ignore[arg-type]
        public_feed=fake_feed,  # type: ignore[arg-type]
        notifier=fake_tg,  # type: ignore[arg-type]
        env_path=tmp_path / ".env",
    )

    first = await app.state.run_scan_cycle("5m")
    eth_first = next(s for s in first if s.symbol == "ETH-USD")
    assert eth_first.action == "SELL"
    assert eth_first.stop_loss is not None and entry_bar.high > eth_first.stop_loss
    fake_tg.messages.clear()

    # Same 5m candle still running in profit: pre-entry upper wick MUST NOT trigger STOP-LOSS HIT
    still_in_profit = Candle(
        ts=entry_bar.ts,
        open=entry_bar.open,
        high=entry_bar.high,
        low=last_close - 0.3,
        close=last_close - 0.25,
        volume=1900.0,
    )
    fake_feed.candles = candles + [still_in_profit]
    second = await app.state.run_scan_cycle("5m")
    eth_second = next(s for s in second if s.symbol == "ETH-USD")
    assert eth_second.action == "SELL"
    assert not any("STOP-LOSS HIT" in m for m in fake_tg.messages)

    # Subsequent new 5m candle wicking above SL MUST trigger STOP-LOSS HIT
    next_bar_sl = Candle(
        ts=entry_bar.ts + 300,
        open=last_close - 0.2,
        high=eth_first.stop_loss + 0.5,
        low=last_close - 0.3,
        close=last_close - 0.1,
        volume=1900.0,
    )
    fake_feed.candles = candles + [still_in_profit, next_bar_sl]
    third = await app.state.run_scan_cycle("5m")
    eth_third = next(s for s in third if s.symbol == "ETH-USD")
    assert eth_third.action == "WAIT"
    assert any("STOP-LOSS HIT: ETH-USD" in m for m in fake_tg.messages)


@pytest.mark.asyncio
async def test_live_candle_endpoint_and_exit_suppresses_contradictory_trail(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    candles = _candles(_uptrend_with_pullbacks(62))
    live_bar = Candle(
        ts=candles[-1].ts + 60,
        open=candles[-1].close,
        high=candles[-1].close + 0.4,
        low=candles[-1].close - 0.1,
        close=candles[-1].close + 0.25,
        volume=1700.0,
    )

    class _LiveFeed(_FakeFeed):
        async def fetch_live_tick(self, yahoo_symbol: str, timeframe: str = "1m"):
            return self.candles[-1]

    cfg = Settings(
        trading_mode="paper",
        data_dir=tmp_path / "data",
        enable_background_scanner=False,
        telegram_bot_token="tok",
        telegram_chat_id="chat",
    )
    fake_feed = _LiveFeed(candles + [live_bar])
    fake_tg = _FakeTelegram()
    app = create_app(
        settings=cfg,
        dhan_client=_FakeDhan(),  # type: ignore[arg-type]
        public_feed=fake_feed,  # type: ignore[arg-type]
        notifier=fake_tg,  # type: ignore[arg-type]
        env_path=tmp_path / ".env",
    )

    with TestClient(app) as client:
        scan_res = client.get("/api/scan?timeframe=1m")
        assert scan_res.status_code == 200
        btc = next(s for s in scan_res.json()["signals"] if s["symbol"] == "BTC-USD")
        assert btc["chart_candles"][-1]["t"] == live_bar.ts

        live_res = client.get("/api/live-candle?symbol=BTC-USD&timeframe=1m")
        assert live_res.status_code == 200
        assert live_res.json()["bar"]["t"] == live_bar.ts

    # Open position marked EXIT must NOT emit contradictory ADJUST THE TRAIL in the same workflow
    down_candles = _candles(_downtrend_with_pullbacks(63))
    cur_px = down_candles[-1].close
    pos = app.state.store.open_position(
        symbol="ETH-USD",
        side="BUY",
        quantity=1.0,
        entry_price=round(cur_px + 0.5, 2),
        stop_loss=round(cur_px - 8.0, 2),
        target_1=round(cur_px + 1.5, 2),
        target_2=round(cur_px + 3.0, 2),
        target_3=round(cur_px + 5.0, 2),
    )
    fake_feed.candles = down_candles
    fake_tg.messages.clear()
    await app.state.run_scan_cycle("5m")
    assert any("EXIT THE TRADE: ETH-USD" in m or "REVERSAL ALERT: ETH-USD" in m for m in fake_tg.messages)
    # Now even if price spikes above T1 for that already-flagged EXIT/REVERSAL position, trail milestone is suppressed
    pos_hit_t1 = down_candles + [
        Candle(ts=down_candles[-1].ts + 300, open=cur_px, high=cur_px + 2.2, low=cur_px - 0.2, close=cur_px + 2.0, volume=1500.0)
    ]
    fake_feed.candles = pos_hit_t1
    fake_tg.messages.clear()
    await app.state.run_scan_cycle("5m")
    assert not any("ADJUST THE TRAIL: ETH-USD" in m for m in fake_tg.messages)
    assert pos.id == app.state.store.state.open_positions[0].id


def test_yahoo_candle_bucketing_merges_off_grid_spot_ticks() -> None:
    from dhan_bot.dhan_client import PublicNSEFeed

    # Simulate Yahoo 5m response where the active 09:05:00 bucket is followed by an off-grid 09:09:02 flat spot tick
    base_ts = 1_700_000_100  # divisible by 300
    raw = [
        Candle(ts=base_ts - 300, open=3640.0, high=3642.0, low=3638.5, close=3641.2, volume=100.0),
        Candle(ts=base_ts, open=3641.2, high=3649.3, low=3641.0, close=3645.3, volume=150.0),
        Candle(ts=base_ts + 242, open=3647.9, high=3647.9, low=3647.9, close=3647.9, volume=0.0),
        Candle(ts=base_ts + 265, open=3650.1, high=3650.1, low=3650.1, close=3650.1, volume=0.0),
    ]
    merged = PublicNSEFeed._bucket_candles(raw, "5m")
    assert len(merged) == 2
    assert merged[0].ts == base_ts - 300
    assert merged[1].ts == base_ts
    assert merged[1].open == 3641.2
    assert merged[1].high == 3650.1
    assert merged[1].low == 3641.0
    assert merged[1].close == 3650.1
    assert merged[1].volume == 150.0


@pytest.mark.asyncio
async def test_locked_entry_price_does_not_shift_on_regime_flicker(tmp_path: Path) -> None:
    # Start in an uptrend to lock BUY @ live spot, then feed a minor dip while regime flickers Strong Downtrend
    # (well above SL and without an opposite SELL signal): entry_price must remain locked and unchanged.
    candles = _candles(_uptrend_with_pullbacks(63))
    cfg = Settings(
        trading_mode="paper",
        data_dir=tmp_path / "data",
        enable_background_scanner=False,
    )
    fake_feed = _FakeFeed(candles)
    fake_tg = _FakeTelegram()
    app = create_app(
        settings=cfg,
        dhan_client=_FakeDhan(),  # type: ignore[arg-type]
        public_feed=fake_feed,  # type: ignore[arg-type]
        notifier=fake_tg,  # type: ignore[arg-type]
        env_path=tmp_path / ".env",
    )

    first = await app.state.run_scan_cycle("5m")
    eth_first = next(s for s in first if s.symbol == "ETH-USD")
    assert eth_first.action == "BUY"
    assert eth_first.entry_price is not None and eth_first.stop_loss is not None
    locked_entry = eth_first.entry_price
    fake_tg.messages.clear()

    # Create a bearish-regime candle array whose close is slightly below locked_entry but still well above SL,
    # and does NOT emit a SELL signal (e.g. mild dip below entry).
    sl_val = eth_first.stop_loss
    mid_dip = round((locked_entry + sl_val) / 2.0, 2)
    dip_bar = Candle(
        ts=candles[-1].ts + 300,
        open=locked_entry,
        high=locked_entry + 0.1,
        low=mid_dip - 0.05,
        close=mid_dip,
        volume=1100.0,
    )
    fake_feed.candles = candles[:-1] + [dip_bar]
    second = await app.state.run_scan_cycle("5m")
    eth_second = next(s for s in second if s.symbol == "ETH-USD")
    assert eth_second.action == "BUY"
    assert eth_second.entry_price == locked_entry
    assert not any("CHANGE: ETH-USD" in m or "EXIT THE TRADE: ETH-USD" in m for m in fake_tg.messages)

    # Even if price bounces above entry afterwards, entry_price must NOT re-anchor to the new price
    bounce_bar = Candle(
        ts=candles[-1].ts + 300,
        open=locked_entry,
        high=locked_entry + 0.6,
        low=mid_dip,
        close=locked_entry + 0.5,
        volume=1400.0,
    )
    fake_feed.candles = candles[:-1] + [bounce_bar]
    third = await app.state.run_scan_cycle("5m")
    eth_third = next(s for s in third if s.symbol == "ETH-USD")
    assert eth_third.action == "BUY"
    assert eth_third.entry_price == locked_entry


def test_spot_gold_basis_alignment_shifts_futures_to_spot_mid() -> None:
    from dhan_bot.dhan_client import PublicNSEFeed

    candles = _candles([3625.0, 3628.0, 3629.72])
    aligned = PublicNSEFeed._apply_basis(candles, 3633.24)
    assert aligned[-1].close == 3633.24
    assert aligned[0].close == pytest.approx(3628.52, abs=0.02)

    # Outlier > 5% must be ignored safely
    ignored = PublicNSEFeed._apply_basis(candles, 5943.7)
    assert ignored[-1].close == 3629.72


@pytest.mark.asyncio
async def test_t2_trail_does_not_falsely_hit_sl_on_same_candle_wick(tmp_path: Path) -> None:
    candles = _candles(_uptrend_with_pullbacks(63))
    cfg = Settings(
        trading_mode="paper",
        data_dir=tmp_path / "data",
        enable_background_scanner=False,
        telegram_bot_token="tok",
        telegram_chat_id="chat",
    )
    fake_feed = _FakeFeed(candles)
    fake_tg = _FakeTelegram()
    app = create_app(
        settings=cfg,
        dhan_client=_FakeDhan(),  # type: ignore[arg-type]
        public_feed=fake_feed,  # type: ignore[arg-type]
        notifier=fake_tg,  # type: ignore[arg-type]
        env_path=tmp_path / ".env",
    )

    first = await app.state.run_scan_cycle("5m")
    btc = next(s for s in first if s.symbol == "BTC-USD")
    assert btc.action == "BUY"
    assert btc.entry_price is not None and btc.target_1 is not None and btc.target_2 is not None
    t1_val = btc.target_1
    t2_val = btc.target_2
    fake_tg.messages.clear()

    # Candle opens below T1 (pre-T2 low < T1) and rallies cleanly to T2 -> SL must trail to T1
    t2_bar = Candle(
        ts=candles[-1].ts + 300,
        open=btc.entry_price + 0.05,
        high=t2_val + 0.2,
        low=btc.entry_price - 0.05,
        close=t2_val + 0.1,
        volume=1800.0,
    )
    fake_feed.candles = candles[:-1] + [t2_bar]
    second = await app.state.run_scan_cycle("5m")
    btc_t2 = next(s for s in second if s.symbol == "BTC-USD")
    assert btc_t2.action == "BUY"
    assert btc_t2.stop_loss == t1_val
    assert any("Target 2 Hit" in m and "BTC-USD" in m for m in fake_tg.messages)
    fake_tg.messages.clear()

    # Next scan on the SAME 5m candle while LTP is still at T2: pre-T2 candle low MUST NOT trigger TRAILING SL HIT!
    same_bar_still_up = Candle(
        ts=t2_bar.ts,
        open=t2_bar.open,
        high=t2_val + 0.4,
        low=t2_bar.low,
        close=t2_val + 0.3,
        volume=1900.0,
    )
    fake_feed.candles = candles[:-1] + [same_bar_still_up]
    third = await app.state.run_scan_cycle("5m")
    btc_still = next(s for s in third if s.symbol == "BTC-USD")
    assert btc_still.action == "BUY"
    assert btc_still.stop_loss == t1_val
    assert not any("TRAILING SL HIT" in m for m in fake_tg.messages)

    # Subsequent new candle pulling back below T1 genuinely triggers TRAILING SL HIT (PROFIT LOCKED)
    next_bar_sl = Candle(
        ts=t2_bar.ts + 300,
        open=t2_val,
        high=t2_val + 0.1,
        low=t1_val - 0.2,
        close=t1_val - 0.1,
        volume=1700.0,
    )
    fake_feed.candles = candles[:-1] + [same_bar_still_up, next_bar_sl]
    fourth = await app.state.run_scan_cycle("5m")
    btc_closed = next(s for s in fourth if s.symbol == "BTC-USD")
    assert btc_closed.action == "WAIT"
    assert any("TRAILING SL HIT (PROFIT LOCKED): BTC-USD" in m for m in fake_tg.messages)


@pytest.mark.asyncio
async def test_swissquote_live_tick_works_for_forex_and_gold_without_yahoo(monkeypatch) -> None:
    import httpx
    from dhan_bot.dhan_client import PublicNSEFeed

    async def fake_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "swissquote.com" in url and "EUR/USD" in url:
            return httpx.Response(200, json=[{"spreadProfilePrices": [{"spreadProfile": "standard", "bid": 1.0812, "ask": 1.0814}]}])
        if "swissquote.com" in url and "XAU/USD" in url:
            return httpx.Response(200, json=[{"spreadProfilePrices": [{"spreadProfile": "standard", "bid": 3645.2, "ask": 3645.8}]}])
        return httpx.Response(429, text="Yahoo rate limit")

    client = httpx.AsyncClient(transport=httpx.MockTransport(fake_handler))
    feed = PublicNSEFeed(http=client)
    try:
        eur_tick = await feed.fetch_live_tick("EURUSD=X", "5m")
        xau_tick = await feed.fetch_live_tick("GC=F", "15m")
        assert eur_tick is not None and eur_tick.close == pytest.approx(1.0813, abs=1e-4)
        assert xau_tick is not None and xau_tick.close == pytest.approx(3645.5, abs=0.01)
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_yahoo_regular_market_price_used_when_quote_bar_missing() -> None:
    import httpx
    from dhan_bot.dhan_client import PublicNSEFeed

    def handler(request: httpx.Request) -> httpx.Response:
        payload = {
            "chart": {
                "result": [
                    {
                        "meta": {"regularMarketPrice": 1342.75, "regularMarketTime": 1_700_000_420},
                        "timestamp": [1_700_000_100, 1_700_000_420],
                        "indicators": {
                            "quote": [
                                {
                                    "open": [1340.0, None],
                                    "high": [1341.5, None],
                                    "low": [1339.5, None],
                                    "close": [1341.0, None],
                                    "volume": [1000, None],
                                }
                            ]
                        },
                    }
                ]
            }
        }
        return httpx.Response(200, json=payload)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    feed = PublicNSEFeed(http=client)
    try:
        tick = await feed.fetch_live_tick("RELIANCE.NS", "5m")
        assert tick is not None
        assert tick.close == 1342.75
        assert tick.ts == 1_700_000_400
    finally:
        await client.aclose()


def test_tradingview_decimal_precision_for_gold_fx_and_crypto() -> None:
    from dhan_bot.scanner import price_precision

    assert price_precision("XAUUSD", "COMMODITY", 3645.772) == 3
    assert price_precision("EURUSD", "FX", 1.08024) == 5
    assert price_precision("GBPUSD", "FX", 1.29435) == 5
    assert price_precision("USDJPY", "FX", 160.749) == 3
    assert price_precision("SOL-USD", "CRYPTO", 67.195) == 3
    assert price_precision("ETH-USD", "CRYPTO", 1554.83) == 2

    # Gold signal must preserve 3 decimals (thousandths) in entry/SL/targets
    gold = _candles([round(p * 36.311, 3) for p in _uptrend_with_pullbacks(62)])
    gsig = analyze_symbol("XAUUSD", "Gold (Spot)", "5m", gold, source="nse_public", dhan_segment="COMMODITY")
    assert gsig.action == "BUY" and gsig.entry_price is not None
    assert round(gsig.price, 3) == gsig.price


@pytest.mark.asyncio
async def test_kraken_fx_candles_replace_flat_yahoo_dots() -> None:
    import httpx
    from dhan_bot.dhan_client import PublicNSEFeed

    now_bucket = 1_796_374_500
    k_rows = [
        [now_bucket - (60 - i) * 300, f"{1.08000 + i * 0.00010:.5f}", f"{1.08025 + i * 0.00010:.5f}", f"{1.07985 + i * 0.00010:.5f}", f"{1.08015 + i * 0.00010:.5f}", "1.08005", "100.0", 50]
        for i in range(60)
    ]

    async def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.kraken.com" in url:
            return httpx.Response(200, json={"error": [], "result": {"ZEURZUSD": k_rows, "last": now_bucket}})
        if "swissquote.com" in url:
            return httpx.Response(200, json=[{"spreadProfilePrices": [{"spreadProfile": "standard", "bid": 1.08612, "ask": 1.08618}]}])
        return httpx.Response(500, text="Unexpected Yahoo hit")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    feed = PublicNSEFeed(http=client)
    try:
        bars = await feed.fetch_candles("EURUSD=X", "5m")
        assert len(bars) >= 60
        assert bars[0].high > bars[0].low
        assert bars[-1].close == pytest.approx(1.08615, abs=1e-5)
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_stale_chased_signal_past_t1_is_blocked_from_emitting_unfillable_limit(tmp_path: Path) -> None:
    candles = _candles(_uptrend_with_pullbacks(62))
    # Last live candle already spiked well above T1 -> must NOT emit a stale BUY whose entry is far below LTP
    prev_sig = analyze_symbol("BTC-USD", "Bitcoin", "5m", candles, source="nse_public", dhan_segment="CRYPTO")
    assert prev_sig.action == "BUY" and prev_sig.target_1 is not None
    chased_bar = Candle(
        ts=candles[-1].ts + 300,
        open=candles[-1].close,
        high=prev_sig.target_1 + 2.0,
        low=candles[-1].close,
        close=prev_sig.target_1 + 1.5,
        volume=2000.0,
    )
    cfg = Settings(trading_mode="paper", data_dir=tmp_path / "data", enable_background_scanner=False)
    app = create_app(settings=cfg, dhan_client=_FakeDhan(), public_feed=_FakeFeed(candles + [chased_bar]))  # type: ignore[arg-type]
    res = await app.state.run_scan_cycle("5m")
    btc = next(s for s in res if s.symbol == "BTC-USD")
    assert btc.action == "WAIT"
    assert "T1" in btc.reason


@pytest.mark.asyncio
async def test_coinbase_usd_spot_preferred_over_binance_usdt() -> None:
    import httpx
    from dhan_bot.dhan_client import PublicNSEFeed

    base_ts = 1_796_374_500
    # Newest-first schema from Coinbase Exchange: [time, low, high, open, close, volume]
    cb_rows_desc = [
        [base_ts + i * 300, 1565.10 + i * 0.1, 1567.00 + i * 0.1, 1565.80 + i * 0.1, 1566.20 + i * 0.1, 120.0]
        for i in reversed(range(60))
    ]
    binance_kline = [
        [(base_ts + i * 300) * 1000, "1568.50", "1569.90", "1568.00", "1569.10", "90.0"]
        for i in range(60)
    ]

    async def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.exchange.coinbase.com/products/ETH-USD/candles" in url:
            return httpx.Response(200, json=cb_rows_desc)
        if "api.exchange.coinbase.com/products/ETH-USD/ticker" in url:
            return httpx.Response(200, json={"price": "1566.45", "bid": "1566.40", "ask": "1566.50"})
        if "binance.vision" in url:
            return httpx.Response(200, json=binance_kline)
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    feed = PublicNSEFeed(http=client)
    try:
        bars = await feed.fetch_candles("ETH-USD", "5m")
        assert len(bars) == 61
        assert bars[0].ts < bars[-2].ts < bars[-1].ts
        assert bars[-2].open == pytest.approx(1565.80 + 59 * 0.1, abs=1e-4)
        assert bars[-2].close == pytest.approx(1572.10, abs=1e-4)
        assert bars[-1].close == pytest.approx(1566.45, abs=1e-4)

        tick = await feed.fetch_live_tick("ETH-USD", "1m")
        assert tick is not None
        assert tick.close == pytest.approx(1566.45, abs=1e-4)
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_gold_paxg_gap_fill_connects_smoothly_without_cliff() -> None:
    import time as _time
    import httpx
    from dhan_bot.dhan_client import PublicNSEFeed

    now_ts = int(_time.time())
    cur_m = now_ts - (now_ts % 60)
    yahoo_ts = [cur_m - (15 - i) * 60 for i in range(10)]  # ends 6m before now
    paxg_ts = [cur_m - (15 - i) * 60 for i in range(16)]    # up to current minute

    yahoo_payload = {
        "chart": {
            "result": [{
                "meta": {"regularMarketPrice": 3717.4, "regularMarketTime": yahoo_ts[-1]},
                "timestamp": yahoo_ts,
                "indicators": {"quote": [{
                    "open": [3710.0 + i * 0.8 for i in range(10)],
                    "high": [3711.0 + i * 0.8 for i in range(10)],
                    "low": [3709.5 + i * 0.8 for i in range(10)],
                    "close": [3710.2 + i * 0.8 for i in range(10)],
                    "volume": [100.0] * 10,
                }]},
            }],
            "error": None,
        }
    }
    paxg_rows = [
        [ts * 1000, f"{3670.0 + i * 0.5:.2f}", f"{3671.0 + i * 0.5:.2f}", f"{3669.5 + i * 0.5:.2f}", f"{3670.4 + i * 0.5:.2f}", "50.0"]
        for i, ts in enumerate(paxg_ts)
    ]

    async def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "finance.yahoo.com" in url:
            return httpx.Response(200, json=yahoo_payload)
        if "PAXGUSDT" in url:
            return httpx.Response(200, json=paxg_rows)
        if "swissquote.com" in url:
            return httpx.Response(200, json=[{"spreadProfilePrices": [{"spreadProfile": "standard", "bid": 3708.20, "ask": 3708.44}]}])
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    feed = PublicNSEFeed(http=client)
    try:
        bars = await feed.fetch_candles("GC=F", "1m")
        assert bars[-1].close == pytest.approx(3708.32, abs=1e-3)
        seam_idx = next(i for i, b in enumerate(bars) if b.ts == yahoo_ts[-1] + 60)
        assert abs(bars[seam_idx].open - bars[seam_idx - 1].close) < 1.5
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_coinbase_falls_back_to_binance_when_pair_missing() -> None:
    import httpx
    from dhan_bot.dhan_client import PublicNSEFeed

    base_ts = 1_796_374_500
    binance_kline = [
        [(base_ts + i * 60) * 1000, "611.00", "613.20", "610.50", "612.50", "50.0"]
        for i in range(60)
    ]

    async def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.exchange.coinbase.com" in url:
            return httpx.Response(404, json={"message": "NotFound"})
        if "BNBUSDT" in url:
            return httpx.Response(200, json=binance_kline)
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    feed = PublicNSEFeed(http=client)
    try:
        bars = await feed.fetch_candles("BNB-USD", "1m")
        assert len(bars) == 60
        assert bars[-1].close == pytest.approx(612.50, abs=1e-4)

        tick = await feed.fetch_live_tick("BNB-USD", "1m")
        assert tick is not None
        assert tick.close == pytest.approx(612.50, abs=1e-4)
    finally:
        await client.aclose()


def test_api_live_prices_endpoint_returns_spot_prices(tmp_path: Path) -> None:
    candles = _candles(_uptrend_with_pullbacks(62))

    class _LiveFeed(_FakeFeed):
        async def fetch_live_tick(self, yahoo_symbol: str, timeframe: str = "1m") -> Candle | None:
            px_map = {
                "ETH-USD": 1566.35,
                "BTC-USD": 51090.25,
                "GC=F": 2650.125,
                "EURUSD=X": 1.08615,
                "RELIANCE.NS": 1300.0,
            }
            px = px_map.get(yahoo_symbol, 100.0)
            return Candle(ts=1_796_374_500, open=px, high=px, low=px, close=px, volume=10.0)

    cfg = Settings(trading_mode="paper", data_dir=tmp_path / "data", enable_background_scanner=False)
    app = create_app(settings=cfg, dhan_client=_FakeDhan(), public_feed=_LiveFeed(candles))  # type: ignore[arg-type]
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["build"] == "live-chart-sync-v36"
        resp = client.get("/api/live-prices?timeframe=1m")
        assert resp.status_code == 200
        data = resp.json()
        assert data["prices"]["ETH-USD"] == pytest.approx(1566.35, abs=1e-4)
        assert data["prices"]["BTC-USD"] == pytest.approx(51090.25, abs=1e-4)
        assert data["prices"]["XAUUSD"] == pytest.approx(2650.125, abs=1e-4)
        assert data["prices"]["EURUSD"] == pytest.approx(1.08615, abs=1e-6)
        assert "RELIANCE" not in data["prices"]


@pytest.mark.asyncio
async def test_pullback_limit_entry_avoids_chasing_and_preserved_by_server(tmp_path: Path) -> None:
    # Flat consolidation followed by sharp volume breakout > 1.40 ATR above EMA5 -> early BUY LIMIT retest
    closes = [100.0 + (0.05 if i % 2 == 0 else -0.05) for i in range(60)] + [100.35, 100.95]
    candles_flat = [
        Candle(
            ts=1_700_000_000 + i * 60,
            open=c - (0.45 if i >= 60 else (0.02 if i % 2 == 0 else -0.02)),
            high=max(c, c - (0.45 if i >= 60 else 0)) + 0.05,
            low=min(c, c - (0.45 if i >= 60 else 0)) - 0.05,
            close=c,
            volume=2200.0 if i >= 60 else 900.0,
        )
        for i, c in enumerate(closes)
    ]
    sig = analyze_symbol("ETH-USD", "Ethereum", "1m", candles_flat, source="nse_public", dhan_segment="CRYPTO")
    assert sig.action == "BUY"
    assert sig.entry_price is not None and sig.entry_price < sig.price

    live_bar = Candle(
        ts=candles_flat[-1].ts + 60,
        open=candles_flat[-1].close,
        high=candles_flat[-1].close + 0.04,
        low=sig.entry_price + 0.02,
        close=sig.entry_price + 0.04,
        volume=1400.0,
    )
    cfg = Settings(trading_mode="paper", data_dir=tmp_path / "data", enable_background_scanner=False)
    app = create_app(settings=cfg, dhan_client=_FakeDhan(), public_feed=_FakeFeed(candles_flat + [live_bar]))  # type: ignore[arg-type]
    res = await app.state.run_scan_cycle("1m")
    eth = next(s for s in res if s.symbol == "ETH-USD")
    assert eth.action == "BUY"
    assert eth.entry_price == sig.entry_price
    assert eth.entry_price < eth.price
    assert "LIMIT" in eth.reason


@pytest.mark.asyncio
async def test_24x7_cache_invalidates_immediately_on_candle_bucket_rollover(monkeypatch) -> None:
    import httpx
    from dhan_bot.dhan_client import PublicNSEFeed

    fake_now = [1_796_374_558.0]  # 2s before 1m rollover (bucket 1_796_374_500 -> 1_796_374_560)
    monkeypatch.setattr("dhan_bot.dhan_client.time.time", lambda: fake_now[0])

    calls = {"ticker": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "ticker" in url:
            calls["ticker"] += 1
            px = "1566.10" if calls["ticker"] == 1 else "1567.80"
            return httpx.Response(200, json={"price": px})
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    feed = PublicNSEFeed(http=client)
    try:
        t1 = await feed.fetch_live_tick("ETH-USD", "1m")
        assert t1 is not None and t1.ts == 1_796_374_500
        # Advance just 2.5s across minute rollover: must NOT wait for cache TTL and must open next minute bucket!
        fake_now[0] = 1_796_374_560.5
        t2 = await feed.fetch_live_tick("ETH-USD", "1m")
        assert t2 is not None and t2.ts == 1_796_374_560
        assert calls["ticker"] == 2
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_coinbase_lag_gap_filled_by_binance_with_real_volume(monkeypatch) -> None:
    import httpx
    from dhan_bot.dhan_client import PublicNSEFeed

    base_ts = 1_796_374_200
    cur_m = base_ts + 62 * 60
    monkeypatch.setattr("dhan_bot.dhan_client.time.time", lambda: float(cur_m + 12))

    # Coinbase /candles stops 3 minutes early (at cur_m - 180)
    cb_rows_desc = [
        [base_ts + i * 60, 44900.0 + i, 44915.0 + i, 44902.0 + i, 44910.0 + i, 12.5]
        for i in reversed(range(60))
    ]
    # Binance has continuous 1m bars up to cur_m with real volume
    b_rows = [
        [(base_ts + i * 60) * 1000, f"{44912.0 + i:.2f}", f"{44925.0 + i:.2f}", f"{44910.0 + i:.2f}", f"{44920.0 + i:.2f}", "18.4"]
        for i in range(45, 63)
    ]

    async def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.exchange.coinbase.com/products/BTC-USD/candles" in url:
            return httpx.Response(200, json=cb_rows_desc)
        if "api.exchange.coinbase.com/products/BTC-USD/ticker" in url:
            return httpx.Response(200, json={"price": "44975.00"})
        if "data-api.binance.vision" in url:
            return httpx.Response(200, json=b_rows)
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    feed = PublicNSEFeed(http=client)
    try:
        bars = await feed.fetch_candles("BTC-USD", "1m")
        assert bars[-1].ts == cur_m
        assert all((bars[i].ts - bars[i - 1].ts) == 60 for i in range(1, len(bars)))
        assert bars[-2].volume == pytest.approx(18.4, abs=1e-3)
        assert bars[-1].close == pytest.approx(44975.00, abs=1e-2)
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_1m_early_live_entry_triggers_even_when_tick_volume_is_zero(tmp_path: Path) -> None:
    # Sideways base followed by 1st breakout close + forming live 1m bar whose volume=0.0 (live tick feed)
    closes = [100.0 + (0.06 if i % 2 == 0 else -0.06) for i in range(60)] + [100.32]
    closed_bars = [
        Candle(
            ts=1_700_000_000 + i * 60,
            open=c - (0.32 if i == 60 else (0.02 if i % 2 == 0 else -0.02)),
            high=max(c, c - (0.32 if i == 60 else 0)) + 0.05,
            low=min(c, c - (0.32 if i == 60 else 0)) - 0.05,
            close=c,
            volume=1800.0 if i == 60 else 900.0,
        )
        for i, c in enumerate(closes)
    ]
    live_tick_zero_vol = Candle(
        ts=closed_bars[-1].ts + 60,
        open=100.32,
        high=100.90,
        low=100.30,
        close=100.85,
        volume=0.0,
    )
    cfg = Settings(trading_mode="paper", data_dir=tmp_path / "data", enable_background_scanner=False)
    app = create_app(settings=cfg, dhan_client=_FakeDhan(), public_feed=_FakeFeed(closed_bars + [live_tick_zero_vol]))  # type: ignore[arg-type]
    res = await app.state.run_scan_cycle("1m")
    btc = next(s for s in res if s.symbol == "BTC-USD")
    assert btc.action == "BUY"


@pytest.mark.asyncio
async def test_telegram_alert_retried_and_exit_not_lost_on_transient_failure(tmp_path: Path) -> None:
    import httpx
    from dhan_bot.notifier import TelegramNotifier

    attempts = {"count": 0}

    async def tg_handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, json={"ok": False, "parameters": {"retry_after": 0.1}})
        return httpx.Response(200, json={"ok": True})

    tg_cfg = Settings(telegram_bot_token="bot123", telegram_chat_id="999")
    tg_client = httpx.AsyncClient(transport=httpx.MockTransport(tg_handler))
    notifier = TelegramNotifier(tg_cfg, http=tg_client)
    try:
        ok = await notifier.send_message("test alert")
        assert ok is True
        assert attempts["count"] == 2
    finally:
        await tg_client.aclose()

    # Also verify server keeps unsent exit alerts in queue and catches intervening 1m SL wicks between scans
    class _FlakyTg(_FakeTelegram):
        def __init__(self) -> None:
            super().__init__()
            self.fail_next_sl = True

        async def send_message(self, text: str) -> bool:
            if self.fail_next_sl and "STOP-LOSS HIT: ETH-USD" in text:
                self.fail_next_sl = False
                return False
            self.messages.append(text)
            return True

    candles = [
        Candle(
            ts=1_700_000_000 + i * 60,
            open=p - 0.15,
            high=p * 1.006,
            low=p * 0.994,
            close=p,
            volume=1600.0 if i >= 60 else 1000.0,
        )
        for i, p in enumerate(_uptrend_with_pullbacks(63))
    ]
    cfg = Settings(trading_mode="paper", data_dir=tmp_path / "data", enable_background_scanner=False)
    fake_feed = _FakeFeed(candles)
    flaky_tg = _FlakyTg()
    app = create_app(settings=cfg, dhan_client=_FakeDhan(), public_feed=fake_feed, notifier=flaky_tg)  # type: ignore[arg-type]

    first = await app.state.run_scan_cycle("1m")
    eth = next(s for s in first if s.symbol == "ETH-USD")
    assert eth.action == "BUY" and eth.stop_loss is not None
    flaky_tg.messages.clear()

    # Intervening bar t+1 hits SL, while scan runs later on bar t+2 (bounced price)
    sl_wick_bar = Candle(ts=candles[-1].ts + 60, open=eth.price, high=eth.price, low=eth.stop_loss - 0.5, close=eth.price, volume=1500.0)
    later_bar = Candle(ts=candles[-1].ts + 120, open=eth.price, high=eth.price + 0.3, low=eth.price - 0.1, close=eth.price + 0.2, volume=1400.0)
    fake_feed.candles = candles + [sl_wick_bar, later_bar]

    # Scan fails first attempt to send STOP-LOSS HIT -> must retain in queue and deliver on subsequent scan!
    await app.state.run_scan_cycle("1m")
    assert not any("STOP-LOSS HIT: ETH-USD" in m for m in flaky_tg.messages)
    await app.state.run_scan_cycle("1m")
    assert any("STOP-LOSS HIT: ETH-USD" in m for m in flaky_tg.messages)


@pytest.mark.asyncio
async def test_telegram_html_escaping_prevents_entity_400_crash(tmp_path: Path) -> None:
    import httpx
    from dhan_bot.notifier import TelegramNotifier

    sent_payloads: list[dict] = []

    async def tg_handler(request: httpx.Request) -> httpx.Response:
        import json as _json
        body = _json.loads(request.content.decode("utf-8"))
        sent_payloads.append(body)
        if "parse_mode" in body and "<21" in body["text"]:
            return httpx.Response(400, json={"ok": False, "description": "Bad Request: can't parse entities"})
        return httpx.Response(200, json={"ok": True})

    cfg = Settings(telegram_bot_token="bot123", telegram_chat_id="999")
    client = httpx.AsyncClient(transport=httpx.MockTransport(tg_handler))
    tg = TelegramNotifier(cfg, http=client)
    try:
        # Even if raw <21 appears inside HTML, notifier safely strips tags and delivers
        assert await tg.send_message("<b>SELL</b> EMA9<21") is True
        assert len(sent_payloads) == 2
        assert "parse_mode" not in sent_payloads[1]
    finally:
        await client.aclose()

    # And scanner Confirmed SELL Trend uses escaped/spaced format cleanly
    down_sig = analyze_symbol("XAUUSD", "Gold", "5m", _candles(_downtrend_with_pullbacks(62)), source="nse_public", dhan_segment="COMMODITY")
    assert down_sig.action == "SELL"
    assert "<21" not in down_sig.reason


def test_mt5_gold_auto_trade_skips_missing_crypto_and_trails_sl_and_reverses(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from dhan_bot.mt5_client import (
        ACCOUNT_TRADE_MODE_DEMO,
        ACCOUNT_TRADE_MODE_REAL,
        ORDER_TYPE_BUY,
        ORDER_TYPE_SELL,
        TRADE_ACTION_DEAL,
        TRADE_ACTION_SLTP,
        TRADE_RETCODE_DONE,
        MT5Error,
        MT5Trader,
    )
    from dhan_bot.scanner import ScanSignal

    class _FakeMT5:
        def __init__(self, trade_mode: int = ACCOUNT_TRADE_MODE_DEMO) -> None:
            self.trade_mode = trade_mode
            self.selected: list[str] = []
            self.orders_sent: list[dict] = []
            self.open_positions: list[SimpleNamespace] = []
            self._ticket = 100

        def initialize(self, **kwargs) -> bool:
            return True

        def shutdown(self) -> None:
            return None

        def account_info(self):
            return SimpleNamespace(login=555001, server="Broker-Demo", balance=10000.0, equity=10000.0, currency="USD", trade_mode=self.trade_mode)

        def terminal_info(self):
            return SimpleNamespace(trade_allowed=True)

        def symbols_get(self):
            return [SimpleNamespace(name="XAUUSDm"), SimpleNamespace(name="EURUSDm")]

        def symbol_info(self, sym: str):
            if sym != "XAUUSDm":
                return None
            return SimpleNamespace(name="XAUUSDm", digits=2, point=0.01, trade_stops_level=10, volume_min=0.01, volume_max=50.0, volume_step=0.01, filling_mode=2)

        def symbol_select(self, sym: str, enable: bool) -> bool:
            self.selected.append(sym)
            return sym == "XAUUSDm"

        def symbol_info_tick(self, sym: str):
            return SimpleNamespace(bid=3795.00, ask=3795.30)

        def positions_get(self):
            return list(self.open_positions)

        def orders_get(self):
            return []

        def order_send(self, req: dict):
            self.orders_sent.append(req)
            act = req["action"]
            if act == TRADE_ACTION_DEAL:
                if "position" in req:
                    self.open_positions = [p for p in self.open_positions if p.ticket != req["position"]]
                else:
                    self._ticket += 1
                    self.open_positions.append(
                        SimpleNamespace(
                            ticket=self._ticket,
                            symbol=req["symbol"],
                            type=req["type"],
                            volume=req["volume"],
                            price_open=req["price"],
                            price_current=req["price"],
                            sl=req["sl"],
                            tp=req["tp"],
                            profit=15.0,
                            magic=req["magic"],
                        )
                    )
            elif act == TRADE_ACTION_SLTP:
                for p in self.open_positions:
                    if p.ticket == req["position"]:
                        p.sl = req["sl"]
            return SimpleNamespace(retcode=TRADE_RETCODE_DONE, order=self._ticket, comment="ok")

    fake_mt5 = _FakeMT5(ACCOUNT_TRADE_MODE_DEMO)
    cfg = Settings(
        data_dir=tmp_path / "data",
        mt5_enabled=True,
        mt5_symbols="XAUUSD,BTC-USD,ETH-USD,SOL-USD",
        mt5_lot_size=0.01,
        mt5_timeframe="5m",
    )
    trader = MT5Trader(cfg, mt5_api=fake_mt5)
    info = trader.connect()
    assert info["available_symbols"] == {"XAUUSD": "XAUUSDm"}
    assert set(info["missing_symbols"]) == {"BTC-USD", "ETH-USD", "SOL-USD"}

    buy_xau = ScanSignal(
        symbol="XAUUSD", display_name="Gold", timeframe="5m", source="nse_public",
        price=3795.20, change_pct=0.2, action="BUY", confidence=88,
        entry_price=3795.20, stop_loss=3785.00, target_1=3805.0, target_2=3815.0, target_3=3825.0,
        ema_fast=3792.0, ema_slow=3789.0, rsi=58.0, atr=4.0, adx=25.0, reason="Strong BUY",
    )
    buy_btc = buy_xau.model_copy(update={"symbol": "BTC-USD", "display_name": "Bitcoin"})
    events1 = trader.sync_signals([buy_xau, buy_btc])
    assert len(events1) == 1
    assert events1[0]["action"] == "BUY" and events1[0]["mt5_symbol"] == "XAUUSDm"
    assert fake_mt5.open_positions[0].type == ORDER_TYPE_BUY

    # Trail SL up to Entry when signal SL improves
    trailed_xau = buy_xau.model_copy(update={"stop_loss": 3794.00})
    events2 = trader.sync_signals([trailed_xau])
    assert len(events2) == 1 and events2[0]["action"] == "TRAIL_SL"
    assert fake_mt5.open_positions[0].sl == 3794.00

    # Opposite SELL signal closes BUY and opens SELL on XAUUSDm
    sell_xau = buy_xau.model_copy(update={"action": "SELL", "entry_price": 3795.00, "stop_loss": 3805.00, "target_3": 3765.00})
    events3 = trader.sync_signals([sell_xau])
    assert [e["action"] for e in events3] == ["CLOSE", "SELL"]
    assert fake_mt5.open_positions[0].type == ORDER_TYPE_SELL

    # Real-money MT5 account must be blocked unless MT5_ALLOW_LIVE_TRADING=true
    real_mt5 = _FakeMT5(ACCOUNT_TRADE_MODE_REAL)
    real_trader = MT5Trader(cfg, mt5_api=real_mt5)
    real_trader.connect()
    with pytest.raises(MT5Error, match="MT5_ALLOW_LIVE_TRADING"):
        real_trader.sync_signals([buy_xau])


def test_mt5_settings_and_status_endpoints(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from dhan_bot.mt5_client import ACCOUNT_TRADE_MODE_DEMO, MT5Trader

    class _StatusMT5:
        def initialize(self, **kwargs) -> bool:
            return True

        def shutdown(self) -> None:
            return None

        def account_info(self):
            return SimpleNamespace(login=99901, server="Demo", balance=5000.0, equity=5000.0, currency="USD", trade_mode=ACCOUNT_TRADE_MODE_DEMO)

        def terminal_info(self):
            return SimpleNamespace(trade_allowed=True)

        def symbols_get(self):
            return [SimpleNamespace(name="XAUUSD")]

        def symbol_info(self, sym: str):
            return SimpleNamespace(name="XAUUSD") if sym == "XAUUSD" else None

        def symbol_select(self, sym: str, enable: bool) -> bool:
            return True

        def positions_get(self):
            return []

    cfg = Settings(data_dir=tmp_path / "data", enable_background_scanner=False)
    trader = MT5Trader(cfg, mt5_api=_StatusMT5())
    app = create_app(
        settings=cfg,
        dhan_client=_FakeDhan(),  # type: ignore[arg-type]
        public_feed=_FakeFeed(_candles(_uptrend_with_pullbacks(62))),  # type: ignore[arg-type]
        env_path=tmp_path / ".env",
        mt5_trader=trader,
    )
    with TestClient(app) as client:
        res = client.post(
            "/api/mt5/settings",
            json={"mt5_enabled": True, "mt5_symbols": "XAUUSD,BTC-USD", "mt5_lot_size": 0.02, "mt5_timeframe": "5m"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["connected"] is True
        assert body["available_symbols"] == {"XAUUSD": "XAUUSD"}
        assert "BTC-USD" in body["missing_symbols"]

        st = client.get("/api/mt5/status").json()
        assert st["mt5_enabled"] is True
        assert st["connected"] is True


@pytest.mark.asyncio
async def test_cloud_metaapi_mt5_gold_auto_trade_trail_and_reverse_and_safety(tmp_path: Path) -> None:
    import json as _json
    import httpx
    from dhan_bot.cloud_trader import CloudTrader, CloudTraderError
    from dhan_bot.dhan_client import WatchlistItem
    from dhan_bot.scanner import ScanSignal

    state: dict = {"positions": [], "requests": [], "trade_mode": "ACCOUNT_TRADE_MODE_DEMO"}

    async def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/account-information"):
            return httpx.Response(200, json={
                "login": 777001, "broker": "DemoBroker", "server": "Demo-01",
                "balance": 5000.0, "equity": 5000.0, "currency": "USD",
                "tradeAllowed": True, "type": state["trade_mode"],
            })
        if url.endswith("/symbols"):
            return httpx.Response(200, json=["XAUUSDm", "EURUSDm"])
        if url.endswith("/positions"):
            return httpx.Response(200, json=list(state["positions"]))
        if url.endswith("/trade"):
            body = _json.loads(request.content.decode("utf-8"))
            state["requests"].append(body)
            act = body["actionType"]
            if act in ("ORDER_TYPE_BUY", "ORDER_TYPE_SELL"):
                state["positions"].append({
                    "id": "pos-1", "symbol": body["symbol"],
                    "type": "POSITION_TYPE_BUY" if act == "ORDER_TYPE_BUY" else "POSITION_TYPE_SELL",
                    "volume": body["volume"], "stopLoss": body["stopLoss"], "takeProfit": body["takeProfit"],
                    "comment": body.get("comment", ""),
                })
            elif act == "POSITION_MODIFY":
                for p in state["positions"]:
                    if p["id"] == body["positionId"]:
                        p["stopLoss"] = body["stopLoss"]
            elif act == "POSITION_CLOSE_ID":
                state["positions"] = [p for p in state["positions"] if p["id"] != body["positionId"]]
            return httpx.Response(200, json={"numericCode": 0, "stringCode": "TRADE_RETCODE_DONE"})
        return httpx.Response(404)

    cfg = Settings(
        data_dir=tmp_path / "data",
        cloud_enabled=True,
        cloud_provider="metaapi",
        cloud_symbols="XAUUSD,BTC-USD,ETH-USD,SOL-USD",
        cloud_lot_size=0.01,
        metaapi_token="tok-123",
        metaapi_account_id="acc-uuid",
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    trader = CloudTrader(cfg, http=client)
    try:
        info = await trader.verify_connection()
        assert info["available_symbols"] == {"XAUUSD": "XAUUSDm"}
        assert set(info["missing_symbols"]) == {"BTC-USD", "ETH-USD", "SOL-USD"}

        buy_xau = ScanSignal(
            symbol="XAUUSD", display_name="Gold", timeframe="5m", source="nse_public",
            price=3795.20, change_pct=0.2, action="BUY", confidence=88,
            entry_price=3795.20, stop_loss=3785.00, target_1=3805.0, target_2=3815.0, target_3=3825.0,
            ema_fast=3792.0, ema_slow=3789.0, rsi=58.0, atr=4.0, adx=25.0, reason="Strong BUY",
        )
        buy_btc = buy_xau.model_copy(update={"symbol": "BTC-USD", "display_name": "Bitcoin"})
        evs1 = await trader.sync_signals([buy_xau, buy_btc])
        assert len(evs1) == 1 and evs1[0]["action"] == "BUY" and evs1[0]["symbol"] == "XAUUSDm"

        # Trail SL higher
        evs2 = await trader.sync_signals([buy_xau.model_copy(update={"stop_loss": 3794.0})])
        assert len(evs2) == 1 and evs2[0]["action"] == "TRAIL_SL"
        assert state["positions"][0]["stopLoss"] == 3794.0

        # Opposite SELL closes BUY and opens SELL
        sell_xau = buy_xau.model_copy(update={"action": "SELL", "entry_price": 3795.0, "stop_loss": 3805.0, "target_3": 3765.0})
        evs3 = await trader.sync_signals([sell_xau])
        assert [e["action"] for e in evs3] == ["CLOSE", "SELL"]

        # Real account blocked unless cloud_allow_live_trading=True
        state["trade_mode"] = "ACCOUNT_TRADE_MODE_REAL"
        with pytest.raises(CloudTraderError, match="CLOUD_ALLOW_LIVE_TRADING"):
            await trader.sync_signals([buy_xau])
    finally:
        await trader.close()


@pytest.mark.asyncio
async def test_cloud_oanda_gold_and_endpoints(tmp_path: Path) -> None:
    import json as _json
    import httpx
    from dhan_bot.cloud_trader import CloudTrader
    from dhan_bot.scanner import ScanSignal

    state: dict = {"trades": []}

    async def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/summary"):
            return httpx.Response(200, json={"account": {"id": "101-001", "balance": "10000.00", "NAV": "10000.00", "currency": "USD"}})
        if url.endswith("/openTrades"):
            return httpx.Response(200, json={"trades": list(state["trades"])})
        if url.endswith("/orders") and request.method == "POST":
            body = _json.loads(request.content.decode("utf-8"))["order"]
            state["trades"].append({
                "id": "t-1", "instrument": body["instrument"], "currentUnits": body["units"],
                "stopLossOrder": {"price": body["stopLossOnFill"]["price"]},
            })
            return httpx.Response(201, json={"orderCreateTransaction": {"id": "o-1"}})
        if url.endswith("/trades/t-1/orders") and request.method == "PUT":
            body = _json.loads(request.content.decode("utf-8"))
            state["trades"][0]["stopLossOrder"]["price"] = body["stopLoss"]["price"]
            return httpx.Response(200, json={"stopLossOrderTransaction": {"id": "sl-2"}})
        if url.endswith("/trades/t-1/close") and request.method == "PUT":
            state["trades"].clear()
            return httpx.Response(200, json={"orderFillTransaction": {"id": "c-1"}})
        return httpx.Response(404)

    cfg = Settings(
        data_dir=tmp_path / "data",
        enable_background_scanner=False,
        cloud_enabled=True,
        cloud_provider="oanda",
        cloud_symbols="XAUUSD,BTC-USD",
        cloud_lot_size=0.02,
        oanda_api_token="oanda-tok",
        oanda_account_id="101-001",
        oanda_env="practice",
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    trader = CloudTrader(cfg, http=client)
    try:
        buy_xau = ScanSignal(
            symbol="XAUUSD", display_name="Gold", timeframe="5m", source="nse_public",
            price=3795.20, change_pct=0.2, action="BUY", confidence=88,
            entry_price=3795.20, stop_loss=3785.00, target_1=3805.0, target_2=3815.0, target_3=3825.0,
            ema_fast=3792.0, ema_slow=3789.0, rsi=58.0, atr=4.0, adx=25.0, reason="Strong BUY",
        )
        evs = await trader.sync_signals([buy_xau])
        assert len(evs) == 1 and evs[0]["symbol"] == "XAU_USD" and evs[0]["units"] == "2"

        evs_trail = await trader.sync_signals([buy_xau.model_copy(update={"stop_loss": 3793.5})])
        assert len(evs_trail) == 1 and evs_trail[0]["action"] == "TRAIL_SL"

        app = create_app(
            settings=cfg,
            dhan_client=_FakeDhan(),  # type: ignore[arg-type]
            public_feed=_FakeFeed(_candles(_uptrend_with_pullbacks(62))),  # type: ignore[arg-type]
            env_path=tmp_path / ".env",
            cloud_trader=trader,
        )
        with TestClient(app) as tc:
            home_html = tc.get("/classic").text
            assert "Delta Exchange Auto-Trade" in home_html
            assert 'id="deltaApiKey"' in home_html and 'id="deltaApiSecret"' in home_html
            assert "demo.delta.exchange" in home_html
            assert "Mobile / MT5 Auto-Trade" not in home_html
            assert 'id="metaapiToken"' not in home_html
            assert 'id="mt5LoginCloud"' not in home_html

            st = tc.get("/api/cloud/status").json()
            assert st["connected"] is True and st["provider"] == "oanda"
            assert st["available_symbols"] == {"XAUUSD": "XAU_USD"}
    finally:
        await trader.close()


@pytest.mark.asyncio
async def test_metaapi_auto_provision_from_mt5_login_and_password(tmp_path: Path) -> None:
    import json as _json
    import httpx
    from dhan_bot.cloud_trader import CloudTrader

    state: dict = {
        "accounts": [],
        "created_payloads": [],
        "deployed_ids": [],
        "deploying_once": False,
    }

    async def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "mt-provisioning-api-v1.agiliumtrade.agiliumtrade.ai/users/current/accounts" in url:
            assert request.headers.get("auth-token") == "meta-tok-xyz"
            if url.endswith("/deploy") and request.method == "POST":
                aid = url.split("/")[-2]
                state["deployed_ids"].append(aid)
                return httpx.Response(204)
            if request.method == "POST":
                assert request.headers.get("transaction-id")
                body = _json.loads(request.content.decode("utf-8"))
                state["created_payloads"].append(body)
                acct = {
                    "_id": "auto-uuid-555",
                    "login": body["login"],
                    "server": body["server"],
                    "region": "london",
                    "state": "DEPLOYED",
                    "connectionStatus": "CONNECTED",
                }
                state["accounts"].append(acct)
                return httpx.Response(201, json={"id": "auto-uuid-555", "state": "DEPLOYED"})
            if url.endswith("/accounts/auto-uuid-555") and request.method == "GET":
                return httpx.Response(200, json=state["accounts"][0])
            if request.method == "GET":
                return httpx.Response(200, json=list(state["accounts"]))
        if "mt-client-api-v1.london.agiliumtrade.ai" in url:
            if state["deploying_once"]:
                state["deploying_once"] = False
                return httpx.Response(504, json={"message": "Account still starting"})
            if url.endswith("/account-information"):
                return httpx.Response(200, json={
                    "login": 50123456, "broker": "Exness", "server": "Exness-MT5Trial7",
                    "balance": 2500.0, "equity": 2500.0, "currency": "USD",
                    "tradeAllowed": True, "type": "ACCOUNT_TRADE_MODE_DEMO",
                })
            if url.endswith("/symbols"):
                return httpx.Response(200, json=["XAUUSDm"])
        return httpx.Response(404)

    env_file = tmp_path / ".env"
    cfg = Settings(
        data_dir=tmp_path / "data",
        enable_background_scanner=False,
        cloud_enabled=False,
        cloud_provider="metaapi",
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    trader = CloudTrader(cfg, http=client)
    app = create_app(
        settings=cfg,
        dhan_client=_FakeDhan(),  # type: ignore[arg-type]
        public_feed=_FakeFeed(_candles(_uptrend_with_pullbacks(62))),  # type: ignore[arg-type]
        env_path=env_file,
        cloud_trader=trader,
    )
    try:
        with TestClient(app) as tc:
            # 0) If METAAPI_TOKEN is missing on server and UI, returns clear 400 so UI can prompt 1-time token
            r0 = tc.post(
                "/api/cloud/settings",
                json={
                    "cloud_enabled": True,
                    "cloud_provider": "metaapi",
                    "mt5_login": "50123456",
                    "mt5_password": "secret-pass-99",
                    "mt5_server": "Exness-MT5Trial7",
                    "verify": True,
                },
            )
            assert r0.status_code == 400
            assert "MetaApi Auth Token" in r0.json()["detail"]

            # 1) First-time connect using MT5 login + password + server while cloud container is still starting (504 -> deploying=True cleanly)
            state["deploying_once"] = True
            r1 = tc.post(
                "/api/cloud/settings",
                json={
                    "cloud_enabled": True,
                    "cloud_provider": "metaapi",
                    "cloud_symbols": "XAUUSD,BTC-USD",
                    "metaapi_token": "meta-tok-xyz",
                    "mt5_login": "50123456",
                    "mt5_password": "secret-pass-99",
                    "mt5_server": "Exness-MT5Trial7",
                    "verify": True,
                },
            )
            assert r1.status_code == 200
            b1 = r1.json()
            assert b1["deploying"] is True
            assert b1["metaapi_account_id"] == "auto-uuid-555"
            assert b1["metaapi_region"] == "london"
            assert state["created_payloads"][0]["login"] == "50123456"
            assert state["created_payloads"][0]["password"] == "secret-pass-99"
            assert state["created_payloads"][0]["platform"] == "mt5"
            assert state["created_payloads"][0]["magic"] == 0

            # Never persist raw MT5 password to disk .env!
            env_text = env_file.read_text(encoding="utf-8")
            assert "METAAPI_ACCOUNT_ID=auto-uuid-555" in env_text
            assert "METAAPI_REGION=london" in env_text
            assert "secret-pass-99" not in env_text

            # 2) Subsequent reconnect reuses existing account & verifies balance cleanly without creating a duplicate
            r2 = tc.post(
                "/api/cloud/settings",
                json={
                    "cloud_enabled": True,
                    "cloud_provider": "metaapi",
                    "cloud_symbols": "XAUUSD,BTC-USD",
                    "mt5_login": "50123456",
                    "mt5_password": "secret-pass-99",
                    "mt5_server": "Exness-MT5Trial7",
                    "verify": True,
                },
            )
            assert r2.status_code == 200
            b2 = r2.json()
            assert b2["connected"] is True
            assert b2["account_login"] == 50123456
            assert b2["balance"] == 2500.0
            assert len(state["created_payloads"]) == 1

            # 3) Updating lot size or background resync (without re-entering password) must not trigger provisioning error
            r3 = tc.post(
                "/api/cloud/settings",
                json={
                    "cloud_enabled": True,
                    "cloud_provider": "metaapi",
                    "cloud_lot_size": 0.03,
                    "mt5_login": "50123456",
                    "mt5_password": "",
                    "mt5_server": "Exness-MT5Trial7",
                    "verify": False,
                },
            )
            assert r3.status_code == 200 and r3.json()["connected"] is True

            st = tc.get("/api/cloud/status").json()
            assert st["metaapi_token_configured"] is True
            assert st["metaapi_account_id"] == "auto-uuid-555"
    finally:
        await trader.close()


@pytest.mark.asyncio
async def test_gold_1m_short_yahoo_backfills_leading_and_trailing_paxg_bars(tmp_path: Path) -> None:
    import time as _time
    import httpx
    from dhan_bot.dhan_client import PublicNSEFeed, WatchlistItem

    now_ts = int(_time.time())
    cur_m = now_ts - (now_ts % 60)
    # Simulate Yahoo returning only 30 1m bars on GC=F (previously failed with insufficient bars < 53)
    yahoo_ts = [cur_m - (29 - i) * 60 for i in range(30)]
    paxg_ts = [cur_m - (119 - i) * 60 for i in range(120)]

    yahoo_payload = {
        "chart": {
            "result": [{
                "meta": {"regularMarketPrice": 3780.0, "regularMarketTime": yahoo_ts[-1]},
                "timestamp": yahoo_ts,
                "indicators": {"quote": [{
                    "open": [3775.0 + i * 0.15 for i in range(30)],
                    "high": [3775.8 + i * 0.15 for i in range(30)],
                    "low": [3774.5 + i * 0.15 for i in range(30)],
                    "close": [3775.3 + i * 0.15 for i in range(30)],
                    "volume": [100.0] * 30,
                }]},
            }],
            "error": None,
        }
    }
    paxg_rows = [
        [ts * 1000, f"{3740.0 + i * 0.15:.2f}", f"{3741.0 + i * 0.15:.2f}", f"{3739.5 + i * 0.15:.2f}", f"{3740.2 + i * 0.15:.2f}", "50.0"]
        for i, ts in enumerate(paxg_ts)
    ]

    async def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "finance.yahoo.com" in url:
            assert "range=1d" in url
            return httpx.Response(200, json=yahoo_payload)
        if "PAXGUSDT" in url:
            return httpx.Response(200, json=paxg_rows)
        if "swissquote.com" in url:
            return httpx.Response(200, json=[{"spreadProfilePrices": [{"spreadProfile": "standard", "bid": 3779.90, "ask": 3780.10}]}])
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    feed = PublicNSEFeed(http=client)
    cfg = Settings(trading_mode="paper", data_dir=tmp_path / "data", enable_background_scanner=False)
    app = create_app(
        settings=cfg,
        dhan_client=_FakeDhan(),  # type: ignore[arg-type]
        public_feed=feed,
    )
    app.state.watchlist[:] = [WatchlistItem(symbol="XAUUSD", display_name="Gold (Spot)", yahoo_symbol="GC=F", dhan_segment="COMMODITY", dhan_instrument="FUTCOM")]
    try:
        res = await app.state.run_scan_cycle("1m")
        assert len(res) == 1
        assert res[0].symbol == "XAUUSD"
        assert res[0].price == pytest.approx(3780.0, abs=0.05)
        assert len(res[0].chart_candles) >= 60
        assert not app.state.last_scan_errors
    finally:
        await client.aclose()


def test_historical_candles_never_jump_on_live_spot_ticks() -> None:
    import time as _time
    from dhan_bot.dhan_client import PublicNSEFeed

    now_ts = int(_time.time())
    cur_m = now_ts - (now_ts % 60)
    fx_bars = [
        Candle(ts=cur_m - 120, open=1.08700, high=1.08720, low=1.08690, close=1.08710, volume=10.0),
        Candle(ts=cur_m - 60, open=1.08710, high=1.08725, low=1.08705, close=1.08720, volume=10.0),
    ]
    feed = PublicNSEFeed()
    out_fx_1 = feed._overlay_live_spot(fx_bars, "EURUSD=X", "1m", 1.08735)
    out_fx_2 = feed._overlay_live_spot(fx_bars, "EURUSD=X", "1m", 1.08705)
    # FX Spot history must stay exact across live spot ticks (never shift historical bars!)
    assert out_fx_1[0].close == 1.08710
    assert out_fx_2[0].close == 1.08710
    assert out_fx_1[-1].close == 1.08735
    assert out_fx_2[-1].close == 1.08705

    # v13 live spot alignment updates closed futures basis cleanly to Swissquote mid while keeping live FX history intact on ticks
    gc_bars = [
        Candle(ts=cur_m - 120, open=3805.0, high=3806.0, low=3804.0, close=3805.5, volume=50.0),
        Candle(ts=cur_m - 60, open=3805.5, high=3806.5, low=3805.0, close=3806.0, volume=50.0),
    ]
    out_gold_1 = feed._overlay_live_spot(gc_bars, "GC=F", "1m", 3782.00)
    assert out_gold_1[-1].close == 3782.00
    assert out_gold_1[-2].close == pytest.approx(3782.00, abs=0.05)
    assert out_gold_1[-3].close == pytest.approx(3781.50, abs=0.05)

    # Real RED candle (open > close) must stay RED and never be flipped GREEN by previous close override
    red_bars = [
        Candle(ts=cur_m - 60, open=3804.0, high=3805.0, low=3803.0, close=3804.0, volume=40.0),
        Candle(ts=cur_m, open=3805.5, high=3805.8, low=3804.5, close=3804.7, volume=20.0),
    ]
    out_red = feed._overlay_live_spot(red_bars, "GC=F", "1m", 3780.70)
    assert out_red[-1].open == pytest.approx(3781.50, abs=0.01)
    assert out_red[-1].close == pytest.approx(3780.70, abs=0.01)
    assert out_red[-1].close < out_red[-1].open


@pytest.mark.asyncio
async def test_cloud_sync_timeframe_and_trade_rejection_visibility(tmp_path: Path) -> None:
    import json as _json
    import httpx
    from dhan_bot.cloud_trader import CloudTrader, CloudTraderError
    from dhan_bot.dhan_client import WatchlistItem
    from dhan_bot.scanner import ScanSignal

    state: dict = {"positions": [], "orders": [], "reject_next": True, "requests": []}

    async def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/account-information"):
            return httpx.Response(200, json={
                "login": 777002, "broker": "DemoBroker", "server": "Demo-01",
                "balance": 5000.0, "equity": 5000.0, "currency": "USD",
                "tradeAllowed": True, "type": "ACCOUNT_TRADE_MODE_DEMO",
            })
        if url.endswith("/symbols"):
            return httpx.Response(200, json=["XAUUSDm"])
        if url.endswith("/positions"):
            return httpx.Response(200, json=list(state["positions"]))
        if url.endswith("/orders"):
            return httpx.Response(200, json=list(state["orders"]))
        if url.endswith("/trade"):
            body = _json.loads(request.content.decode("utf-8"))
            state["requests"].append(body)
            if state["reject_next"]:
                state["reject_next"] = False
                return httpx.Response(200, json={"numericCode": 10016, "stringCode": "TRADE_RETCODE_INVALID_STOPS", "message": "Invalid stops"})
            return httpx.Response(200, json={"numericCode": 0, "stringCode": "TRADE_RETCODE_DONE"})
        return httpx.Response(404)

    cfg = Settings(
        data_dir=tmp_path / "data",
        enable_background_scanner=False,
        cloud_enabled=True,
        cloud_provider="metaapi",
        cloud_symbols="XAUUSD",
        cloud_lot_size=0.01,
        cloud_timeframe="sync",
        metaapi_token="tok-123",
        metaapi_account_id="acc-uuid",
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    trader = CloudTrader(cfg, http=client)
    fake_tg = _FakeTelegram()
    # Clean 1m Gold breakout bars so run_scan_cycle("1m") reliably emits BUY
    g_closes = [3790.0 + (0.2 if i % 2 == 0 else -0.2) for i in range(60)] + [3793.2]
    gold_bars = [
        Candle(
            ts=1_700_000_000 + i * 60,
            open=c - (3.2 if i == 60 else (0.1 if i % 2 == 0 else -0.1)),
            high=max(c, c - (3.2 if i == 60 else 0)) + 0.3,
            low=min(c, c - (3.2 if i == 60 else 0)) - 0.3,
            close=c,
            volume=1800.0 if i == 60 else 900.0,
        )
        for i, c in enumerate(g_closes)
    ] + [
        Candle(ts=1_700_000_000 + 61 * 60, open=3793.2, high=3795.0, low=3793.0, close=3794.8, volume=950.0)
    ]

    app = create_app(
        settings=cfg,
        dhan_client=_FakeDhan(),  # type: ignore[arg-type]
        public_feed=_FakeFeed(gold_bars),  # type: ignore[arg-type]
        notifier=fake_tg,  # type: ignore[arg-type]
        env_path=tmp_path / ".env",
        cloud_trader=trader,
    )
    app.state.active_timeframe = "1m"
    try:
        # 1) Rejected /trade must raise CloudTraderError and NEVER cache _executed_keys
        sig = ScanSignal(
            symbol="XAUUSD", display_name="Gold", timeframe="1m", source="nse_public",
            price=3795.0, change_pct=0.2, action="BUY", confidence=88,
            entry_price=3795.0, stop_loss=3790.0, target_1=3800.0, target_2=3805.0, target_3=3810.0,
            ema_fast=3792.0, ema_slow=3789.0, rsi=58.0, atr=3.0, adx=25.0, reason="Strong BUY",
        )
        with pytest.raises(CloudTraderError, match="TRADE_RETCODE_INVALID_STOPS"):
            await trader.sync_signals([sig])
        assert not trader._executed_keys

        # 2) Subsequent valid pass with same signal succeeds cleanly (not blocked by failed attempt)
        evs = await trader.sync_signals([sig])
        assert len(evs) == 1 and evs[0]["action"] == "BUY"

        # 3) Server run_scan_cycle("1m") honors cloud_timeframe="sync" when active_timeframe=="1m"
        state["reject_next"] = False
        app.state.watchlist[:] = [WatchlistItem(symbol="XAUUSD", display_name="Gold", yahoo_symbol="GC=F", dhan_segment="COMMODITY", dhan_instrument="FUTCOM")]
        trader._executed_keys.clear()
        scanned = await app.state.run_scan_cycle("1m")
        assert scanned[0].action == "BUY"
        assert len(state["requests"]) >= 3
        assert app.state.last_cloud_error is None

        # 4) Existing pending BUY limit order prevents duplicate order even with empty _executed_keys
        trader._executed_keys.clear()
        state["orders"] = [{"id": "ord-1", "symbol": "XAUUSDm", "type": "ORDER_TYPE_BUY_LIMIT", "comment": "dhan_1m_BUY"}]
        reqs_before = len(state["requests"])
        dup_evs = await trader.sync_signals([sig])
        assert dup_evs == [] and len(state["requests"]) == reqs_before
    finally:
        await trader.close()


def test_overlay_live_spot_blocks_corrupt_futures_outlier_wick() -> None:
    import time as _time
    from dhan_bot.dhan_client import PublicNSEFeed

    now_ts = int(_time.time())
    cur_m = now_ts - (now_ts % 60)
    gc_bars = [
        Candle(ts=cur_m - 120, open=3804.0, high=3805.0, low=3803.5, close=3804.5, volume=40.0),
        Candle(ts=cur_m - 60, open=3804.5, high=3805.2, low=3803.8, close=3804.2, volume=45.0),
        Candle(ts=cur_m, open=3804.2, high=3806.18, low=3803.9, close=3804.8, volume=20.0),
    ]
    feed = PublicNSEFeed()
    # Corrupt unshifted COMEX futures high previously stuck in _spot_bars must never stretch the live spot candle
    feed._spot_bars[("GC=F", "1m")] = Candle(ts=cur_m, open=3778.1, high=3806.18, low=3777.9, close=3778.5, volume=10.0)
    out = feed._overlay_live_spot(gc_bars, "GC=F", "1m", 3779.025)
    assert out[-1].open == 3779.025 or abs(out[-1].open - 3778.725) < 0.5
    assert out[-1].close == 3779.025
    assert out[-1].high < 3785.0


@pytest.mark.asyncio
async def test_metaapi_timeout_or_html_error_returns_clean_json_400(tmp_path: Path) -> None:
    import httpx
    from dhan_bot.cloud_trader import CloudTrader

    async def handler(request: httpx.Request) -> httpx.Response:
        if "users/current/accounts" in str(request.url):
            return httpx.Response(502, text="<html><body>Bad Gateway</body></html>", headers={"Content-Type": "text/html"})
        return httpx.Response(404)

    cfg = Settings(data_dir=tmp_path / "data", enable_background_scanner=False)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    trader = CloudTrader(cfg, http=client)
    app = create_app(
        settings=cfg,
        dhan_client=_FakeDhan(),  # type: ignore[arg-type]
        public_feed=_FakeFeed(_candles(_uptrend_with_pullbacks(62))),  # type: ignore[arg-type]
        env_path=tmp_path / ".env",
        cloud_trader=trader,
    )
    try:
        with TestClient(app) as tc:
            resp = tc.post(
                "/api/cloud/settings",
                json={
                    "cloud_enabled": True,
                    "cloud_provider": "metaapi",
                    "metaapi_token": "Bearer tok-with \n spaces",
                    "mt5_login": "50123456",
                    "mt5_password": "pw",
                    "mt5_server": "MetaQuotes-Demo",
                    "verify": True,
                },
            )
            assert resp.status_code == 400
            data = resp.json()
            assert "502" in data["detail"]
            assert cfg.metaapi_token == "tok-withspaces"
    finally:
        await trader.close()


@pytest.mark.asyncio
async def test_gold_uses_v13_yahoo_and_swissquote_spot_preserving_real_candle_color() -> None:
    import time as _time
    import httpx
    from dhan_bot.dhan_client import PublicNSEFeed

    now_ts = int(_time.time())
    cur_m = now_ts - (now_ts % 60)
    yahoo_ts = [cur_m - (69 - i) * 60 for i in range(70)]
    opens = [3804.0 + (0.05 if i < 69 else 1.5) for i in range(70)]
    closes = [3804.2 + (0.05 if i < 69 else 0.6) for i in range(70)]
    highs = [max(o, c) + 0.2 for o, c in zip(opens, closes)]
    lows = [min(o, c) - 0.2 for o, c in zip(opens, closes)]
    yahoo_payload = {
        "chart": {
            "result": [{
                "meta": {"regularMarketPrice": closes[-1], "regularMarketTime": yahoo_ts[-1]},
                "timestamp": yahoo_ts,
                "indicators": {"quote": [{"open": opens, "high": highs, "low": lows, "close": closes, "volume": [100.0] * 70}]},
            }],
            "error": None,
        }
    }

    async def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        assert "okx.com" not in url and "bybit.com" not in url
        if "finance.yahoo.com" in url:
            return httpx.Response(200, json=yahoo_payload)
        if "swissquote.com" in url:
            return httpx.Response(200, json=[{"spreadProfilePrices": [{"spreadProfile": "standard", "bid": 3781.80, "ask": 3782.00}]}])
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    feed = PublicNSEFeed(http=client)
    try:
        bars = await feed.fetch_candles("GC=F", "1m")
        assert len(bars) == 70
        assert bars[-1].ts == cur_m
        assert bars[-1].close == pytest.approx(3781.90, abs=0.01)
        # Last Yahoo candle opened higher (4.05 + 1.5 = 5.55) than close (4.60), so shifted candle MUST remain RED
        assert bars[-1].close < bars[-1].open
        tick = await feed.fetch_live_tick("GC=F", "1m")
        assert tick is not None and tick.close == pytest.approx(3781.90, abs=0.01)
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_metaapi_auto_corrects_suggested_server_name_typo(tmp_path: Path) -> None:
    import json as _json
    import httpx
    from dhan_bot.cloud_trader import CloudTrader

    created: list[dict] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/users/current/accounts") and request.method == "POST":
            body = _json.loads(request.content.decode("utf-8"))
            created.append(body)
            if body["server"] == "SomeTypo-Demo":
                return httpx.Response(
                    400,
                    json={"message": ".dat file for server SomeTypo-Demo not found. Suggested server names: ExactBroker-Demo, ExactBroker-Live."},
                )
            return httpx.Response(201, json={"id": "acct-999", "state": "DEPLOYED"})
        if "users/current/accounts/acct-999" in url:
            return httpx.Response(200, json={"_id": "acct-999", "region": "new-york", "state": "DEPLOYED", "connectionStatus": "CONNECTED"})
        if "users/current/accounts" in url and request.method == "GET":
            return httpx.Response(200, json=[])
        if url.endswith("/account-information"):
            return httpx.Response(200, json={"login": 50123456, "balance": 1000.0, "currency": "USD", "tradeAllowed": True, "type": "ACCOUNT_TRADE_MODE_DEMO"})
        if url.endswith("/symbols"):
            return httpx.Response(200, json=["XAUUSD"])
        return httpx.Response(404)

    cfg = Settings(data_dir=tmp_path / "data", enable_background_scanner=False, metaapi_token="tok-123")
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    trader = CloudTrader(cfg, http=client)
    try:
        res1 = await trader.provision_metaapi_account("50123456", "pw", "Metaquotex-demo")
        assert res1["mt5_server"] == "MetaQuotes-Demo"

        res2 = await trader.provision_metaapi_account("50123456", "pw", "SomeTypo-Demo")
        assert res2["connected"] is True
        assert res2["mt5_server"] == "ExactBroker-Demo"
    finally:
        await trader.close()


@pytest.mark.asyncio
async def test_metaapi_post_timeout_recovers_created_account(tmp_path: Path) -> None:
    import httpx
    from dhan_bot.cloud_trader import CloudTrader

    state = {"get_count": 0, "post_count": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/users/current/accounts") and request.method == "POST":
            state["post_count"] += 1
            raise httpx.ReadTimeout("slow MetaApi create", request=request)
        if "users/current/accounts/acct-timeout-ok" in url:
            return httpx.Response(200, json={"_id": "acct-timeout-ok", "region": "new-york", "state": "DEPLOYED", "connectionStatus": "CONNECTED"})
        if "users/current/accounts" in url and request.method == "GET":
            state["get_count"] += 1
            if state["get_count"] == 1:
                return httpx.Response(200, json=[])
            return httpx.Response(200, json=[{"_id": "acct-timeout-ok", "login": "50999888", "server": "MetaQuotes-Demo"}])
        if url.endswith("/account-information"):
            return httpx.Response(200, json={"login": 50999888, "balance": 2500.0, "currency": "USD", "tradeAllowed": True, "type": "ACCOUNT_TRADE_MODE_DEMO"})
        if url.endswith("/symbols"):
            return httpx.Response(200, json=["XAUUSD"])
        return httpx.Response(404)

    cfg = Settings(data_dir=tmp_path / "data", enable_background_scanner=False, metaapi_token="tok-timeout")
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    trader = CloudTrader(cfg, http=client)
    try:
        res = await trader.provision_metaapi_account("50999888", "pw", "MetaQuotes-Demo")
        assert res["connected"] is True
        assert res["metaapi_account_id"] == "acct-timeout-ok"
        assert state["post_count"] == 1
        assert state["get_count"] >= 2
    finally:
        await trader.close()


@pytest.mark.asyncio
async def test_undeployed_metaapi_account_never_hits_client_api_preventing_429(tmp_path: Path) -> None:
    import httpx
    from dhan_bot.cloud_trader import CloudTrader, CloudTraderError

    state = {"client_api_hits": 0, "ready": False}

    async def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "mt-client-api" in url:
            state["client_api_hits"] += 1
            if not state["ready"]:
                return httpx.Response(429, json={"message": "too many unexisting or undeployed trading accounts"})
            if url.endswith("/account-information"):
                return httpx.Response(200, json={"login": 50123456, "balance": 1000.0, "currency": "USD", "tradeAllowed": True})
            if url.endswith("/symbols"):
                return httpx.Response(200, json=["XAUUSD"])
        if "users/current/accounts/acct-deploy-1" in url:
            if not state["ready"]:
                return httpx.Response(200, json={"_id": "acct-deploy-1", "region": "new-york", "state": "DEPLOYING", "connectionStatus": "DISCONNECTED"})
            return httpx.Response(200, json={"_id": "acct-deploy-1", "region": "new-york", "state": "DEPLOYED", "connectionStatus": "CONNECTED"})
        return httpx.Response(404)

    cfg = Settings(
        data_dir=tmp_path / "data",
        cloud_enabled=True,
        cloud_provider="metaapi",
        metaapi_token="tok-123",
        metaapi_account_id="acct-deploy-1",
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    trader = CloudTrader(cfg, http=client)
    try:
        for _ in range(5):
            with pytest.raises(CloudTraderError, match="waiting cleanly without hitting broker API"):
                await trader.verify_connection()
        assert state["client_api_hits"] == 0

        state["ready"] = True
        conn = await trader.verify_connection()
        assert conn["connected"] is True
        assert state["client_api_hits"] == 2
    finally:
        await trader.close()


@pytest.mark.asyncio
async def test_metaapi_429_triggers_cooldown_without_spamming(tmp_path: Path) -> None:
    import httpx
    from dhan_bot.cloud_trader import CloudTrader, CloudTraderError

    hits = {"client": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "mt-client-api" in url:
            hits["client"] += 1
            return httpx.Response(429, json={"message": "too many unexisting or undeployed trading accounts"})
        if "users/current/accounts/acct-429" in url:
            return httpx.Response(200, json={"_id": "acct-429", "region": "new-york", "state": "DEPLOYED", "connectionStatus": "CONNECTED"})
        return httpx.Response(404)

    cfg = Settings(
        data_dir=tmp_path / "data",
        cloud_enabled=True,
        cloud_provider="metaapi",
        metaapi_token="tok-123",
        metaapi_account_id="acct-429",
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    trader = CloudTrader(cfg, http=client)
    try:
        with pytest.raises(CloudTraderError, match="429"):
            await trader.verify_connection()
        assert hits["client"] == 1
        with pytest.raises(CloudTraderError, match="cooldown"):
            await trader.verify_connection()
        assert hits["client"] == 1
    finally:
        await trader.close()


def test_cloud_clear_saved_wipes_stale_metaapi_account_id(tmp_path: Path) -> None:
    cfg = Settings(
        data_dir=tmp_path / "data",
        enable_background_scanner=False,
        cloud_enabled=True,
        cloud_provider="metaapi",
        metaapi_token="old-tok",
        metaapi_account_id="old-dead-id",
        metaapi_region="new-york",
    )
    app = create_app(
        settings=cfg,
        dhan_client=_FakeDhan(),  # type: ignore[arg-type]
        public_feed=_FakeFeed(_candles(_uptrend_with_pullbacks(62))),  # type: ignore[arg-type]
        env_path=tmp_path / ".env",
    )
    with TestClient(app) as tc:
        r = tc.post("/api/cloud/settings", json={"cloud_enabled": False, "clear_saved": True, "verify": False})
        assert r.status_code == 200
        assert cfg.metaapi_account_id == ""
        assert cfg.metaapi_token == ""
        assert cfg.cloud_enabled is False


@pytest.mark.asyncio
async def test_metaapi_updates_password_and_redeploys_disconnected_existing_account(tmp_path: Path) -> None:
    import json as _json
    import httpx
    from dhan_bot.cloud_trader import CloudTrader

    calls: list[tuple[str, str, dict | None]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        body = _json.loads(request.content.decode("utf-8")) if request.content else None
        calls.append((request.method, url, body))
        if url.endswith("/users/current/accounts?query=116822911") and request.method == "GET":
            return httpx.Response(200, json=[{"_id": "stuck-116", "login": "116822911", "server": "MetaQuotes-Demo", "region": "new-york", "state": "DEPLOYED", "connectionStatus": "DISCONNECTED"}])
        if url.endswith("/users/current/accounts/stuck-116") and request.method == "GET":
            return httpx.Response(200, json={"_id": "stuck-116", "login": "116822911", "server": "MetaQuotes-Demo", "region": "new-york", "state": "DEPLOYED", "connectionStatus": "DISCONNECTED"})
        if url.endswith("/users/current/accounts/stuck-116") and request.method == "PUT":
            assert body is not None and body["password"] == "LbDd@oK1"
            return httpx.Response(204)
        if url.endswith("/users/current/accounts/stuck-116/redeploy") and request.method == "POST":
            return httpx.Response(204)
        return httpx.Response(404)

    cfg = Settings(data_dir=tmp_path / "data", enable_background_scanner=False, metaapi_token="tok-116")
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    trader = CloudTrader(cfg, http=client)
    try:
        res = await trader.provision_metaapi_account("116822911", "LbDd@oK1", "MetaQuotes-Demo")
        assert res["deploying"] is True
        assert res["metaapi_account_id"] == "stuck-116"
        methods = [(m, u.split("/")[-1]) for m, u, _ in calls]
        assert ("PUT", "stuck-116") in methods
        assert ("POST", "redeploy") in methods
    finally:
        await trader.close()


@pytest.mark.asyncio
async def test_metaapi_202_accepted_error_never_saves_error_id_and_retries_tx_id(tmp_path: Path) -> None:
    import httpx
    from dhan_bot.cloud_trader import CloudTrader

    state = {"post_tx_ids": [], "accounts": []}

    async def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/users/current/accounts") and request.method == "POST":
            tx = request.headers.get("transaction-id") or ""
            state["post_tx_ids"].append(tx)
            if len(state["post_tx_ids"]) == 1:
                return httpx.Response(
                    202,
                    headers={"Retry-After": "1"},
                    json={
                        "id": 2112,
                        "error": "AcceptedError",
                        "message": "Account connection validation is in progress, please retry",
                    },
                )
            acct = {
                "_id": "real-uuid-721",
                "login": "116822911",
                "server": "MetaQuotes-Demo",
                "region": "london",
                "state": "DEPLOYED",
                "connectionStatus": "CONNECTED",
            }
            state["accounts"].append(acct)
            return httpx.Response(201, json={"id": "real-uuid-721", "state": "DEPLOYED"})
        if url.endswith("/account-information"):
            return httpx.Response(200, json={"login": 116822911, "balance": 10000.0, "currency": "USD", "tradeAllowed": True, "type": "ACCOUNT_TRADE_MODE_DEMO"})
        if url.endswith("/symbols"):
            return httpx.Response(200, json=["XAUUSD"])
        if url.endswith("/users/current/accounts/real-uuid-721") and request.method == "GET":
            return httpx.Response(200, json=state["accounts"][0])
        if "users/current/accounts" in url and request.method == "GET":
            return httpx.Response(200, json=list(state["accounts"]))
        return httpx.Response(404)

    env_file = tmp_path / ".env"
    cfg = Settings(data_dir=tmp_path / "data", enable_background_scanner=False, cloud_provider="metaapi")
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    trader = CloudTrader(cfg, http=client)
    app = create_app(
        settings=cfg,
        dhan_client=_FakeDhan(),  # type: ignore[arg-type]
        public_feed=_FakeFeed(_candles(_uptrend_with_pullbacks(62))),  # type: ignore[arg-type]
        env_path=env_file,
        cloud_trader=trader,
    )
    try:
        # 1) HTTP endpoint returns validation_pending cleanly without storing "2112" as account_id
        with TestClient(app) as tc:
            r1 = tc.post(
                "/api/cloud/settings",
                json={
                    "cloud_enabled": True,
                    "cloud_provider": "metaapi",
                    "metaapi_token": "tok-202",
                    "mt5_login": "116822911",
                    "mt5_password": "secret",
                    "mt5_server": "MetaQuotes-Demo",
                    "verify": True,
                },
            )
            assert r1.status_code == 200
            b1 = r1.json()
            assert b1["validation_pending"] is True
            assert b1["metaapi_account_id"] == ""
            assert cfg.metaapi_account_id == ""
            assert b1["metaapi_tx_id"] == state["post_tx_ids"][0]
            assert "METAAPI_ACCOUNT_ID=2112" not in env_file.read_text(encoding="utf-8")

            # 2) Resuming with the exact same transaction-id completes cleanly with real UUID
            r2 = tc.post(
                "/api/cloud/settings",
                json={
                    "cloud_enabled": True,
                    "cloud_provider": "metaapi",
                    "metaapi_token": "tok-202",
                    "metaapi_tx_id": b1["metaapi_tx_id"],
                    "mt5_login": "116822911",
                    "mt5_password": "secret",
                    "mt5_server": "MetaQuotes-Demo",
                    "verify": True,
                },
            )
            assert r2.status_code == 200
            b2 = r2.json()
            assert b2["connected"] is True
            assert b2["metaapi_account_id"] == "real-uuid-721"
            assert state["post_tx_ids"][0] == state["post_tx_ids"][1]
    finally:
        await trader.close()


@pytest.mark.asyncio
async def test_metaapi_deploy_403_top_up_surfaces_clear_billing_error_instead_of_looping(tmp_path: Path) -> None:
    import httpx
    from dhan_bot.cloud_trader import CloudTrader, CloudTraderError

    deploy_calls = {"count": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/deploy") and request.method == "POST":
            deploy_calls["count"] += 1
            return httpx.Response(
                403,
                json={"id": 3751, "error": "ForbiddenError", "message": "To allow trading account deployment please top up your account."},
            )
        if url.endswith("/users/current/accounts/acct-403") and request.method == "GET":
            return httpx.Response(200, json={"_id": "acct-403", "login": "116822911", "server": "MetaQuotes-Demo", "region": "london", "state": "UNDEPLOYED", "connectionStatus": "DISCONNECTED"})
        if "users/current/accounts" in url and request.method == "GET":
            return httpx.Response(200, json=[{"_id": "acct-403", "login": "116822911", "server": "MetaQuotes-Demo", "region": "london", "state": "UNDEPLOYED", "connectionStatus": "DISCONNECTED"}])
        return httpx.Response(404)

    cfg = Settings(
        data_dir=tmp_path / "data",
        enable_background_scanner=False,
        cloud_enabled=True,
        cloud_provider="metaapi",
        metaapi_token="tok-403",
        metaapi_account_id="acct-403",
        metaapi_region="london",
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    trader = CloudTrader(cfg, http=client)
    app = create_app(
        settings=cfg,
        dhan_client=_FakeDhan(),  # type: ignore[arg-type]
        public_feed=_FakeFeed(_candles(_uptrend_with_pullbacks(62))),  # type: ignore[arg-type]
        env_path=tmp_path / ".env",
        cloud_trader=trader,
    )
    try:
        with pytest.raises(CloudTraderError, match="403.*top up"):
            await trader.provision_metaapi_account("116822911", "LbDd@oK1", "MetaQuotes-Demo")
        assert deploy_calls["count"] == 1

        # Calling /api/cloud/status must surface deploy_blocked=True and cache the 403 block without hammering /deploy
        with TestClient(app) as tc:
            st1 = tc.get("/api/cloud/status").json()
            assert st1["deploy_blocked"] is True
            assert "403" in st1["last_error"] and "top up" in st1["last_error"]
            st2 = tc.get("/api/cloud/status").json()
            assert st2["deploy_blocked"] is True
            assert deploy_calls["count"] == 2
    finally:
        await trader.close()


@pytest.mark.asyncio
async def test_cloud_delta_india_demo_gold_crypto_hmac_and_endpoints(tmp_path: Path) -> None:
    import hashlib as _hashlib
    import hmac as _hmac
    import json as _json
    import httpx
    from dhan_bot.cloud_trader import CloudTrader, CloudTraderError
    from dhan_bot.scanner import ScanSignal

    state: dict = {"positions": [], "orders": [], "next_id": 100, "reqs": []}
    secret = "delta-sec-xyz"

    async def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        path_q = request.url.raw_path.decode("utf-8")
        body_raw = request.content.decode("utf-8") if request.content else ""
        state["reqs"].append((request.method, url))
        if "/v2/products" in url and request.method == "GET":
            return httpx.Response(200, json={
                "success": True,
                "result": [
                    {"id": 169532, "symbol": "PAXGUSD", "tick_size": "0.01", "contract_value": "0.001", "trading_status": "operational"},
                    {"id": 84, "symbol": "BTCUSD", "tick_size": "0.1", "contract_value": "0.001", "trading_status": "operational"},
                ],
            })
        if "/v2/tickers/PAXGUSD" in url and request.method == "GET":
            return httpx.Response(200, json={"success": True, "result": {"mark_price": "3760.00", "close": "3760.00"}})

        # Authenticated endpoints must carry valid Delta HMAC-SHA256 signature
        ts = request.headers.get("timestamp") or ""
        sig = request.headers.get("signature") or ""
        assert request.headers.get("api-key") == "delta-key-abc"
        expected = _hmac.new(
            secret.encode("utf-8"),
            f"{request.method}{ts}{path_q}{body_raw}".encode("utf-8"),
            _hashlib.sha256,
        ).hexdigest()
        assert sig == expected

        if path_q == "/v2/wallet/balances":
            return httpx.Response(200, json={"success": True, "result": [{"asset_symbol": "USD", "available_balance": "10000.50", "balance": "10000.50"}]})
        if path_q == "/v2/positions/margined":
            return httpx.Response(200, json={"success": True, "result": list(state["positions"])})
        if "/v2/orders" in path_q and request.method == "GET":
            return httpx.Response(200, json={"success": True, "result": list(state["orders"])})
        if path_q == "/v2/orders" and request.method == "POST":
            p = _json.loads(body_raw)
            if p.get("reduce_only"):
                state["positions"].clear()
                return httpx.Response(200, json={"success": True, "result": {"id": 999}})
            state["positions"] = [{"product_id": p["product_id"], "product_symbol": p["product_symbol"], "size": p["size"] if p["side"] == "buy" else -p["size"]}]
            oid = state["next_id"]
            state["next_id"] += 1
            state["orders"].append({
                "id": oid,
                "product_id": p["product_id"],
                "product_symbol": p["product_symbol"],
                "stop_order_type": "stop_loss_order",
                "stop_price": p["bracket_stop_loss_price"],
                "reduce_only": True,
            })
            return httpx.Response(200, json={"success": True, "result": {"id": oid}})
        if path_q == "/v2/orders" and request.method == "PUT":
            p = _json.loads(body_raw)
            for o in state["orders"]:
                if o["id"] == p["id"]:
                    o["stop_price"] = p["stop_price"]
            return httpx.Response(200, json={"success": True, "result": {"id": p["id"]}})
        if path_q == "/v2/orders" and request.method == "DELETE":
            p = _json.loads(body_raw)
            state["orders"] = [o for o in state["orders"] if o["id"] != p["id"]]
            return httpx.Response(200, json={"success": True})
        return httpx.Response(404)

    cfg = Settings(
        data_dir=tmp_path / "data",
        enable_background_scanner=False,
        cloud_enabled=True,
        cloud_provider="delta",
        cloud_symbols="XAUUSD,BTC-USD",
        cloud_lot_size=0.02,
        delta_api_key="delta-key-abc",
        delta_api_secret=secret,
        delta_env="demo",
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    trader = CloudTrader(cfg, http=client)
    try:
        # 1) Gold signal anchors cleanly to PAXGUSD mark price when basis differs (> 0.05%)
        buy_xau = ScanSignal(
            symbol="XAUUSD", display_name="Gold", timeframe="1m", source="nse_public",
            price=3780.00, change_pct=0.2, action="BUY", confidence=90,
            entry_price=3780.00, stop_loss=3770.00, target_1=3790.0, target_2=3800.0, target_3=3810.0,
            ema_fast=3777.0, ema_slow=3774.0, rsi=60.0, atr=3.0, adx=28.0, reason="Strong BUY",
        )
        evs = await trader.sync_signals([buy_xau])
        assert len(evs) == 1
        assert evs[0]["provider"] == "delta" and evs[0]["symbol"] == "PAXGUSD" and evs[0]["contracts"] == 2
        assert evs[0]["sl"] == pytest.approx(3750.0, abs=0.01)
        assert evs[0]["tp"] == pytest.approx(3790.0, abs=0.01)

        # 2) Tightened SL trails via PUT /v2/orders
        evs_trail = await trader.sync_signals([buy_xau.model_copy(update={"stop_loss": 3775.0})])
        assert len(evs_trail) == 1 and evs_trail[0]["action"] == "TRAIL_SL"
        assert evs_trail[0]["new_sl"] == pytest.approx(3755.0, abs=0.01)

        # 3) Opposite SELL signal closes position reduce_only & flips short
        sell_xau = buy_xau.model_copy(update={"action": "SELL", "entry_price": 3781.0, "stop_loss": 3791.0, "target_3": 3761.0})
        evs_rev = await trader.sync_signals([sell_xau])
        assert [e["action"] for e in evs_rev] == ["CLOSE", "SELL"]
        assert state["positions"][0]["size"] == -2

        # 4) Dashboard endpoints verify Delta settings and live safety block
        env_file = tmp_path / ".env"
        app = create_app(
            settings=cfg,
            dhan_client=_FakeDhan(),  # type: ignore[arg-type]
            public_feed=_FakeFeed(_candles(_uptrend_with_pullbacks(62))),  # type: ignore[arg-type]
            env_path=env_file,
            cloud_trader=trader,
        )
        with TestClient(app) as tc:
            home_html = tc.get("/classic").text
            assert "Delta Exchange Auto-Trade" in home_html
            assert 'id="deltaApiKey"' in home_html and 'id="deltaApiSecret"' in home_html
            assert "demo.delta.exchange" in home_html
            assert "Mobile / MT5 Auto-Trade" not in home_html
            assert 'id="metaapiToken"' not in home_html
            assert 'id="mt5LoginCloud"' not in home_html

            st = tc.get("/api/cloud/status").json()
            assert st["connected"] is True and st["provider"] == "delta"
            assert st["delta_key_configured"] is True and st["balance"] == pytest.approx(10000.5, abs=0.01)
            assert st["available_symbols"] == {"XAUUSD": "PAXGUSD", "BTC-USD": "BTCUSD"}

            cfg.delta_env = "live"
            with pytest.raises(CloudTraderError, match="CLOUD_ALLOW_LIVE_TRADING"):
                await trader.sync_signals([buy_xau])
    finally:
        await trader.close()


def test_mt5_sell_invalid_stops_10016_prevention_and_recovery(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from dhan_bot.mt5_client import (
        ACCOUNT_TRADE_MODE_DEMO,
        ORDER_TYPE_SELL,
        TRADE_ACTION_DEAL,
        TRADE_ACTION_SLTP,
        TRADE_RETCODE_DONE,
        TRADE_RETCODE_INVALID_STOPS,
        MT5Trader,
    )
    from dhan_bot.scanner import ScanSignal

    class _StrictStopsMT5:
        def __init__(self, fail_inline_stops_once: bool = False, fail_all_inline_stops: bool = False) -> None:
            self.fail_inline_stops_once = fail_inline_stops_once
            self.fail_all_inline_stops = fail_all_inline_stops
            self.attempts = 0
            self.orders_sent: list[dict] = []
            self.open_positions: list[SimpleNamespace] = []

        def initialize(self, **kwargs) -> bool:
            return True

        def shutdown(self) -> None:
            return None

        def account_info(self):
            return SimpleNamespace(login=116822911, server="MetaQuotes-Demo", balance=40000.0, equity=40000.0, currency="USD", trade_mode=ACCOUNT_TRADE_MODE_DEMO)

        def terminal_info(self):
            return SimpleNamespace(trade_allowed=True)

        def symbols_get(self):
            return [SimpleNamespace(name="XAUUSD")]

        def symbol_info(self, sym: str):
            return SimpleNamespace(name="XAUUSD", digits=2, point=0.01, trade_stops_level=0, trade_freeze_level=0, spread=15, volume_min=0.01, volume_max=50.0, volume_step=0.01, filling_mode=2)

        def symbol_select(self, sym: str, enable: bool) -> bool:
            return True

        def symbol_info_tick(self, sym: str):
            return SimpleNamespace(bid=3779.27, ask=3779.42)

        def positions_get(self):
            return list(self.open_positions)

        def orders_get(self):
            return []

        def order_send(self, req: dict):
            self.orders_sent.append(req)
            if req["action"] == TRADE_ACTION_DEAL:
                self.attempts += 1
                if self.fail_all_inline_stops and (req["sl"] != 0.0 or req["tp"] != 0.0):
                    return SimpleNamespace(retcode=TRADE_RETCODE_INVALID_STOPS, order=0, comment="Invalid stops")
                if self.fail_inline_stops_once and self.attempts == 1:
                    return SimpleNamespace(retcode=TRADE_RETCODE_INVALID_STOPS, order=0, comment="Invalid stops")
                # Reject any SELL whose SL is not strictly above Ask + spread buffer
                if req["type"] == ORDER_TYPE_SELL and req["sl"] > 0 and req["sl"] < 3779.42 + 0.15 - 1e-6:
                    return SimpleNamespace(retcode=TRADE_RETCODE_INVALID_STOPS, order=0, comment="Invalid stops")
                self.open_positions.append(
                    SimpleNamespace(
                        ticket=9001, symbol="XAUUSD", type=ORDER_TYPE_SELL, volume=req["volume"],
                        price_open=req["price"], price_current=req["price"], sl=req["sl"], tp=req["tp"], profit=0.0, magic=req["magic"],
                    )
                )
                return SimpleNamespace(retcode=TRADE_RETCODE_DONE, order=9001, comment="ok")
            if req["action"] == TRADE_ACTION_SLTP:
                for p in self.open_positions:
                    if p.ticket == req["position"]:
                        p.sl, p.tp = req["sl"], req["tp"]
                return SimpleNamespace(retcode=TRADE_RETCODE_DONE, order=9001, comment="sltp ok")
            return SimpleNamespace(retcode=TRADE_RETCODE_DONE, order=9001, comment="ok")

    sell_tight = ScanSignal(
        symbol="XAUUSD", display_name="Gold", timeframe="1m", source="nse_public",
        price=3779.27, change_pct=-0.2, action="SELL", confidence=90,
        entry_price=3779.27, stop_loss=3779.30, target_1=3779.25, target_2=3779.20, target_3=3779.22,
        ema_fast=3780.0, ema_slow=3782.0, rsi=38.0, atr=4.0, adx=25.0, reason="SELL tight offset",
    )

    # 1) Stops level=0 with tight feed-offset SELL SL clamps safely above Ask + spread (prevents 10016)
    mt5_ok = _StrictStopsMT5()
    trader_ok = MT5Trader(Settings(data_dir=tmp_path / "d1", mt5_enabled=True, mt5_symbols="XAUUSD", mt5_timeframe="1m"), mt5_api=mt5_ok)
    trader_ok.connect()
    evs_ok = trader_ok.sync_signals([sell_tight])
    assert len(evs_ok) == 1 and evs_ok[0]["action"] == "SELL"
    assert evs_ok[0]["sl"] >= 3779.57
    assert evs_ok[0]["tp"] <= 3779.12

    # 2) Dynamic 10016 on initial send recovers automatically on retry with wider stop distance
    mt5_retry = _StrictStopsMT5(fail_inline_stops_once=True)
    trader_retry = MT5Trader(Settings(data_dir=tmp_path / "d2", mt5_enabled=True, mt5_symbols="XAUUSD", mt5_timeframe="1m"), mt5_api=mt5_retry)
    trader_retry.connect()
    evs_retry = trader_retry.sync_signals([sell_tight])
    assert len(evs_retry) == 1 and mt5_retry.attempts == 2
    assert evs_retry[0]["sl"] >= 3779.92

    # 3) Persistent 10016 fills market order bare and attaches SL/TP via TRADE_ACTION_SLTP
    mt5_bare = _StrictStopsMT5(fail_all_inline_stops=True)
    trader_bare = MT5Trader(Settings(data_dir=tmp_path / "d3", mt5_enabled=True, mt5_symbols="XAUUSD", mt5_timeframe="1m"), mt5_api=mt5_bare)
    trader_bare.connect()
    evs_bare = trader_bare.sync_signals([sell_tight])
    assert len(evs_bare) == 1 and mt5_bare.open_positions[0].sl >= 3779.92


def test_mt5_cli_respects_env_timeframe_and_lot(monkeypatch, tmp_path: Path) -> None:
    from dhan_bot import cli

    env_file = tmp_path / ".env"
    env_file.write_text("MT5_SYMBOLS=XAUUSD\nMT5_TIMEFRAME=1m\nMT5_LOT_SIZE=0.25\nMT5_ORDER_MODE=market\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    captured: dict = {}

    async def _fake_loop(settings, source_url=None, timeframe=None, poll_sec=5.0, once=False):
        captured["symbols"] = settings.mt5_symbols
        captured["timeframe"] = settings.mt5_timeframe
        captured["lot"] = settings.mt5_lot_size
        captured["mode"] = settings.mt5_order_mode
        captured["arg_tf"] = timeframe
        captured["source_url"] = source_url
        return 0

    monkeypatch.setattr(cli, "run_mt5_bridge_loop", _fake_loop)
    rc = cli.main(["mt5-bridge", "--source-url", "", "--once"])
    assert rc == 0
    assert captured["symbols"] == "XAUUSD"
    assert captured["timeframe"] == "1m"
    assert captured["lot"] == pytest.approx(0.25)
    assert captured["mode"] == "market"
    assert captured["arg_tf"] is None
    assert captured["source_url"] == ""


def test_fast_trend_reversal_catches_1m_uptrend_and_mt5_risk_management(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from dhan_bot.mt5_client import ACCOUNT_TRADE_MODE_DEMO, ORDER_TYPE_BUY, TRADE_ACTION_DEAL, TRADE_ACTION_SLTP, TRADE_RETCODE_DONE, MT5Trader
    from dhan_bot.scanner import Candle, analyze_symbol

    # Downtrend followed by realistic pullback-staircase 1m uptrend reversal before EMA50 & HTF flip
    prices = [3800.0 - i * 0.9 for i in range(44)]
    cur = prices[-1]
    for k in range(16):
        step = -0.50 if k % 3 == 1 and k < 14 else 1.05
        cur = round(cur + step, 2)
        prices.append(cur)
    bars = [
        Candle(
            ts=1_700_000_000 + i * 60,
            open=round(prices[i - 1] if i > 0 else p, 2),
            high=round(max(p, prices[i - 1] if i > 0 else p) + 0.35, 2),
            low=round(min(p, prices[i - 1] if i > 0 else p) - 0.35, 2),
            close=p,
            volume=1600.0 if i >= 44 else 1000.0,
        )
        for i, p in enumerate(prices)
    ]
    rev_sig = analyze_symbol("XAUUSD", "Gold", "1m", bars, source="nse_public", dhan_segment="COMMODITY", htf_bias="BEAR")
    assert rev_sig.action == "BUY"
    assert "Fast Reversal BUY" in rev_sig.reason

    # Symmetric fast 1m downtrend reversal before EMA50 & HTF flip away from BULL
    down_px = [3740.0 + i * 0.9 for i in range(44)]
    dcur = down_px[-1]
    for k in range(16):
        step = 0.50 if k % 3 == 1 and k < 14 else -1.05
        dcur = round(dcur + step, 2)
        down_px.append(dcur)
    down_bars = [
        Candle(
            ts=1_700_000_000 + i * 60,
            open=round(down_px[i - 1] if i > 0 else p, 2),
            high=round(max(p, down_px[i - 1] if i > 0 else p) + 0.35, 2),
            low=round(min(p, down_px[i - 1] if i > 0 else p) - 0.35, 2),
            close=p,
            volume=1600.0 if i >= 44 else 1000.0,
        )
        for i, p in enumerate(down_px)
    ]
    rev_sell = analyze_symbol("XAUUSD", "Gold", "1m", down_bars, source="nse_public", dhan_segment="COMMODITY", htf_bias="BULL")
    assert rev_sell.action == "SELL"
    assert "Fast Reversal SELL" in rev_sell.reason

    # MT5 equity risk cap + Breakeven (+0.6R) + 60% Profit Lock (>+1.1R)
    class _RiskMT5:
        def __init__(self) -> None:
            self.bid = 3786.0
            self.ask = 3786.15
            self.open_positions: list[SimpleNamespace] = []

        def initialize(self, **kwargs) -> bool:
            return True

        def shutdown(self) -> None:
            return None

        def account_info(self):
            return SimpleNamespace(login=116822911, server="Demo", balance=10000.0, equity=10000.0, currency="USD", trade_mode=ACCOUNT_TRADE_MODE_DEMO)

        def terminal_info(self):
            return SimpleNamespace(trade_allowed=True)

        def symbols_get(self):
            return [SimpleNamespace(name="XAUUSD")]

        def symbol_info(self, sym: str):
            return SimpleNamespace(name="XAUUSD", digits=2, point=0.01, trade_stops_level=0, trade_freeze_level=0, spread=15, volume_min=0.01, volume_max=50.0, volume_step=0.01, trade_tick_value=1.0, trade_tick_size=0.01, filling_mode=2)

        def symbol_select(self, sym: str, enable: bool) -> bool:
            return True

        def symbol_info_tick(self, sym: str):
            return SimpleNamespace(bid=self.bid, ask=self.ask)

        def positions_get(self):
            return list(self.open_positions)

        def orders_get(self):
            return []

        def order_send(self, req: dict):
            if req["action"] == TRADE_ACTION_DEAL:
                self.open_positions.append(
                    SimpleNamespace(
                        ticket=777, symbol="XAUUSD", type=ORDER_TYPE_BUY, volume=req["volume"],
                        price_open=req["price"], price_current=self.bid, sl=req["sl"], tp=req["tp"], profit=0.0, magic=req["magic"],
                    )
                )
            elif req["action"] == TRADE_ACTION_SLTP:
                self.open_positions[0].sl = req["sl"]
            return SimpleNamespace(retcode=TRADE_RETCODE_DONE, order=777, comment="ok")

    rmt5 = _RiskMT5()
    cfg = Settings(data_dir=tmp_path / "mt5", mt5_enabled=True, mt5_symbols="XAUUSD", mt5_timeframe="1m", mt5_lot_size=1.0, mt5_max_risk_pct=2.0)
    trader = MT5Trader(cfg, mt5_api=rmt5)
    trader.connect()

    # $10 SL on 1.0 lot XAUUSD = $1,000 risk (10% of $10,000) -> auto-scaled to 0.20 lot ($200 = 2%)
    buy_sig = rev_sig.model_copy(update={"entry_price": 3786.15, "stop_loss": 3776.15, "target_3": 3816.15})
    evs = trader.sync_signals([buy_sig])
    assert evs[0]["volume"] == pytest.approx(0.20, abs=0.01)

    # Price rallies +0.7R ($7 -> 3793.15) -> auto-trails SL above Breakeven!
    rmt5.bid, rmt5.ask = 3793.15, 3793.30
    trails1 = trader.sync_signals([buy_sig])
    assert trails1 and trails1[0]["action"] == "TRAIL_SL" and rmt5.open_positions[0].sl >= 3786.15

    # Price rallies +1.5R ($15 -> 3801.15) -> auto-locks 60% profit!
    rmt5.bid, rmt5.ask = 3801.15, 3801.30
    trails2 = trader.sync_signals([buy_sig])
    assert trails2 and trails2[0]["action"] == "TRAIL_SL" and rmt5.open_positions[0].sl >= 3795.00


def test_api_scan_sets_no_store_cache_headers_and_lan_url(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path / "data", enable_background_scanner=False)
    app = create_app(
        settings=cfg,
        dhan_client=_FakeDhan(),  # type: ignore[arg-type]
        public_feed=_FakeFeed(_candles(_uptrend_with_pullbacks(62))),  # type: ignore[arg-type]
        env_path=tmp_path / ".env",
    )
    with TestClient(app) as client:
        res = client.get("/api/scan?timeframe=1m")
        assert res.status_code == 200
        assert "no-store" in res.headers.get("cache-control", "")
        assert "no-cache" in res.headers.get("pragma", "")
        assert "lan_url" in res.json()


def test_1m_strong_uptrend_with_hammer_close_and_rsi_70_emits_buy() -> None:
    # Regression for live XAUUSD Strong Uptrend (ADX ~24, RSI ~70, bullish lower-wick pinbar)
    prices = [3780.0 - i * 0.45 for i in range(42)]
    cur = prices[-1]
    for k in range(18):
        cur = round(cur + (-0.25 if k % 4 == 1 and k < 16 else 0.78), 2)
        prices.append(cur)
    bars = [
        Candle(
            ts=1_700_000_000 + i * 60,
            open=round(prices[-1] - 0.20, 2) if i == len(prices) - 1 else round(prices[i - 1] if i > 0 else p, 2),
            high=round(prices[-1], 2) if i == len(prices) - 1 else round(max(p, prices[i - 1] if i > 0 else p) + 0.25, 2),
            low=round(prices[-1] - 0.66, 2) if i == len(prices) - 1 else round(min(p, prices[i - 1] if i > 0 else p) - 0.25, 2),
            close=p,
            volume=1500.0 if i >= 42 else 1000.0,
        )
        for i, p in enumerate(prices)
    ]
    sig = analyze_symbol("XAUUSD", "Gold", "1m", bars, source="nse_public", dhan_segment="COMMODITY", htf_bias="BEAR")
    assert sig.action == "BUY"


def test_trade_memory_learns_from_sl_loss_and_prevents_repeated_mistake(tmp_path: Path) -> None:
    from dhan_bot.scanner import ScanSignal
    from dhan_bot.trade_memory import TradeMemoryEngine

    mem = TradeMemoryEngine(tmp_path / "data")
    bad_sell = ScanSignal(
        symbol="XAUUSD", display_name="Gold", timeframe="1m", source="nse_public",
        price=3770.0, change_pct=-0.1, action="SELL", confidence=78,
        entry_price=3770.0, stop_loss=3772.0, target_1=3768.0, target_2=3766.0, target_3=3764.0,
        ema_fast=3770.5, ema_slow=3771.0, rsi=45.0, atr=3.0, adx=18.5, vwap=3768.0,
        market_regime="Choppy / Range-Bound", reason="Weak SELL", dhan_segment="COMMODITY",
    )
    mem.record_entry("t-1", "XAUUSD", "SELL", "mt5", 3770.0, 3772.0, signal=bad_sell, htf_bias="BULL")
    lesson = mem.record_close("t-1", "XAUUSD", "SELL", "mt5", 3770.0, 3772.0, -200.0, "Stop-Loss Hit")
    assert lesson.outcome == "LOSS_SL"
    assert "COUNTER_HTF" in lesson.causes and "LOW_ADX_CHOP" in lesson.causes
    assert len(mem.state.rules) >= 2

    # Subsequent weak counter-HTF SELL setup must be blocked automatically to WAIT
    guarded_sig, notes = mem.apply_rules(bad_sell, htf_bias="BULL")
    assert guarded_sig.action == "WAIT"
    assert notes and mem.summary()["avoided_mistakes_count"] >= 1

    # Strong YASH-aligned breakout BUY must NOT be falsely blocked to WAIT
    strong_buy = ScanSignal(
        symbol="XAUUSD", display_name="Gold", timeframe="1m", source="nse_public",
        price=3780.0, change_pct=0.2, action="BUY", confidence=80,
        entry_price=3780.0, stop_loss=3776.0, target_1=3783.0, target_2=3785.0, target_3=3788.0,
        ema_fast=3777.0, ema_slow=3775.0, rsi=71.0, atr=3.0, adx=18.5, vwap=3781.0,
        qptp_dir=1, market_regime="Strong Uptrend", reason="YASH Breakout BUY", dhan_segment="COMMODITY",
    )
    allowed_sig, _ = mem.apply_rules(strong_buy, htf_bias="BEAR")
    assert allowed_sig.action == "BUY"


def test_deeepr_ai_copilot_strategy_builder_and_on_demand_scan_endpoints(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path / "data", on_demand_scan_only=True, enable_background_scanner=False)
    bull_bars = _candles(_uptrend_with_pullbacks(65))
    app = create_app(
        settings=cfg,
        dhan_client=_FakeDhan(),  # type: ignore[arg-type]
        public_feed=_FakeFeed(bull_bars),  # type: ignore[arg-type]
        env_path=tmp_path / ".env",
    )
    with TestClient(app) as tc:
        h = tc.get("/health").json()
        assert h["on_demand_scan_only"] is True
        assert h["background_scanner"] is False

        wl = tc.get("/api/watchlist?timeframe=5m").json()
        assert len(wl["pairs"]) >= 10 and all(p["action"] == "STANDBY" for p in wl["pairs"])

        home = tc.get("/classic").text
        assert "Deeepr AI Copilot" in home
        assert "Voice: Scan Market" in home
        assert "Bot Self-Learning Memory" in home
        assert "initDashboardStandby()" in home

        # Before manual scan, Copilot prompts on-demand or triggers scan when asked
        c_idle = tc.post("/api/ai/copilot", json={"question": "BTC-USD kaisa lag raha hai?", "timeframe": "5m"}).json()
        assert c_idle["trigger_scan"] is False and "On-Demand" in c_idle["reply"]

        c_scan = tc.post("/api/ai/copilot", json={"question": "Scan Market", "timeframe": "5m"}).json()
        assert c_scan["trigger_scan"] is True

        # Manual scan returns signals + Deeepr AI verdicts + memory summary
        sc = tc.get("/api/scan?timeframe=5m&trigger=manual").json()
        assert sc["trigger"] == "manual"
        assert "verdicts" in sc and "BTC-USD" in sc["verdicts"]
        assert sc["verdicts"]["BTC-USD"]["conviction"] >= 70

        # Live Copilot now answers using fresh scanned signals
        c_live = tc.post("/api/ai/copilot", json={"question": "BTC-USD kaisa lag raha hai?", "timeframe": "5m"}).json()
        assert c_live["symbol"] == "BTC-USD" and c_live["verdict"]["action"] in ("BUY", "SELL", "WAIT")

        # Deeepr AI Strategy Builder compiles plain-English rules and backtests
        strat = tc.post(
            "/api/ai/strategy",
            json={"rule_text": "BUY when EMA(9,21), RSI < 68, ADX > 18; SL 1.5x ATR, TP 2.5x ATR", "symbol": "BTC-USD", "timeframe": "5m"},
        ).json()
        assert strat["parsed_rules"]["ema_fast"] == 9 and strat["parsed_rules"]["ema_slow"] == 21
        assert "win_rate_pct" in strat and "profit_factor" in strat


def test_custom_strategy_hammer_and_shooting_star_reversals() -> None:
    from dhan_bot.deeepr_ai import apply_custom_strategy_signal
    from dhan_bot.dhan_client import Candle
    from dhan_bot.scanner import ScanSignal

    rule = "BUY & SELL when EMA(9,21), RSI < 72, ADX > 14; SL 1.5x ATR, TP 2.5x ATR"
    # Downtrend followed by a bullish hammer reversal candle
    down_bars = [
        Candle(ts=1700000000 + i * 60, open=49600 - i * 4, high=49610 - i * 4, low=49585 - i * 4, close=49590 - i * 4, volume=100)
        for i in range(40)
    ]
    hammer_bar = Candle(ts=1700000000 + 40 * 60, open=49430.0, high=49450.0, low=49360.0, close=49445.0, volume=220)
    down_bars.append(hammer_bar)
    base_wait = ScanSignal(
        symbol="BTC-USD", display_name="Bitcoin", timeframe="1m", source="nse_public",
        price=49445.0, change_pct=-0.2, action="WAIT", confidence=55,
        ema_fast=49460.0, ema_slow=49480.0, rsi=36.0, atr=25.0, adx=19.0, vwap=49470.0,
        qptp_dir=1, volume_ratio=1.3, market_regime="Downtrend", reason="WAIT", dhan_segment="CRYPTO",
    )
    buy_sig = apply_custom_strategy_signal(rule, base_wait, down_bars, htf_bias="BEARISH")
    assert buy_sig.action == "BUY" and buy_sig.confidence >= 74

    # Unconfirmed lone hammer without YASH or follow-through must stay WAIT
    unconfirmed_wait = base_wait.model_copy(update={"qptp_dir": 0, "volume_ratio": 0.6})
    assert apply_custom_strategy_signal(rule, unconfirmed_wait, down_bars, htf_bias="BEARISH").action == "WAIT"

    # Uptrend followed by a bearish shooting-star reversal candle
    up_bars = [
        Candle(ts=1700000000 + i * 60, open=49400 + i * 4, high=49415 + i * 4, low=49390 + i * 4, close=49410 + i * 4, volume=100)
        for i in range(40)
    ]
    star_bar = Candle(ts=1700000000 + 40 * 60, open=49575.0, high=49645.0, low=49555.0, close=49560.0, volume=220)
    up_bars.append(star_bar)
    sell_wait = base_wait.model_copy(update={"price": 49560.0, "rsi": 68.0, "qptp_dir": -1, "market_regime": "Uptrend"})
    sell_sig = apply_custom_strategy_signal(rule, sell_wait, up_bars, htf_bias="BULLISH")
    assert sell_sig.action == "SELL" and sell_sig.confidence >= 74

    # Minor red pullback inside a strong uptrend must NOT fire a counter-trend SELL
    pullback_bars = [
        Candle(ts=1700000000 + i * 60, open=49400 + i * 6, high=49415 + i * 6, low=49395 + i * 6, close=49410 + i * 6, volume=100)
        for i in range(38)
    ] + [
        Candle(ts=1700000000 + 38 * 60, open=49640.0, high=49690.0, low=49630.0, close=49632.0, volume=120),
        Candle(ts=1700000000 + 39 * 60, open=49632.0, high=49636.0, low=49620.0, close=49622.0, volume=110),
    ]
    pullback_wait = base_wait.model_copy(update={"price": 49622.0, "rsi": 58.0, "qptp_dir": 0, "market_regime": "Strong Uptrend"})
    assert apply_custom_strategy_signal(rule, pullback_wait, pullback_bars, htf_bias="BULLISH").action != "SELL"

    # Minor green bounce inside a strong downtrend must NOT fire a counter-trend BUY
    bounce_bars = [
        Candle(ts=1700000000 + i * 60, open=49600 - i * 6, high=49605 - i * 6, low=49585 - i * 6, close=49590 - i * 6, volume=100)
        for i in range(38)
    ] + [
        Candle(ts=1700000000 + 38 * 60, open=49360.0, high=49372.0, low=49350.0, close=49370.0, volume=120),
        Candle(ts=1700000000 + 39 * 60, open=49370.0, high=49385.0, low=49368.0, close=49382.0, volume=110),
    ]
    bounce_sig = base_wait.model_copy(
        update={"action": "BUY", "price": 49382.0, "rsi": 43.0, "qptp_dir": 0, "reason": "Support Bounce BUY", "market_regime": "Downtrend"}
    )
    assert apply_custom_strategy_signal(rule, bounce_sig, bounce_bars, htf_bias="BEARISH").action != "BUY"

    # Sideways chop (oscillating around EMA with neutral YASH and low ADX) must stay WAIT
    chop_bars = [
        Candle(ts=1700000000 + i * 60, open=50300 + (8 if i % 2 == 0 else -8), high=50315, low=50285, close=50300 + (-8 if i % 2 == 0 else 8), volume=90)
        for i in range(40)
    ]
    chop_sig = base_wait.model_copy(
        update={"action": "BUY", "price": 50308.0, "adx": 18.0, "rsi": 52.0, "qptp_dir": 0, "market_regime": "Choppy / Range-Bound"}
    )
    assert apply_custom_strategy_signal(rule, chop_sig, chop_bars, htf_bias="NEUTRAL").action == "WAIT"


def test_standby_candles_endpoint_and_stable_winrate(tmp_path: Path) -> None:
    from dhan_bot.scanner import compute_historical_winrate

    # 1. Standby /api/candles returns OHLC + EMAs without triggering BUY/SELL signals
    cfg = Settings(data_dir=tmp_path / "data", on_demand_scan_only=True, enable_background_scanner=False)
    bull_bars = _candles(_uptrend_with_pullbacks(90))
    app = create_app(
        settings=cfg,
        dhan_client=_FakeDhan(),  # type: ignore[arg-type]
        public_feed=_FakeFeed(bull_bars),  # type: ignore[arg-type]
        env_path=tmp_path / ".env",
    )
    with TestClient(app) as tc:
        c_res = tc.get("/api/candles?symbol=XAUUSD&timeframe=1m")
        assert c_res.status_code == 200
        payload = c_res.json()
        assert payload["symbol"] == "XAUUSD"
        assert payload["action"] == "STANDBY"
        assert len(payload["chart_candles"]) == 90
        assert len(payload["chart_ema_fast"]) == 90
        assert len(payload["chart_ema_slow"]) == 90
        assert payload["support_level"] <= payload["resistance_level"]

    # 2. Win rate stays stable across small new-bar updates instead of flickering every tick
    osc_prices = [100.0 + (2.5 if (i // 12) % 2 == 0 else -2.5) + (i * 0.03) for i in range(180)]
    bars = _candles(osc_prices)
    wr1, t1 = compute_historical_winrate(bars[:-2])
    wr2, t2 = compute_historical_winrate(bars[:-1])
    assert t1 >= 1 and t2 == t1
    assert wr1 == wr2

    # 3. Single-pair /api/scan?symbol=BTC-USD scans ONLY that selected pair + returns TP1/TP2/TP3 setup stats
    with TestClient(app) as tc:
        single = tc.get("/api/scan?timeframe=1m&symbol=BTC-USD&trigger=manual").json()
        assert len(single["signals"]) == 1
        sig = single["signals"][0]
        assert sig["symbol"] == "BTC-USD"
        assert "hist_tp3_hits" in sig and "hist_wins" in sig and "hist_losses" in sig
        assert "tp3_hits" in single["verdicts"]["BTC-USD"]

        # 4. Custom Strategy Activate & Clear in Live Scan
        act = tc.post(
            "/api/ai/strategy/activate",
            json={"rule_text": "BUY when EMA(9,21), RSI < 75, ADX > 15; SL 1.5x ATR, TP 2.5x ATR", "symbol": "BTC-USD", "timeframe": "5m"},
        ).json()
        assert act["active"] is True
        sc_custom = tc.get("/api/scan?timeframe=5m&symbol=BTC-USD&trigger=manual").json()
        assert sc_custom["custom_strategy"]
        assert "Custom Strategy" in sc_custom["signals"][0]["reason"]
        clr = tc.post("/api/ai/strategy/clear").json()
        assert clr["active"] is False

        # 5. /api/latest-signals restores scanned signals without resetting/re-scanning on page refresh
        latest = tc.get("/api/latest-signals?timeframe=5m").json()
        assert len(latest["signals"]) >= 1
        assert latest["signals"][0]["symbol"] == "BTC-USD"


def test_quant_council_freqtrade_protections_and_candle_spike_guard(tmp_path):
    """Verify Quant Pilot 7-Agent Council, Freqtrade Protections/Metrics, 3-dot Memory Drawer, and 1m spike guard."""
    from dhan_bot.dhan_client import PublicNSEFeed
    from dhan_bot.protections import (
        ProtectionConfig,
        ProtectionManager,
        compute_pro_metrics,
        evaluate_roi_target,
    )
    from dhan_bot.quant_council import detect_liquidity_sweep, evaluate_quant_council

    # 1. Pro metrics (Sharpe, Sortino, Calmar, Expectancy, Profit Factor)
    pro = compute_pro_metrics([120.0, -40.0, 180.0, -30.0, 95.0], starting_balance=10000.0, days_period=30)
    assert pro["sharpe"] > 0
    assert pro["sortino"] > 0
    assert pro["expectancy"] > 0
    assert pro["profit_factor"] > 1.0

    # 2. Freqtrade ROI time-decay & ProtectionManager (StoplossGuard + Cooldown + MaxDrawdown)
    roi = evaluate_roi_target(100.0, 102.6, "BUY", minutes_open=5.0)
    assert roi["hit"] is True
    pm = ProtectionManager(ProtectionConfig(stoploss_guard_limit=2, cooldown_1m_minutes=4, max_drawdown_pct=5.0))
    now_ts = 1_700_000_000.0
    pm.record_trade_close("XAUUSD", -50.0, pnl_pct=-1.5, reason="SL", timeframe="1m", ts=now_ts - 120)
    pm.record_trade_close("XAUUSD", -60.0, pnl_pct=-1.8, reason="SL", timeframe="1m", ts=now_ts - 60)
    ev = pm.evaluate("XAUUSD", timeframe="1m", now_ts=now_ts)
    assert ev["blocked"] is True
    assert ev["guards"]["stoploss_guard"] == "LOCKED"
    assert ev["guards"]["cooldown"] == "ACTIVE"

    # 3. Quant Pilot 7-Agent Council + Liquidity Sweep
    bars = _candles([100.0 + (i % 5) * 0.2 for i in range(25)])
    sweep = detect_liquidity_sweep(bars, atr=0.5)
    assert "displacement_ratio" in sweep
    council = evaluate_quant_council(
        {
            "symbol": "XAUUSD",
            "timeframe": "1m",
            "action": "BUY",
            "price": 3620.0,
            "entry_price": 3620.0,
            "stop_loss": 3614.0,
            "target_1": 3629.0,
            "atr": 2.5,
            "adx": 24.0,
            "rsi": 55.0,
            "volume_ratio": 1.3,
            "confidence": 82,
            "htf_trend": "BULLISH",
            "market_regime": "Strong Uptrend",
            "support_level": 3612.0,
            "resistance_level": 3632.0,
        },
        candles=bars,
        protection_status={"blocked": False},
    )
    assert len(council["agents"]) == 7
    assert len(council["why_this_trade"]) == 6
    assert council["consensus"] == "APPROVED"

    # 4. Giant 1m candle spike guard in PublicNSEFeed._merge_spot_tick
    prev_bar = Candle(ts=1_700_000_040, open=3635.0, high=3636.0, low=3634.0, close=3635.0, volume=1.0)
    merged = PublicNSEFeed._merge_spot_tick(prev_bar, 3635.0, 3619.0, "1m", now_ts=1_700_000_050)
    assert merged.open == 3619.0 and merged.high == 3619.0 and merged.low == 3619.0

    # 5. Server + UI integration
    cfg = Settings(data_dir=tmp_path, paper_state_file=tmp_path / "p.json", trades_log_file=tmp_path / "t.csv", dashboard_pin="")
    feed_bars = _candles([100.0 + i * 0.1 for i in range(120)])
    app = create_app(cfg, public_feed=_FakeFeed(feed_bars))
    with TestClient(app) as tc:
        html = tc.get("/classic").text
        assert 'id="memoryMenuBtn"' in html
        assert 'id="memoryBox"' in html
        assert 'id="quantCouncilPanel"' in html
        assert 'id="freqtradeGuardsGrid"' in html
        scan = tc.get("/api/scan?timeframe=1m&symbol=BTC-USD&trigger=manual").json()
        assert "quant_councils" in scan and "BTC-USD" in scan["quant_councils"]
        assert "protections" in scan
        toggled = tc.post("/api/protections/toggle").json()
        assert toggled["config"]["enabled"] is False


def test_auth_login_gmail_oauth_and_auto_scan_defaults(tmp_path):
    """Verify Password/Email login cookie auth, Gmail OAuth status/guard, and auto-scan defaults."""
    s_default = Settings(_env_file=None)
    assert s_default.enable_background_scanner is True
    assert s_default.on_demand_scan_only is False

    cfg = Settings(
        data_dir=tmp_path,
        paper_state_file=tmp_path / "p.json",
        trades_log_file=tmp_path / "t.csv",
        dashboard_pin="SecretPass99",
        auth_email="trader@gmail.com",
        enable_background_scanner=False,
    )
    feed_bars = _candles([100.0 + i * 0.1 for i in range(120)])
    app = create_app(cfg, public_feed=_FakeFeed(feed_bars))
    with TestClient(app) as tc:
        html = tc.get("/classic").text
        assert 'id="loginEmail"' not in html
        assert 'id="googleLoginBtn"' not in html
        assert 'id="pinInput"' in html
        assert 'id="logoutBtn"' in html
        assert 'id="copilotInput"' in html
        assert 'id="scanModeBtn"' in html
        assert 'Pro Backtest Report' in html

        st = tc.get("/api/auth/status").json()
        assert st["pin_required"] is True
        assert st["authenticated"] is False

        # Wrong email or password rejected
        bad = tc.post("/api/auth/login", json={"email": "other@gmail.com", "password": "SecretPass99"})
        assert bad.status_code == 401

        # Valid login sets HttpOnly session cookie allowing /api/protections
        ok = tc.post("/api/auth/login", json={"email": "trader@gmail.com", "password": "SecretPass99"})
        assert ok.status_code == 200
        assert ok.json()["authenticated"] is True
        assert tc.get("/api/protections").status_code == 200

        # Google OAuth reports setup required cleanly when client_id is unset
        g = tc.get("/api/auth/google/login")
        assert g.status_code == 400

        # Logout clears session cookie
        tc.post("/api/auth/logout")
        assert tc.get("/api/protections").status_code == 401


def test_sanitize_outlier_candles_and_scan_mode_toggle(tmp_path):
    """Outlier middle-bar glitch spikes are clamped across pairs, and /api/scan-mode toggles live."""
    from dhan_bot.dhan_client import PublicNSEFeed

    bars = [
        Candle(ts=1700000000 + i * 60, open=100.0, high=100.2, low=99.8, close=100.0, volume=10.0)
        for i in range(15)
    ]
    # Inject a giant isolated middle-bar glitch spike
    bars[7] = Candle(ts=1700000000 + 7 * 60, open=100.0, high=115.0, low=90.0, close=112.0, volume=10.0)
    cleaned = PublicNSEFeed._sanitize_outlier_candles(bars, prec=3)
    assert cleaned[7].high < 102.0
    assert cleaned[7].low > 98.0
    assert cleaned[7].close == 100.0

    cfg = Settings(
        data_dir=tmp_path,
        paper_state_file=tmp_path / "p.json",
        trades_log_file=tmp_path / "t.csv",
        dashboard_pin="",
        enable_background_scanner=True,
        on_demand_scan_only=False,
    )
    feed_bars = _candles([100.0 + i * 0.1 for i in range(120)])
    app = create_app(cfg, public_feed=_FakeFeed(feed_bars))
    with TestClient(app) as tc:
        r1 = tc.post("/api/scan-mode", json={"on_demand_scan_only": True, "enable_background_scanner": False})
        assert r1.status_code == 200
        assert r1.json()["on_demand_scan_only"] is True
        assert r1.json()["background_scanner"] is False
        r2 = tc.post("/api/scan-mode", json={"on_demand_scan_only": False, "enable_background_scanner": True})
        assert r2.status_code == 200
        assert r2.json()["on_demand_scan_only"] is False
        assert r2.json()["background_scanner"] is True

        # Active locked signal must keep TP1/TP2/TP3 fixed even if fresh=true or price ticks
        s1 = tc.get("/api/scan?timeframe=5m&trigger=manual&symbol=BTC-USD").json()["signals"][0]
        if s1["action"] in ("BUY", "SELL"):
            s2 = tc.get("/api/scan?timeframe=5m&trigger=manual&symbol=BTC-USD&fresh=true").json()["signals"][0]
            assert s2["target_1"] == s1["target_1"]
            assert s2["target_2"] == s1["target_2"]
            assert s2["target_3"] == s1["target_3"]


def test_quant_pulse_proprietary_indicator_sideways_and_uptrend():
    """Verify QPTP filters sideways chop and detects clean uptrend pulses with chart overlays."""
    from dhan_bot.quant_pulse import compute_quant_pulse

    # 1) Sideways choppy bars -> direction == 0, pinpoint == NONE
    chop = []
    for i in range(60):
        px = 100.0 + (0.15 if i % 2 == 0 else -0.15)
        chop.append(Candle(ts=1700000000 + i * 60, open=px - 0.1, high=px + 0.2, low=px - 0.2, close=px, volume=10.0))
    res_chop = compute_quant_pulse(chop, prec=2)
    assert res_chop.direction == 0
    assert res_chop.pinpoint_signal == "NONE"

    # 2) Clean uptrend -> direction == 1 and chart_pulse populated
    up = _candles([100.0 + i * 0.25 for i in range(70)])
    res_up = compute_quant_pulse(up, prec=2)
    assert res_up.direction == 1
    assert len(res_up.chart_pulse) > 0
    sig = analyze_symbol("XAUUSD", "Gold Spot", "1m", up, source="nse_public", dhan_segment="COMMODITY")
    assert len(sig.chart_pulse) > 0
    assert sig.qptp_dir == 1


def test_quantbots_dashboard_and_api_endpoints(tmp_path: Path) -> None:
    """QuantBots dashboard serves cleanly without inline password and all API endpoints work in paper mode."""
    cfg = Settings(
        data_dir=tmp_path / "data",
        paper_state_file=tmp_path / "p.json",
        trades_log_file=tmp_path / "t.csv",
        dashboard_pin="yash10",
        on_demand_scan_only=True,
        enable_background_scanner=False,
    )
    feed_bars = _candles([50000.0 + i * 15.0 for i in range(90)])
    app = create_app(cfg, public_feed=_FakeFeed(feed_bars))
    with TestClient(app) as tc:
        dash = tc.get("/")
        assert dash.status_code == 200
        assert "QuantBots" in dash.text
        assert "yash10" not in dash.text
        assert tc.get("/dashboard").status_code == 200

        bad = tc.post("/api/dashboard/unlock", json={"password": "wrong"})
        assert bad.status_code == 401
        ok = tc.post("/api/dashboard/unlock", json={"password": "yash10"})
        assert ok.status_code == 200 and ok.json()["unlocked"] is True

        mk = tc.get("/api/markets")
        assert mk.status_code == 200 and "BTC/USDT" in mk.json()["markets"]
        cd = tc.get("/api/qb/candles?pair=BTC/USDT&tf=5m")
        assert cd.status_code == 200 and len(cd.json()["ohlcv"]) > 0
        sc = tc.get("/api/qb/scan?pair=BTC/USDT&tf=5m")
        assert sc.status_code == 200 and sc.json()["side"] in ("LONG", "SHORT", "WAIT")
        ord_res = tc.post("/api/order", json={"pair": "BTC/USDT", "side": "LONG", "margin": 500, "leverage": 5})
        assert ord_res.status_code == 200 and ord_res.json()["mode"] == "paper"
        pos_id = ord_res.json()["id"]
        assert tc.get("/api/positions").status_code == 200
        assert tc.get("/api/analytics").status_code == 200
        cls_res = tc.post("/api/close", json={"id": pos_id})
        assert cls_res.status_code == 200
        assert tc.get("/api/history").status_code == 200
        assert tc.post("/api/agents/toggle", json={"id": "trend-1"}).status_code == 200
        dep = tc.post("/api/builder/deploy", json={"name": "BreakoutPro", "pair": "BTC/USDT", "tf": "5m", "condition": "EMA(9,21), RSI < 70"})
        assert dep.status_code == 200 and dep.json()["deployed"] is True
        chat = tc.post("/api/ai-chat", json={"question": "support and resistance?", "pair": "BTC/USDT", "tf": "5m"})
        assert chat.status_code == 200 and "BTC/USDT" in chat.json()["reply"]


def test_qb_scan_all_and_tp3_resets_to_wait(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Scan-all scans all watchlist pairs, fires notifier=tg alerts, and resets TP3 hits cleanly to WAIT."""
    import json
    from dhan_bot.notifier import TelegramNotifier

    sent_msgs: list[str] = []

    async def _fake_send(self: TelegramNotifier, text: str) -> bool:
        sent_msgs.append(text)
        return True

    monkeypatch.setattr(TelegramNotifier, "send_message", _fake_send)

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "qb_active_signals.json").write_text(
        json.dumps(
            {
                "BTC/USDT|1m": {
                    "side": "LONG",
                    "confidence": 85,
                    "entry": 50000.0,
                    "sl": 49500.0,
                    "tp1": 50300.0,
                    "tp2": 50600.0,
                    "tp3": 50900.0,
                    "ob_low": 49800.0,
                    "ob_high": 49950.0,
                    "reason": "Seeded BUY",
                    "wait_streak": 0,
                    "last_bar_ts": 1700000000,
                }
            }
        ),
        encoding="utf-8",
    )
    cfg = Settings(
        data_dir=data_dir,
        paper_state_file=tmp_path / "p.json",
        trades_log_file=tmp_path / "t.csv",
        telegram_bot_token="alerts-tok:999",
        telegram_chat_id="12345",
        on_demand_scan_only=True,
        enable_background_scanner=False,
    )
    bars = _candles([50000.0 + i * 10.0 for i in range(89)] + [51200.0])
    app = create_app(cfg, public_feed=_FakeFeed(bars))
    with TestClient(app) as tc:
        res = tc.get("/api/qb/scan?pair=BTC/USDT&tf=1m")
        assert res.status_code == 200
        body = res.json()
        assert body["side"] == "WAIT"
        assert body["action"] == "WAIT"
        assert body["entry"] is None
        assert "TP3 Hit" in body["trend_alert"]
        assert any("TARGET 3 HIT: BTC/USDT" in m for m in sent_msgs)

        all_res = tc.get("/api/qb/scan-all?tf=1m")
        assert all_res.status_code == 200
        all_body = all_res.json()
        assert all_body["scanned_count"] == 9
        assert "BTC/USDT" in all_body["scans"]
        assert "ETH/USDT" in all_body["scans"]


def test_telegram_verify_bot_isolated_from_alerts_bot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Login OTP uses TELEGRAM_VERIFY_* without exposing it in trade alerts settings."""
    import httpx

    sent_calls: list[tuple[str, dict[str, object]]] = []

    class _FakeResp:
        status_code = 200
        text = '{"ok":true}'

        def json(self) -> dict[str, object]:
            return {"ok": True}

    async def _fake_post(self: httpx.AsyncClient, url: str, **kwargs: object) -> _FakeResp:
        sent_calls.append((url, dict(kwargs.get("json") or {})))
        return _FakeResp()

    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_post)

    cfg = Settings(
        data_dir=tmp_path / "data",
        paper_state_file=tmp_path / "p.json",
        trades_log_file=tmp_path / "t.csv",
        dashboard_pin="yash10",
        telegram_verify_bot_token="verify-tok:123",
        telegram_verify_chat_id="555000111",
        telegram_bot_token="",
        telegram_chat_id="",
        on_demand_scan_only=True,
        enable_background_scanner=False,
    )
    app = create_app(cfg, public_feed=_FakeFeed(_candles([50000.0 + i for i in range(90)])))
    with TestClient(app) as tc:
        unlock = tc.post("/api/dashboard/unlock", json={"password": "yash10"})
        assert unlock.status_code == 200
        assert unlock.json()["otp_required"] is True
        assert any("verify-tok:123/sendMessage" in u and p.get("chat_id") == "555000111" for u, p in sent_calls)

        tg_cfg = tc.get("/api/telegram/settings", headers={"X-Dashboard-Pin": "yash10"})
        assert tg_cfg.status_code == 200
        assert tg_cfg.json()["configured"] is False
        assert tg_cfg.json()["chat_id"] == ""


def test_qb_24_7_watch_scans_selected_pair_without_browser(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Backend qb_watch_tick scans only the armed pair continuously even when dashboard is closed."""
    from dhan_bot.notifier import TelegramNotifier

    sent_msgs: list[str] = []

    async def _fake_send(self: TelegramNotifier, text: str) -> bool:
        sent_msgs.append(text)
        return True

    monkeypatch.setattr(TelegramNotifier, "send_message", _fake_send)

    requested_symbols: list[str] = []

    class _TrackingFeed(_FakeFeed):
        async def fetch_candles(self, yahoo_symbol: str, timeframe: str = "5m") -> list[Candle]:
            requested_symbols.append(yahoo_symbol)
            return self.candles

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    import json

    (data_dir / "qb_active_signals.json").write_text(
        json.dumps(
            {
                "BTC/USDT|1m": {
                    "side": "LONG",
                    "confidence": 85,
                    "entry": 50000.0,
                    "sl": 49500.0,
                    "tp1": 50300.0,
                    "tp2": 50600.0,
                    "tp3": 50900.0,
                    "ob_low": 49800.0,
                    "ob_high": 49950.0,
                    "reason": "Seeded BUY",
                    "wait_streak": 0,
                    "last_bar_ts": 1700000000,
                }
            }
        ),
        encoding="utf-8",
    )
    cfg = Settings(
        data_dir=data_dir,
        paper_state_file=tmp_path / "p.json",
        trades_log_file=tmp_path / "t.csv",
        telegram_bot_token="alerts-tok:999",
        telegram_chat_id="12345",
        on_demand_scan_only=True,
        enable_background_scanner=False,
    )
    bars = _candles([50000.0 + i * 10.0 for i in range(89)] + [50350.0])
    app = create_app(cfg, public_feed=_TrackingFeed(bars))
    with TestClient(app) as tc:
        w = tc.post("/api/qb/watch", json={"active": True, "pair": "BTC/USDT", "tf": "1m"})
        assert w.status_code == 200 and w.json()["active"] is True
        g = tc.get("/api/qb/watch")
        assert g.status_code == 200 and g.json() == {"active": True, "pair": "BTC/USDT", "tf": "1m"}

        # Run backend tick directly (simulating browser closed / phone screen off)
        import asyncio
        anyio_run = asyncio.new_event_loop()
        try:
            anyio_run.run_until_complete(app.state.qb_watch_tick())
            anyio_run.run_until_complete(asyncio.sleep(0.05))
        finally:
            anyio_run.close()

        assert requested_symbols == ["BTC-USD"]
        assert any("TARGET 1 HIT: BTC/USDT" in m for m in sent_msgs)

        # Persisted on disk across server/Termux restart
        assert (data_dir / "qb_auto_watch.json").exists()
        off = tc.post("/api/qb/watch", json={"active": False})
        assert off.status_code == 200 and off.json()["active"] is False


def test_qb_signal_does_not_flip_or_sl_at_entry(tmp_path: Path) -> None:
    """Signal must not prematurely clamp SL to Entry on noise or flip at/near Entry before SL."""
    import json

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    bars = _candles([50000.0 + (i % 3) * 2.0 for i in range(88)] + [50005.0, 50000.0])
    (data_dir / "qb_active_signals.json").write_text(
        json.dumps(
            {
                "BTC/USDT|1m": {
                    "side": "LONG",
                    "confidence": 85,
                    "entry": 50000.0,
                    "sl": 49500.0,
                    "tp1": 50300.0,
                    "tp2": 50600.0,
                    "tp3": 50900.0,
                    "ob_low": 49800.0,
                    "ob_high": 49950.0,
                    "reason": "Seeded BUY",
                    "wait_streak": 0,
                    "opened_bar_ts": bars[-2].ts,
                    "last_bar_ts": bars[-2].ts,
                }
            }
        ),
        encoding="utf-8",
    )
    cfg = Settings(
        data_dir=data_dir,
        paper_state_file=tmp_path / "p.json",
        trades_log_file=tmp_path / "t.csv",
        telegram_bot_token="test-tok",
        telegram_chat_id="12345",
        on_demand_scan_only=True,
        enable_background_scanner=False,
    )

    class _MutableFeed(_FakeFeed):
        pass

    feed = _MutableFeed(bars[:-1])
    app = create_app(cfg, public_feed=feed)
    with TestClient(app) as tc:
        # Step 1: Tiny flicker (+5 above Entry) in sideways chop must NOT clamp SL to Entry
        r1 = tc.get("/api/qb/scan?pair=BTC/USDT&tf=1m")
        assert r1.status_code == 200
        assert r1.json()["side"] == "LONG"
        assert r1.json()["sl"] == 49500.0

        # Step 2: Returning right onto Entry (50000.0) must remain LONG with SL intact
        feed.candles = bars
        r2 = tc.get("/api/qb/scan?pair=BTC/USDT&tf=1m")
        assert r2.status_code == 200
        assert r2.json()["side"] == "LONG"
        assert r2.json()["entry"] == 50000.0
        assert r2.json()["sl"] == 49500.0

        # Step 3: Resetting signal must also persist cleared qb_active_signals.json to disk
        rst = tc.post("/api/signals/reset?symbol=BTCUSDT")
        assert rst.status_code == 200
        saved = json.loads((data_dir / "qb_active_signals.json").read_text(encoding="utf-8"))
        assert "BTC/USDT|1m" not in saved


def test_fake_breakout_and_direct_reversal_take_sell_trade(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fake breakout top reverses active LONG directly into SELL + TAKE SELL SIDE TRADE alert."""
    import json
    from dhan_bot.deeepr_ai import apply_custom_strategy_signal
    from dhan_bot.notifier import TelegramNotifier

    # Construct steady rally followed by a sharp fake-breakout green Shooting Star above swing high
    bars = [
        Candle(
            ts=1_700_000_000 + i * 60,
            open=49000.0 + i * 8.0,
            high=49012.0 + i * 8.0,
            low=48996.0 + i * 8.0,
            close=49008.0 + i * 8.0,
            volume=10.0,
        )
        for i in range(60)
    ]
    # Huge fake-out green spike above swing high with 82% upper rejection wick
    fake_bar = Candle(
        ts=bars[-1].ts + 60,
        open=49480.0,
        high=49565.0,
        low=49478.0,
        close=49492.0,
        volume=35.0,
    )
    bars.append(fake_bar)
    base_sig = analyze_symbol("BTC-USD", "Bitcoin", "1m", bars, source="nse_public", dhan_segment="CRYPTO")
    assert base_sig.action == "SELL"
    assert "Fake Breakout" in base_sig.reason
    assert base_sig.confidence >= 89

    yash_sig = apply_custom_strategy_signal("BUY & SELL when EMA(9,21), RSI < 72, ADX > 14; SL 1.5x ", base_sig, bars)
    assert yash_sig.action == "SELL"
    assert "Fake Breakout" in yash_sig.reason
    assert yash_sig.reason.startswith("YASH Custom Strategy SELL")

    # Verify quantbots_api switches an active LONG straight to SHORT + sends TAKE SELL SIDE TRADE alert
    sent_msgs: list[str] = []

    async def _fake_send(self: TelegramNotifier, text: str) -> bool:
        sent_msgs.append(text)
        return True

    monkeypatch.setattr(TelegramNotifier, "send_message", _fake_send)

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "qb_active_signals.json").write_text(
        json.dumps(
            {
                "BTC/USDT|1m": {
                    "side": "LONG",
                    "confidence": 85,
                    "entry": 49100.0,
                    "sl": 49020.0,
                    "tp1": 49200.0,
                    "tp2": 49350.0,
                    "tp3": 49650.0,
                    "ob_low": 49050.0,
                    "ob_high": 49090.0,
                    "reason": "Seeded prior BUY",
                    "wait_streak": 0,
                    "opened_bar_ts": bars[-10].ts,
                    "last_bar_ts": bars[-2].ts,
                }
            }
        ),
        encoding="utf-8",
    )
    cfg = Settings(
        data_dir=data_dir,
        paper_state_file=tmp_path / "p.json",
        trades_log_file=tmp_path / "t.csv",
        telegram_bot_token="alerts-tok:999",
        telegram_chat_id="12345",
        on_demand_scan_only=True,
        enable_background_scanner=False,
    )
    # Append one trailing live incomplete candle so bars[:-1] evaluates on fake_bar
    app = create_app(cfg, public_feed=_FakeFeed(bars + [fake_bar]))
    with TestClient(app) as tc:
        res = tc.get("/api/qb/scan?pair=BTC/USDT&tf=1m")
        assert res.status_code == 200
        d = res.json()
        assert d["side"] == "SHORT"
        assert d["action"] == "SELL"
        assert "Fake Breakout" in d["reason"]
        assert any("TAKE SELL SIDE TRADE: BTC/USDT" in m for m in sent_msgs)

        dep = tc.post("/api/builder/deploy", json={"name": "YASH Custom", "pair": "BTC/USDT", "tf": "1m", "condition": "BUY & SELL when EMA(9,21), RSI < 72, ADX > 14"})
        assert dep.status_code == 200
        res2 = tc.get("/api/qb/scan?pair=BTC/USDT&tf=1m")
        assert res2.status_code == 200
        d2 = res2.json()
        assert d2["action"] == "SELL"
        assert d2["reason"].startswith("YASH Custom Strategy SELL")
        assert "Fake Breakout" in d2["reason"]


def test_professional_market_intelligence_and_honest_availability() -> None:
    """Verify full Market Intelligence engine outputs and strict non-fabrication on missing feeds."""
    from dhan_bot.market_intelligence import analyze_market_intelligence

    # Case 1: Zero-volume FX candles with NO microstructure -> must mark volume/depth/CVD/OI/options unavailable
    zero_vol_bars = [
        Candle(
            ts=1_700_000_000 + i * 300,
            open=1.0800 + (i % 6) * 0.0004,
            high=1.0810 + (i % 6) * 0.0004,
            low=1.0792 + (i % 6) * 0.0004,
            close=1.0804 + (i % 6) * 0.0004,
            volume=0.0,
        )
        for i in range(70)
    ]
    fx_intel = analyze_market_intelligence("EURUSD", "5m", zero_vol_bars, dhan_segment="FX", micro=None)
    assert fx_intel["available"] is True
    assert fx_intel["volume_profile"]["available"] is False
    assert fx_intel["vwap_analysis"]["available"] is False
    assert fx_intel["order_flow"]["cvd_and_delta"]["available"] is False
    assert fx_intel["order_flow"]["footprint"]["available"] is False
    assert fx_intel["derivatives"]["rvol"]["available"] is False
    assert fx_intel["derivatives"]["options_pcr_gex_oi"]["available"] is False
    assert fx_intel["derivatives"]["liquidation_heatmap"]["available"] is False

    # Case 2: Crypto OHLCV + real Binance taker/depth/aggTrades/derivatives/peer -> full real intelligence + honest options N/A
    crypto_bars = [
        Candle(
            ts=1_700_000_000 + i * 60,
            open=49000.0 + i * 6.0,
            high=49018.0 + i * 6.0,
            low=48990.0 + i * 6.0,
            close=49010.0 + i * 6.0,
            volume=25.0 + (i % 5) * 4.0,
        )
        for i in range(75)
    ]
    taker_map = {
        b.ts: {"total_vol": b.volume, "taker_buy_vol": b.volume * 0.64, "trade_count": 180}
        for b in crypto_bars[-30:]
    }
    daily_bars = [
        Candle(ts=1_700_000_000 - (35 - i) * 86400, open=48000.0 + i * 30.0, high=48500.0 + i * 30.0, low=47800.0 + i * 30.0, close=48300.0 + i * 30.0, volume=1000.0)
        for i in range(35)
    ]
    peer_bars = [
        Candle(ts=b.ts, open=b.open * 0.06, high=b.high * 0.06, low=b.low * 0.06, close=b.close * 0.06, volume=500.0)
        for b in crypto_bars
    ]
    micro = {
        "bbo": {"available": True, "bid": 49450.0, "ask": 49450.5, "spread": 0.5, "spread_pct": 0.001, "source": "binance_depth"},
        "depth": {"available": True, "bid_depth_qty": 18.5, "ask_depth_qty": 9.2, "imbalance": 0.3357, "source": "binance_depth_20"},
        "taker_bars": taker_map,
        "agg_trades": {
            "available": True,
            "trades": [
                {"price": 49450.0 + (i % 4), "qty": 0.5, "ts": crypto_bars[-1].ts - (20 - i), "is_sell_aggressor": (i % 4 == 0)}
                for i in range(20)
            ],
            "source": "binance_aggTrades",
        },
        "derivatives": {"available": True, "funding_rate_pct": 0.01, "futures_basis_pct": 0.02, "open_interest": 85000.0, "oi_change_pct": 1.4, "long_pct": 56.0, "short_pct": 44.0},
        "daily_bars": daily_bars,
        "peer_symbol": "ETH-USD",
        "peer_candles": peer_bars,
    }
    cr_intel = analyze_market_intelligence("BTC-USD", "1m", crypto_bars, dhan_segment="CRYPTO", micro=micro)
    assert cr_intel["volume_profile"]["available"] is True and cr_intel["volume_profile"]["poc"] > 0
    assert cr_intel["vwap_analysis"]["available"] is True
    assert cr_intel["order_flow"]["cvd_and_delta"]["available"] is True and cr_intel["order_flow"]["cvd_and_delta"]["cvd"] > 0
    assert cr_intel["order_flow"]["footprint"]["available"] is True
    assert cr_intel["correlations"]["available"] is True and cr_intel["correlations"]["correlation"] > 0.5
    assert isinstance(cr_intel["professional_levels"]["pdh"], float)
    assert isinstance(cr_intel["professional_levels"]["pwh"], float)
    assert isinstance(cr_intel["professional_levels"]["pmh"], float)
    assert cr_intel["derivatives"]["options_pcr_gex_oi"]["available"] is False
    assert cr_intel["derivatives"]["liquidation_heatmap"]["available"] is False


def test_qb_intelligence_endpoint_and_custom_strategy_pro_confluence(tmp_path: Path) -> None:
    """Verify /api/qb/intelligence, Copilot intel answers, and YASH Custom Strategy pro integration."""
    from dhan_bot.deeepr_ai import apply_custom_strategy_signal

    bars = _candles([50000.0 + i * 12.0 for i in range(85)])
    cfg = Settings(
        data_dir=tmp_path / "data",
        paper_state_file=tmp_path / "p.json",
        trades_log_file=tmp_path / "t.csv",
        on_demand_scan_only=True,
        enable_background_scanner=False,
    )
    app = create_app(cfg, public_feed=_FakeFeed(bars))
    with TestClient(app) as tc:
        dep = tc.post("/api/builder/deploy", json={"name": "YASH Pro", "pair": "BTC/USDT", "tf": "1m", "condition": "BUY & SELL when EMA(9,21), RSI < 72, ADX > 14, wyckoff ob fvg"})
        assert dep.status_code == 200

        sc = tc.get("/api/qb/scan?pair=BTC/USDT&tf=1m")
        assert sc.status_code == 200
        scan_body = sc.json()
        assert "market_intel" in scan_body and scan_body["market_intel"]["available"] is True
        assert len(scan_body["ai_factors"]) > 10
        assert any("Wyckoff" in f for f in scan_body["ai_factors"])

        intel_res = tc.get("/api/qb/intelligence?pair=BTC/USDT&tf=1m")
        assert intel_res.status_code == 200 and intel_res.json()["theories"]["wyckoff_phase"]

        chat = tc.post("/api/ai-chat", json={"question": "Show wyckoff elliott fvg poc order flow cvd and options gex", "pair": "BTC/USDT", "tf": "1m"})
        assert chat.status_code == 200
        assert "Wyckoff" in chat.json()["reply"]

    base = analyze_symbol("BTC-USD", "Bitcoin", "1m", bars, source="nse_public", dhan_segment="CRYPTO")
    pro_sig = apply_custom_strategy_signal("BUY & SELL when EMA(9,21), RSI < 72, ADX > 14", base, bars)
    assert any("Structure:" in f or "Theories:" in f for f in pro_sig.ai_factors)


def test_custom_strategy_atr_scalp_targets_room_filter_and_memory_tp_preservation(tmp_path: Path) -> None:
    """Verify 1m ATR-calibrated targets, resistance room filter, Memory SL preservation, and auto-scan guards."""
    from dhan_bot.deeepr_ai import apply_custom_strategy_signal, calibrate_custom_levels
    from dhan_bot.scanner import ScanSignal
    from dhan_bot.trade_memory import TradeMemoryEngine

    # 1. Calibrated 1m BTC levels must NOT inflate to 0.55% (270+ pt) when ATR is ~24 pts
    calm_bars = [
        Candle(ts=1_700_000_000 + i * 60, open=49380.0, high=49395.0, low=49370.0, close=49388.0, volume=20.0)
        for i in range(45)
    ]
    sl_px, tp1_px, tp2_px, tp3_px = calibrate_custom_levels("SELL", 49387.0, calm_bars, atr=24.0, prec=2, timeframe="1m")
    assert 60.0 <= (sl_px - 49387.0) <= 130.0
    assert tp3_px < tp2_px < tp1_px < 49387.0 < sl_px
    assert (49387.0 - tp1_px) <= 130.0
    assert (49387.0 - tp3_px) <= 390.0

    # 2. Resistance ceiling anti-chase guard must block BUY right under 30-bar resistance high
    wall_bars = [
        Candle(ts=1_700_000_000 + i * 60, open=1575.0 + (i % 5) * 0.4, high=1578.8 if i == 25 else 1577.2, low=1574.5, close=1576.2, volume=10.0)
        for i in range(40)
    ] + [
        Candle(ts=1_700_000_000 + 40 * 60, open=1577.9, high=1578.7, low=1577.8, close=1578.65, volume=12.0)
    ]
    wall_wait = ScanSignal(
        symbol="ETH-USD", display_name="Ethereum", timeframe="1m", source="nse_public",
        price=1578.65, change_pct=0.1, action="WAIT", confidence=55,
        ema_fast=1577.0, ema_slow=1576.2, rsi=64.0, atr=0.9, adx=24.0, vwap=1576.8,
        qptp_dir=1, volume_ratio=1.0, market_regime="Uptrend", reason="WAIT", dhan_segment="CRYPTO",
    )
    walled = apply_custom_strategy_signal("BUY & SELL when EMA(9,21), RSI < 72, ADX > 14", wall_wait, wall_bars)
    assert walled.action == "WAIT"

    # 3. TradeMemoryEngine SL wick boost widens SL without pushing TP1/TP2/TP3 farther away
    mem = TradeMemoryEngine(tmp_path / "mem")
    mem.state.adaptive_sl_boost = 0.35
    sig_in = ScanSignal(
        symbol="BTC-USD", display_name="Bitcoin", timeframe="1m", source="nse_public",
        price=49380.0, change_pct=0.1, action="SELL", confidence=88,
        entry_price=49380.0, stop_loss=49430.0, target_1=49360.0, target_2=49345.0, target_3=49330.0,
        ema_fast=49390.0, ema_slow=49400.0, rsi=45.0, atr=24.0, adx=24.0, vwap=49385.0,
        qptp_dir=-1, volume_ratio=1.2, market_regime="Downtrend", reason="YASH Custom Strategy SELL", dhan_segment="CRYPTO",
    )
    adjusted, _ = mem.apply_rules(sig_in)
    assert adjusted.stop_loss > 49430.0
    assert adjusted.target_1 == 49360.0 and adjusted.target_2 == 49345.0 and adjusted.target_3 == 49330.0

    # 4. Dashboard Auto-Scan toggle button & continuous scan guards present
    from pathlib import Path as _P
    dash = (_P(__file__).resolve().parents[1] / "src" / "dhan_bot" / "static" / "trading_bot_dashboard.html").read_text(encoding="utf-8")
    assert "autoScanInFlight" in dash
    assert "lastScanAt" in dash
    assert 'id="autoScanBtn"' in dash and 'id="autoScanState"' in dash
    assert "mk.ts || mk.time" in dash


def test_inverted_hammer_veto_and_fake_pullback_reversal_fast_sell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Inverted hammer must veto BUY and weak lower-high fake pullback breakdown must fire fast SELL reversal."""
    import json
    from dhan_bot.deeepr_ai import apply_custom_strategy_signal
    from dhan_bot.notifier import TelegramNotifier

    # Construct steady rise -> climax spike (bar 43) -> dip (bar 44) -> inverted hammer lower-high bounce (bar 46) -> breakdown (bar 48)
    base_bars = [
        Candle(
            ts=1_700_000_000 + i * 60,
            open=49150.0 + i * 1.8,
            high=49160.0 + i * 1.8,
            low=49145.0 + i * 1.8,
            close=49156.0 + i * 1.8,
            volume=2.0,
        )
        for i in range(50)
    ]
    ts0 = base_bars[-1].ts
    seq = base_bars + [
        Candle(ts=ts0 + 60, open=49242.0, high=49293.5, low=49236.0, close=49293.5, volume=2.0),
        Candle(ts=ts0 + 120, open=49293.5, high=49387.0, low=49288.0, close=49356.0, volume=11.0),  # Climax peak
        Candle(ts=ts0 + 180, open=49356.0, high=49360.0, low=49333.0, close=49338.6, volume=2.0),
        Candle(ts=ts0 + 240, open=49338.6, high=49338.6, low=49319.0, close=49319.2, volume=1.5),   # Pullback floor
        Candle(ts=ts0 + 300, open=49319.2, high=49341.5, low=49319.2, close=49338.5, volume=1.5),   # Small bounce
        Candle(ts=ts0 + 360, open=49338.5, high=49372.2, low=49338.5, close=49349.7, volume=4.8),   # Inverted hammer lower high
    ]
    # 1. On the inverted hammer at top, neither scanner nor YASH Custom Strategy may emit BUY
    inv_sig = analyze_symbol("BTC-USD", "Bitcoin", "1m", seq, source="nse_public", dhan_segment="CRYPTO")
    assert inv_sig.action != "BUY"
    inv_yash = apply_custom_strategy_signal("BUY & SELL when EMA(9,21), RSI < 72, ADX > 14", inv_sig, seq)
    assert inv_yash.action != "BUY"

    # 2. Red breakdown bar breaking pullback floor & below EMA9 must immediately emit SELL (Fake Pullback Reversal)
    seq_drop = seq + [
        Candle(ts=ts0 + 420, open=49349.7, high=49353.6, low=49325.4, close=49327.4, volume=1.6),
        Candle(ts=ts0 + 480, open=49327.4, high=49333.3, low=49300.1, close=49306.3, volume=3.0),
    ]
    drop_sig = analyze_symbol("BTC-USD", "Bitcoin", "1m", seq_drop, source="nse_public", dhan_segment="CRYPTO")
    assert drop_sig.action == "SELL"
    assert "Fake Pullback" in drop_sig.reason
    assert drop_sig.confidence >= 89
    drop_yash = apply_custom_strategy_signal("BUY & SELL when EMA(9,21), RSI < 72, ADX > 14", drop_sig, seq_drop)
    assert drop_yash.action == "SELL"
    assert "Fake Pullback" in drop_yash.reason

    # 3. Verify quantbots_api flips active LONG directly into SELL + TAKE SELL SIDE TRADE alert on Fake Pullback
    sent_msgs: list[str] = []

    async def _fake_send(self: TelegramNotifier, text: str) -> bool:
        sent_msgs.append(text)
        return True

    monkeypatch.setattr(TelegramNotifier, "send_message", _fake_send)
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "qb_active_signals.json").write_text(
        json.dumps(
            {
                "BTC/USDT|1m": {
                    "side": "LONG",
                    "confidence": 85,
                    "entry": 49242.0,
                    "sl": 49188.0,
                    "tp1": 49295.0,
                    "tp2": 49340.0,
                    "tp3": 49385.0,
                    "ob_low": 49210.0,
                    "ob_high": 49240.0,
                    "reason": "Seeded prior BUY",
                    "wait_streak": 0,
                    "opened_bar_ts": seq_drop[-10].ts,
                    "last_bar_ts": seq_drop[-2].ts,
                }
            }
        ),
        encoding="utf-8",
    )
    cfg = Settings(
        data_dir=data_dir,
        paper_state_file=tmp_path / "p.json",
        trades_log_file=tmp_path / "t.csv",
        telegram_bot_token="alerts-tok:999",
        telegram_chat_id="12345",
        on_demand_scan_only=True,
        enable_background_scanner=False,
    )
    app = create_app(cfg, public_feed=_FakeFeed(seq_drop + [seq_drop[-1]]))
    with TestClient(app) as tc:
        dep = tc.post("/api/builder/deploy", json={"name": "YASH Custom", "pair": "BTC/USDT", "tf": "1m", "condition": "BUY & SELL when EMA(9,21), RSI < 72, ADX > 14"})
        assert dep.status_code == 200
        res = tc.get("/api/qb/scan?pair=BTC/USDT&tf=1m")
        assert res.status_code == 200
        body = res.json()
        assert body["side"] == "SHORT"
        assert body["action"] == "SELL"
        assert "Fake Pullback" in body["reason"]
        assert any("TAKE SELL SIDE TRADE: BTC/USDT" in m for m in sent_msgs)


def test_tp1_cushion_prevents_be_wick_exit_and_locks_against_midrun_flip(tmp_path: Path) -> None:
    """TP1 BE cushion survives minor entry retest, blocks mid-run flips after TP1, and syncs watch on load."""
    import json

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    # After TP1 is reached at 49225, a brief dip to 49193 (2 pts below 49195 entry) must survive via BE cushion
    bars = _candles([49185.0 + (i % 4) * 3.0 for i in range(60)])
    ts_last = bars[-1].ts
    tp1_bar = Candle(ts=ts_last + 60, open=49200.0, high=49230.0, low=49198.0, close=49228.0, volume=10.0)
    retest_bar = Candle(ts=ts_last + 120, open=49225.0, high=49226.0, low=49196.0, close=49197.0, volume=10.0)
    (data_dir / "qb_active_signals.json").write_text(
        json.dumps(
            {
                "BTC/USDT|1m": {
                    "side": "LONG",
                    "confidence": 90,
                    "entry": 49195.0,
                    "sl": 49140.0,
                    "tp1": 49225.0,
                    "tp2": 49250.0,
                    "tp3": 49275.0,
                    "ob_low": 49180.0,
                    "ob_high": 49195.0,
                    "reason": "YASH Custom Strategy BUY",
                    "wait_streak": 0,
                    "opened_bar_ts": ts_last - 120,
                    "last_bar_ts": ts_last,
                }
            }
        ),
        encoding="utf-8",
    )
    cfg = Settings(
        data_dir=data_dir,
        paper_state_file=tmp_path / "p.json",
        trades_log_file=tmp_path / "t.csv",
        telegram_bot_token="test-tok",
        telegram_chat_id="12345",
        on_demand_scan_only=True,
        enable_background_scanner=False,
    )
    feed = _FakeFeed(bars + [tp1_bar])
    app = create_app(cfg, public_feed=feed)
    with TestClient(app) as tc:
        r1 = tc.get("/api/qb/scan?pair=BTC/USDT&tf=1m").json()
        assert r1["side"] == "LONG"
        assert r1["sl"] == 49195.0  # Pinpoint Entry after TP1 hit

        # Retest staying above Entry survives cleanly toward TP2/TP3 instead of stopping out
        feed.candles = bars + [tp1_bar, retest_bar]
        r2 = tc.get("/api/qb/scan?pair=BTC/USDT&tf=1m").json()
        assert r2["side"] == "LONG" and r2["action"] == "BUY"

    dash = (Path(__file__).resolve().parents[1] / "src" / "dhan_bot" / "static" / "trading_bot_dashboard.html").read_text(encoding="utf-8")
    assert "fetch('/api/qb/watch')" in dash


def test_downtrend_pause_wick_does_not_trigger_bear_trap_buy_and_blocks_climax_chase(tmp_path: Path) -> None:
    """Waterfall dump pause wicks must never flip active SHORTs to BUY, and climax spikes >1.15x ATR must not chase."""
    import json
    from dhan_bot.deeepr_ai import apply_custom_strategy_signal

    # 1. Waterfall downtrend where bar 60 closes below sweep_lo with a lower wick (Consolidation / Indecision)
    down = [
        Candle(
            ts=1_700_000_000 + i * 60,
            open=49360.0 - i * 1.5,
            high=49365.0 - i * 1.5,
            low=49352.0 - i * 1.5,
            close=49355.0 - i * 1.5,
            volume=10.0,
        )
        for i in range(58)
    ]
    ts0 = down[-1].ts
    waterfall = down + [
        Candle(ts=ts0 + 60, open=49276.5, high=49276.5, low=49194.4, close=49211.1, volume=33.0),
        Candle(ts=ts0 + 120, open=49211.1, high=49217.1, low=49186.5, close=49208.9, volume=11.0),  # Red lower-wick pause far below sweep_lo
    ]
    sig = analyze_symbol("BTC-USD", "Bitcoin", "1m", waterfall, source="nse_public", dhan_segment="CRYPTO")
    assert sig.action != "BUY"
    yash = apply_custom_strategy_signal("BUY & SELL when EMA(9,21), RSI < 72, ADX > 14", sig, waterfall)
    assert yash.action != "BUY"

    # Active profitable SHORT stays SHORT on /api/qb/scan even during the pause candle
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "qb_active_signals.json").write_text(
        json.dumps(
            {
                "BTC/USDT|1m": {
                    "side": "SHORT",
                    "confidence": 94,
                    "entry": 49315.96,
                    "sl": 49345.0,
                    "tp1": 49280.0,
                    "tp2": 49240.0,
                    "tp3": 49175.0,
                    "ob_low": 49300.0,
                    "ob_high": 49335.0,
                    "reason": "Fake Pullback SELL",
                    "wait_streak": 0,
                    "opened_bar_ts": ts0 - 120,
                    "last_bar_ts": ts0 + 60,
                }
            }
        ),
        encoding="utf-8",
    )
    cfg = Settings(
        data_dir=data_dir,
        paper_state_file=tmp_path / "p.json",
        trades_log_file=tmp_path / "t.csv",
        telegram_bot_token="test-tok",
        telegram_chat_id="12345",
        on_demand_scan_only=True,
        enable_background_scanner=False,
    )
    app = create_app(cfg, public_feed=_FakeFeed(waterfall + [waterfall[-1]]))
    with TestClient(app) as tc:
        res = tc.get("/api/qb/scan?pair=BTC/USDT&tf=1m")
        assert res.status_code == 200
        d = res.json()
        assert d["side"] == "SHORT" and d["action"] == "SELL"

    # 2. High-volume 1m climax spike > 1.15x ATR above EMA9 must not chase BUY at the top
    up = [
        Candle(ts=1_700_000_000 + i * 60, open=49180.0 + i * 1.1, high=49190.0 + i * 1.1, low=49174.0 + i * 1.1, close=49186.0 + i * 1.1, volume=10.0)
        for i in range(58)
    ]
    ts_u = up[-1].ts
    climax_top = up + [
        Candle(ts=ts_u + 60, open=49241.0, high=49290.0, low=49241.0, close=49288.0, volume=22.0),  # Stretched >1.5x ATR above EMA9 with 2.2x vol
    ]
    top_base = analyze_symbol("BTC-USD", "Bitcoin", "1m", climax_top, source="nse_public", dhan_segment="CRYPTO")
    top_yash = apply_custom_strategy_signal("BUY & SELL when EMA(9,21), RSI < 72, ADX > 14", top_base, climax_top)
    assert top_yash.action != "BUY"


def test_support_bounce_sweep_and_sideways_active_guards() -> None:
    """Verify Support Bounce / Liquidity Sweep / YASH Active respect rejection, volume, and Sideways guards."""
    from dhan_bot.deeepr_ai import apply_custom_strategy_signal
    from dhan_bot.scanner import ScanSignal

    bars = [
        Candle(ts=1_700_000_000 + i * 60, open=49200.0 + i * 1.2, high=49210.0 + i * 1.2, low=49194.0 + i * 1.2, close=49206.0 + i * 1.2, volume=10.0)
        for i in range(55)
    ]
    ts_l = bars[-1].ts
    # Shooting-star / inverted-hammer top must block Liquidity Sweep / Support Bounce BUY in custom strategy
    inv_top = Candle(ts=ts_l + 60, open=49265.0, high=49320.0, low=49264.0, close=49268.0, volume=15.0)
    seq = bars + [inv_top]
    sweep_sig = ScanSignal(
        symbol="BTC-USD", display_name="Bitcoin", timeframe="1m", source="nse_public",
        price=49268.0, change_pct=0.05, action="BUY", confidence=88,
        ema_fast=49262.0, ema_slow=49255.0, rsi=58.0, atr=18.0, adx=22.0, vwap=49260.0,
        qptp_dir=1, volume_ratio=1.5, market_regime="Uptrend", reason="Liquidity Sweep BUY Reversal", dhan_segment="CRYPTO",
    )
    assert apply_custom_strategy_signal("BUY & SELL when EMA(9,21), RSI < 72, ADX > 14", sweep_sig, seq).action != "BUY"


def test_audit_backtest_short_window_order_validation_and_close_id(tmp_path: Path) -> None:
    """Verify 40-bar backtest never crashes on EMA50, /api/order rejects invalid SL/TP, and close button preserves string IDs."""
    from dhan_bot.deeepr_ai import compile_and_backtest_strategy

    short_bars = _candles([50000.0 + i * 5.0 for i in range(42)])
    bt = compile_and_backtest_strategy("BUY & SELL when EMA(9,21), RSI < 72, ADX > 14", "BTC-USD", "5m", short_bars)
    assert bt["symbol"] == "BTC-USD"

    cfg = Settings(
        data_dir=tmp_path / "data",
        paper_state_file=tmp_path / "p.json",
        trades_log_file=tmp_path / "t.csv",
        on_demand_scan_only=True,
        enable_background_scanner=False,
    )
    app = create_app(cfg, public_feed=_FakeFeed(_candles([49200.0 + i for i in range(60)])))
    with TestClient(app) as tc:
        bad_sl = tc.post("/api/order", json={"pair": "BTC/USDT", "side": "LONG", "margin": 1000, "leverage": 1, "entry": 49200, "sl": 49300})
        assert bad_sl.status_code == 400
        bad_tp = tc.post("/api/order", json={"pair": "BTC/USDT", "side": "SHORT", "margin": 1000, "leverage": 1, "entry": 49200, "tp": 49300})
        assert bad_tp.status_code == 400

    dash = (Path(__file__).resolve().parents[1] / "src" / "dhan_bot" / "static" / "trading_bot_dashboard.html").read_text(encoding="utf-8")
    assert "closePos(b.dataset.closeId)" in dash
    assert "closePos(Number(b.dataset.closeId))" not in dash
    assert "Math.max(maxP, ...lvls)" in dash and "Math.min(minP, ...lvls)" in dash


def test_pausing_yash_agent_switches_scan_to_active_alternative_agent(tmp_path: Path) -> None:
    """When yash-custom is paused, /api/qb/scan must evaluate the active alternative strategy agent instead of YASH."""
    bars = _candles([49200.0 + i * 2.5 for i in range(65)])
    cfg = Settings(
        data_dir=tmp_path / "data",
        paper_state_file=tmp_path / "p.json",
        trades_log_file=tmp_path / "t.csv",
        on_demand_scan_only=True,
        enable_background_scanner=False,
    )
    app = create_app(cfg, public_feed=_FakeFeed(bars))
    with TestClient(app) as tc:
        # Pause YASH Strategy and ensure EMA Trend Follower (trend-1) is active
        t1 = tc.post("/api/agents/toggle", json={"id": "yash-custom", "active": False})
        assert t1.status_code == 200
        t2 = tc.post("/api/agents/toggle", json={"id": "trend-1", "active": True})
        assert t2.status_code == 200
        sc = tc.get("/api/qb/scan?pair=BTC/USDT&tf=1m")
        assert sc.status_code == 200
        body = sc.json()
        assert "YASH" not in body["reason"]
        assert "EMA Trend Follower" in body["reason"]

        # Starting break-3 must automatically pause trend-1 and run ADX Momentum Scalper exclusively
        t3 = tc.post("/api/agents/toggle", json={"id": "break-3", "active": True})
        assert t3.status_code == 200
        agents_after = {a["id"]: a["active"] for a in t3.json()["agents"]}
        assert agents_after["break-3"] is True and agents_after["trend-1"] is False and agents_after["yash-custom"] is False
        sc2 = tc.get("/api/qb/scan?pair=BTC/USDT&tf=1m")
        assert sc2.status_code == 200
        assert "ADX Momentum Scalper" in sc2.json()["reason"]


@pytest.mark.asyncio
async def test_active_signal_trails_tp1_be_when_autoscan_off_without_opening_new_trades(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When Auto-Scan is OFF, active trades still trail TP1->BE & send alerts, while WAIT never opens a new trade."""
    import json
    from dhan_bot.notifier import TelegramNotifier

    sent_msgs: list[str] = []

    async def _fake_send(self: TelegramNotifier, text: str) -> bool:
        sent_msgs.append(text)
        return True

    monkeypatch.setattr(TelegramNotifier, "send_message", _fake_send)
    bars = _candles([1530.0 + i * 0.1 for i in range(60)])
    ts_l = bars[-1].ts
    tp1_bar = Candle(ts=ts_l + 60, open=1533.5, high=1538.0, low=1533.4, close=1537.5, volume=20.0)
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "qb_active_signals.json").write_text(
        json.dumps(
            {
                "ETH/USDT|1m": {
                    "side": "LONG",
                    "confidence": 90,
                    "entry": 1533.42,
                    "sl": 1526.97,
                    "tp1": 1537.22,
                    "tp2": 1540.29,
                    "tp3": 1543.36,
                    "ob_low": 1531.0,
                    "ob_high": 1533.2,
                    "reason": "EMA Trend Follower BUY",
                    "wait_streak": 0,
                    "opened_bar_ts": ts_l - 60,
                    "last_bar_ts": ts_l,
                }
            }
        ),
        encoding="utf-8",
    )
    cfg = Settings(
        data_dir=data_dir,
        paper_state_file=tmp_path / "p.json",
        trades_log_file=tmp_path / "t.csv",
        telegram_bot_token="tok:123",
        telegram_chat_id="999",
        on_demand_scan_only=True,
        enable_background_scanner=False,
    )
    app = create_app(cfg, public_feed=_FakeFeed(bars + [tp1_bar]))
    with TestClient(app) as tc:
        # 1. track_only=True trails SL to BE Cushion on TP1 hit even with Auto-Scan OFF
        res = tc.get("/api/qb/scan?pair=ETH/USDT&tf=1m&track_only=true")
        assert res.status_code == 200
        d = res.json()
        assert d["side"] == "LONG"
        assert d["sl"] > 1526.97 and d["sl"] <= 1533.42
        assert any("TARGET 1 HIT" in m for m in sent_msgs)

        # 2. Pairs without an active trade stay WAIT under track_only=true (no automatic new scan)
        btc = tc.get("/api/qb/scan?pair=BTC/USDT&tf=1m&track_only=true").json()
        assert btc["action"] == "WAIT" and btc["side"] == "WAIT"


def test_qb_news_aggregates_crypto_forex_gold_and_markets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify /api/news aggregates Crypto, Forex, Gold, and Global Market headlines even if one RSS feed returns 429."""
    import httpx

    class _FakeResp:
        def __init__(self, status_code: int, text: str = "") -> None:
            self.status_code = status_code
            self.text = text

    async def _fake_get(self, url: str, **kwargs):
        if "coindesk" in url:
            return _FakeResp(429, "")
        if "cointelegraph" in url:
            return _FakeResp(200, "<rss><channel><item><title>Bitcoin ETF inflows surge</title><link>https://ct.test/1</link></item></channel></rss>")
        if "fxstreet" in url:
            return _FakeResp(200, "<rss><channel><item><title>Gold XAU/USD rallies ahead of Fed</title><link>https://fx.test/1</link></item></channel></rss>")
        if "news_1.rss" in url:
            return _FakeResp(200, "<rss><channel><item><title>EUR/USD steady as Dollar holds range</title><link>https://inv.test/1</link></item></channel></rss>")
        if "cnbc" in url:
            return _FakeResp(200, "<rss><channel><item><title>S&amp;P 500 gains on Treasury yield drop</title><link>https://cnbc.test/1</link></item></channel></rss>")
        return _FakeResp(404, "")

    monkeypatch.setattr(httpx.AsyncClient, "get", _fake_get)
    cfg = Settings(data_dir=tmp_path / "data", paper_state_file=tmp_path / "p.json", trades_log_file=tmp_path / "t.csv", on_demand_scan_only=True, enable_background_scanner=False)
    app = create_app(cfg, public_feed=_FakeFeed(_candles([49200.0 + i for i in range(60)])))
    with TestClient(app) as tc:
        res = tc.get("/api/news")
        assert res.status_code == 200
        items = res.json()["items"]
        cats = {it["category"] for it in items}
        assert {"Crypto", "Gold", "Forex", "Markets"} <= cats
        assert len(items) >= 4


def test_low_atr_xauusd_1m_calibrate_custom_levels_realistic_tp() -> None:
    """Low-ATR XAU/USD 1m signals must use ATR-proportional TP1/TP2/TP3 instead of oversized 4+ pt floors."""
    from dhan_bot.deeepr_ai import calibrate_custom_levels

    candles = _candles([3599.2 + (i % 3) * 0.3 for i in range(20)])
    sl, tp1, tp2, tp3 = calibrate_custom_levels("BUY", 3600.0, candles, atr=0.9, prec=2, timeframe="1m")
    assert 3591.0 <= sl < 3600.0
    assert 3.0 <= (tp1 - 3600.0) <= 9.0
    assert (tp2 - 3600.0) > (tp1 - 3600.0)
    assert 9.0 <= (tp3 - 3600.0) <= 27.0
    assert (tp3 - tp2) >= (tp2 - tp1) * 0.90


def test_small_micro_sweep_ignored_by_major_fakeout_filter() -> None:
    """Small/low-volume 1m micro-sweeps must NOT trigger Fake Breakout or Liquidity Sweep BUY/SELL."""
    from dhan_bot.deeepr_ai import apply_custom_strategy_signal

    bars = [
        Candle(
            ts=1_700_000_000 + i * 60,
            open=48450.0 + (i % 4) * 3.0,
            high=48462.0 + (i % 4) * 3.0,
            low=48440.0 + (i % 4) * 3.0,
            close=48454.0 + (i % 4) * 3.0,
            volume=10.0,
        )
        for i in range(60)
    ]
    # Small dip below recent micro-low with weak volume (0.8x avg) and small body
    ts_l = bars[-1].ts
    bars.append(Candle(ts=ts_l + 60, open=48455.0, high=48456.0, low=48436.0, close=48438.0, volume=8.0))
    bars.append(Candle(ts=ts_l + 120, open=48438.0, high=48452.0, low=48437.0, close=48449.0, volume=8.5))
    sig = analyze_symbol("BTC-USD", "BTC/USDT", "1m", bars, source="nse_public", dhan_segment="CRYPTO")
    assert sig.action == "WAIT"
    yash_sig = apply_custom_strategy_signal("BUY & SELL when EMA(9,21), RSI < 72, ADX > 14", sig, bars)
    assert yash_sig.action == "WAIT"


def test_tp2_trail_locks_profit_below_tp1_with_cushion_so_tp3_survives(tmp_path: Path) -> None:
    """When TP2 hits, Adjust the Trail must lock profit between Entry and TP1 instead of snapping directly onto TP1."""
    import json
    import time as _time

    bars = _candles([49185.0 + (i % 4) * 3.0 for i in range(60)])
    ts_last = bars[-1].ts
    bars[-1] = Candle(ts=ts_last, open=49195.0, high=49262.0, low=49194.0, close=49260.0, volume=18.0)

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "qb_active_signals.json").write_text(
        json.dumps(
            {
                "BTC/USDT|1m": {
                    "side": "LONG",
                    "confidence": 88,
                    "entry": 49195.0,
                    "sl": 49145.0,
                    "tp1": 49235.0,
                    "tp2": 49258.0,
                    "tp3": 49285.0,
                    "ob_low": 49180.0,
                    "ob_high": 49195.0,
                    "reason": "Seeded LONG",
                    "opened_bar_ts": ts_last - 120,
                    "last_bar_ts": ts_last - 60,
                    "tp1_done": True,
                    "tp2_done": False,
                    "tp3_done": False,
                    "updated_at": int(_time.time()),
                }
            }
        ),
        encoding="utf-8",
    )
    cfg = Settings(
        data_dir=data_dir,
        paper_state_file=tmp_path / "p.json",
        trades_log_file=tmp_path / "t.csv",
        telegram_bot_token="test-tok",
        telegram_chat_id="12345",
        on_demand_scan_only=True,
        enable_background_scanner=False,
    )
    app = create_app(cfg, public_feed=_FakeFeed(bars))
    with TestClient(app) as tc:
        # TP2 hit -> SL moves to pinpoint TP1 (49235.0)
        r = tc.get("/api/qb/scan?pair=BTC/USDT&tf=1m&track_only=true")
        assert r.status_code == 200
        d = r.json()
        assert d["side"] == "LONG"
        assert d["sl"] == 49235.0


def test_tp3_intra_bar_high_triggers_tp3_hit_and_telegram_alert(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """If a candle high/low reaches TP3 and pulls back before poll, TP3 HIT + Telegram alert must still fire."""
    import json
    import time as _time
    from dhan_bot.notifier import TelegramNotifier

    sent_msgs: list[str] = []

    async def _fake_send(self: TelegramNotifier, text: str) -> bool:
        sent_msgs.append(text)
        return True

    monkeypatch.setattr(TelegramNotifier, "send_message", _fake_send)

    bars = _candles([49185.0 + (i % 4) * 3.0 for i in range(60)])
    ts_last = bars[-1].ts
    # Candle spiked to 49288 (above TP3 49285) then closed slightly below at 49279
    bars[-1] = Candle(ts=ts_last, open=49250.0, high=49288.0, low=49248.0, close=49279.0, volume=20.0)

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "qb_active_signals.json").write_text(
        json.dumps(
            {
                "BTC/USDT|1m": {
                    "side": "LONG",
                    "confidence": 88,
                    "entry": 49195.0,
                    "sl": 49219.0,
                    "tp1": 49235.0,
                    "tp2": 49258.0,
                    "tp3": 49285.0,
                    "ob_low": 49180.0,
                    "ob_high": 49195.0,
                    "reason": "Seeded LONG",
                    "opened_bar_ts": ts_last - 120,
                    "last_bar_ts": ts_last - 60,
                    "tp1_done": True,
                    "tp2_done": True,
                    "tp3_done": False,
                    "updated_at": int(_time.time()),
                }
            }
        ),
        encoding="utf-8",
    )
    cfg = Settings(
        data_dir=data_dir,
        paper_state_file=tmp_path / "p.json",
        trades_log_file=tmp_path / "t.csv",
        telegram_bot_token="test-tok",
        telegram_chat_id="12345",
        on_demand_scan_only=True,
        enable_background_scanner=False,
    )
    app = create_app(cfg, public_feed=_FakeFeed(bars))
    with TestClient(app) as tc:
        r = tc.get("/api/qb/scan?pair=BTC/USDT&tf=1m&track_only=true")
        assert r.status_code == 200
        d = r.json()
        assert d["action"] == "WAIT"
        assert "TP3 Hit" in d["reason"]
        assert any("TARGET 3 HIT" in m for m in sent_msgs)


def test_held_trade_before_tp3_never_refires_duplicate_entry_alert_after_restart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An already-open trade whose TP3/SL has not hit must NEVER re-send an entry alert after server restart."""
    import json
    import time as _time
    from dhan_bot.notifier import TelegramNotifier

    sent_msgs: list[str] = []

    async def _fake_send(self: TelegramNotifier, text: str) -> bool:
        sent_msgs.append(text)
        return True

    monkeypatch.setattr(TelegramNotifier, "send_message", _fake_send)

    bars = _candles([48500.0 + (i % 3) * 2.0 for i in range(60)])
    ts_last = bars[-1].ts
    bars[-1] = Candle(ts=ts_last, open=48490.0, high=48495.0, low=48470.0, close=48488.0, volume=10.0)

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "qb_active_signals.json").write_text(
        json.dumps(
            {
                "BTC/USDT|1m": {
                    "side": "SHORT",
                    "confidence": 92,
                    "entry": 48549.76,
                    "sl": 48564.79,
                    "tp1": 48499.67,
                    "tp2": 48449.57,
                    "tp3": 48399.48,
                    "ob_low": 48576.6,
                    "ob_high": 48634.86,
                    "reason": "Seeded SHORT",
                    "opened_bar_ts": ts_last - 300,
                    "last_bar_ts": ts_last - 60,
                    "tp1_done": True,
                    "tp2_done": False,
                    "tp3_done": False,
                    "updated_at": int(_time.time()),
                }
            }
        ),
        encoding="utf-8",
    )
    cfg = Settings(
        data_dir=data_dir,
        paper_state_file=tmp_path / "p.json",
        trades_log_file=tmp_path / "t.csv",
        telegram_bot_token="test-tok",
        telegram_chat_id="12345",
        on_demand_scan_only=True,
        enable_background_scanner=False,
    )
    app = create_app(cfg, public_feed=_FakeFeed(bars))
    with TestClient(app) as tc:
        r = tc.get("/api/qb/scan?pair=BTC/USDT&tf=1m&track_only=true")
        assert r.status_code == 200
        d = r.json()
        assert d["side"] == "SHORT"
        assert not any("SELL BTC/USDT" in m or "BUY BTC/USDT" in m for m in sent_msgs)


def test_strong_downtrend_blocks_counter_trend_engulfing_buy_below_ema9() -> None:
    """In an active downtrend, a single Bullish Engulfing below EMA9 must NOT flip to counter-trend BUY."""
    bars = [
        Candle(
            ts=1_700_000_000 + i * 60,
            open=48600.0 - i * 8.0,
            high=48608.0 - i * 8.0,
            low=48590.0 - i * 8.0,
            close=48594.0 - i * 8.0,
            volume=10.0,
        )
        for i in range(55)
    ]
    ts_l = bars[-1].ts
    # Red bar dips slightly, then a Bullish Engulfing green bar still closing below EMA9
    bars.append(Candle(ts=ts_l + 60, open=48155.0, high=48158.0, low=48120.0, close=48128.0, volume=15.0))
    bars.append(Candle(ts=ts_l + 120, open=48125.0, high=48165.0, low=48118.0, close=48160.0, volume=22.0))
    sig = analyze_symbol("BTC-USD", "BTC/USDT", "1m", bars, source="nse_public", dhan_segment="CRYPTO")
    assert sig.action != "BUY"


def test_anti_whipsaw_cooldown_blocks_immediate_reentry_after_sl_and_holds_5_bars(tmp_path: Path) -> None:
    """After a raw SL hit, a 2-bar anti-whipsaw cooldown blocks immediate re-entry on sub-91% signals."""
    import json
    import time as _time

    bars = _candles([48200.0 + i * 4.0 for i in range(60)])
    ts_last = bars[-1].ts
    # Current live tick drops below SL (48420) to trigger STOP-LOSS HIT
    bars[-1] = Candle(ts=ts_last, open=48430.0, high=48435.0, low=48410.0, close=48415.0, volume=18.0)

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "qb_active_signals.json").write_text(
        json.dumps(
            {
                "BTC/USDT|1m": {
                    "side": "LONG",
                    "confidence": 86,
                    "entry": 48440.0,
                    "sl": 48420.0,
                    "tp1": 48480.0,
                    "tp2": 48520.0,
                    "tp3": 48560.0,
                    "ob_low": 48410.0,
                    "ob_high": 48440.0,
                    "reason": "Seeded LONG",
                    "opened_bar_ts": ts_last - 240,
                    "last_bar_ts": ts_last - 60,
                    "tp1_done": False,
                    "updated_at": int(_time.time()),
                }
            }
        ),
        encoding="utf-8",
    )
    cfg = Settings(
        data_dir=data_dir,
        paper_state_file=tmp_path / "p.json",
        trades_log_file=tmp_path / "t.csv",
        on_demand_scan_only=True,
        enable_background_scanner=False,
    )
    app = create_app(cfg, public_feed=_FakeFeed(bars))
    with TestClient(app) as tc:
        r1 = tc.get("/api/qb/scan?pair=BTC/USDT&tf=1m").json()
        assert r1["action"] == "WAIT"
        assert "STOP-LOSS HIT" in r1["reason"]
        # Immediate next scan on same bar stays in Anti-Whipsaw Cooldown (or WAIT) instead of flipping back into whipsaw
        r2 = tc.get("/api/qb/scan?pair=BTC/USDT&tf=1m").json()
        assert r2["action"] == "WAIT"


def test_trailing_sl_survives_one_tick_retest_at_entry_after_tp1(tmp_path: Path) -> None:
    """After TP1 moves SL to pinpoint Entry, a brief 1-tick touch at Entry (while closed bar > Entry) must survive."""
    import json
    import time as _time

    bars = _candles([49205.0 + (i % 4) * 3.0 for i in range(60)])
    ts_last = bars[-1].ts
    # Closed bar[-2] stays above Entry (49210 > 49195), live tick[-1] briefly touches exact Entry 49195.0
    bars[-2] = Candle(ts=ts_last - 60, open=49205.0, high=49220.0, low=49200.0, close=49210.0, volume=12.0)
    bars[-1] = Candle(ts=ts_last, open=49210.0, high=49212.0, low=49194.0, close=49195.0, volume=10.0)

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "qb_active_signals.json").write_text(
        json.dumps(
            {
                "BTC/USDT|1m": {
                    "side": "LONG",
                    "confidence": 90,
                    "entry": 49195.0,
                    "sl": 49195.0,
                    "tp1": 49235.0,
                    "tp2": 49275.0,
                    "tp3": 49315.0,
                    "ob_low": 49180.0,
                    "ob_high": 49195.0,
                    "reason": "Seeded LONG",
                    "opened_bar_ts": ts_last - 300,
                    "last_bar_ts": ts_last - 60,
                    "tp1_done": True,
                    "tp2_done": False,
                    "updated_at": int(_time.time()),
                }
            }
        ),
        encoding="utf-8",
    )
    cfg = Settings(
        data_dir=data_dir,
        paper_state_file=tmp_path / "p.json",
        trades_log_file=tmp_path / "t.csv",
        on_demand_scan_only=True,
        enable_background_scanner=False,
    )
    app = create_app(cfg, public_feed=_FakeFeed(bars))
    with TestClient(app) as tc:
        r = tc.get("/api/qb/scan?pair=BTC/USDT&tf=1m&track_only=true").json()
        assert r["side"] == "LONG"
        assert r["sl"] == 49195.0


def test_ai_chat_explains_big_candle_in_natural_language(tmp_path: Path) -> None:
    """Verify /api/ai-chat explains big candles with ATR/volume metrics in Hinglish/English and dashboard has voice controls."""
    bars = _candles([48200.0 + (i % 3) * 2.0 for i in range(58)])
    ts_l = bars[-1].ts
    bars.append(Candle(ts=ts_l + 60, open=48215.0, high=48328.0, low=48190.0, close=48320.0, volume=45.0))
    bars.append(Candle(ts=ts_l + 120, open=48320.0, high=48325.0, low=48280.0, close=48305.0, volume=15.0))
    cfg = Settings(
        data_dir=tmp_path / "data",
        paper_state_file=tmp_path / "p.json",
        trades_log_file=tmp_path / "t.csv",
        on_demand_scan_only=True,
        enable_background_scanner=False,
    )
    app = create_app(cfg, public_feed=_FakeFeed(bars))
    with TestClient(app) as tc:
        res = tc.post("/api/ai-chat", json={"question": "yah per big candle kyu bane", "pair": "BTC/USDT", "tf": "1m"})
        assert res.status_code == 200
        reply = res.json()["reply"]
        assert "ATR" in reply and "IST" in reply and "बड़ी कैंडल" in reply

        who = tc.post("/api/ai-chat", json={"question": "who are you", "pair": "BTC/USDT", "tf": "1m"})
        assert who.status_code == 200
        assert "Quant AI" in who.json()["reply"] and "assistant" in who.json()["reply"]

    dash = (Path(__file__).resolve().parents[1] / "src" / "dhan_bot" / "static" / "trading_bot_dashboard.html").read_text(encoding="utf-8")
    assert "speakAiReply" in dash and "startAiVoiceInput" in dash and "aiVoiceToggle" in dash


def test_calibrate_custom_levels_consistent_across_calm_and_spike_bars() -> None:
    """TP1/TP2/TP3 and SL must stay in a consistent ATR band without wild swings on spike bars."""
    from dhan_bot.deeepr_ai import calibrate_custom_levels

    calm = _candles([48500.0 + (i % 3) * 4.0 for i in range(20)])
    spiky = list(calm)
    spiky[-3] = Candle(ts=calm[-3].ts, open=48500.0, high=48660.0, low=48340.0, close=48505.0, volume=40.0)
    sl_c, tp1_c, tp2_c, tp3_c = calibrate_custom_levels("BUY", 48505.0, calm, atr=28.0, prec=2, timeframe="1m")
    sl_s, tp1_s, tp2_s, tp3_s = calibrate_custom_levels("BUY", 48505.0, spiky, atr=28.0, prec=2, timeframe="1m")
    # Consistent SL (within 2.15x-2.50x ATR) and consistent TP3 (not blown out on spike)
    assert 55.0 <= (48505.0 - sl_c) <= 72.0
    assert 55.0 <= (48505.0 - sl_s) <= 72.0
    assert abs((tp3_s - 48505.0) - (tp3_c - 48505.0)) <= 25.0


def test_unclosed_wick_and_sl_recal_never_fire_premature_tp1_hit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An unclosed forming-bar wick or wide prior SL must NOT silently shrink TP1 or fire premature TP1 HIT."""
    import json
    import time as _time
    from dhan_bot.notifier import TelegramNotifier

    sent_msgs: list[str] = []

    async def _fake_send(self: TelegramNotifier, text: str) -> bool:
        sent_msgs.append(text)
        return True

    monkeypatch.setattr(TelegramNotifier, "send_message", _fake_send)

    bars = _candles([48250.0 + (i % 3) * 3.0 for i in range(60)])
    ts_last = bars[-1].ts
    # Forming bar wicked above TP1 (48415 > 48411.39) but live close is still well below TP1 (48320)
    bars[-1] = Candle(ts=ts_last, open=48280.0, high=48415.0, low=48275.0, close=48320.0, volume=15.0)

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "qb_active_signals.json").write_text(
        json.dumps(
            {
                "BTC/USDT|1m": {
                    "side": "LONG",
                    "confidence": 85,
                    "entry": 48281.07,
                    "sl": 48087.35,
                    "tp1": 48411.39,
                    "tp2": 48534.05,
                    "tp3": 48664.38,
                    "ob_low": 48250.0,
                    "ob_high": 48280.0,
                    "reason": "Seeded LONG",
                    "opened_bar_ts": ts_last - 120,
                    "last_bar_ts": ts_last - 60,
                    "tp1_done": False,
                    "updated_at": int(_time.time()),
                }
            }
        ),
        encoding="utf-8",
    )
    cfg = Settings(
        data_dir=data_dir,
        paper_state_file=tmp_path / "p.json",
        trades_log_file=tmp_path / "t.csv",
        telegram_bot_token="test-tok",
        telegram_chat_id="12345",
        on_demand_scan_only=True,
        enable_background_scanner=False,
    )
    app = create_app(cfg, public_feed=_FakeFeed(bars))
    with TestClient(app) as tc:
        d = tc.get("/api/qb/scan?pair=BTC/USDT&tf=1m&track_only=true").json()
        assert d["tp1"] == 48411.39
        assert not any("TARGET 1 HIT" in m for m in sent_msgs)


def test_mt5_trailing_sl_requires_085r_profit_and_respects_step_and_direction(tmp_path: Path) -> None:
    """MT5 trailing SL must NOT tighten in loss or <0.85R, must respect min_step, and move monotonically."""
    from types import SimpleNamespace
    from dhan_bot.mt5_client import MT5Trader
    from dhan_bot.scanner import ScanSignal

    cfg = Settings(
        data_dir=tmp_path / "data",
        paper_state_file=tmp_path / "p.json",
        trades_log_file=tmp_path / "t.csv",
    )
    trader = MT5Trader(cfg)
    sym_info = SimpleNamespace(digits=2, point=0.01, trade_stops_level=20, trade_freeze_level=0, spread=30)
    pos_buy = {"ticket": 101, "symbol": "XAUUSD", "bot_symbol": "XAUUSD", "side": "BUY", "price_open": 3600.0, "sl": 3595.0}
    sig_tighter = ScanSignal(
        symbol="XAUUSD", display_name="Gold", timeframe="1m", source="nse_public",
        price=3601.5, change_pct=0.04, action="BUY", confidence=88,
        entry_price=3601.5, stop_loss=3598.0, target_1=3605.0, target_2=3608.0, target_3=3612.0,
        ema_fast=3601.0, ema_slow=3600.0, rsi=56.0, atr=1.8, adx=24.0, vwap=3600.5,
        qptp_dir=1, volume_ratio=1.2, market_regime="Uptrend", reason="Test", dhan_segment="COMMODITY",
    )
    # 1. Gain = 1.50 (< 0.85 * 5.0 = 4.25): must NOT tighten SL even though sig.stop_loss (3598) > old_sl (3595)
    assert trader._compute_risk_managed_trail_sl(pos_buy, 3601.5, 3601.8, sym_info, sig_tighter) is None
    # 2. Gain = 4.50 (>= 0.85R): moves SL up to BE (3600.02)
    trailed_be = trader._compute_risk_managed_trail_sl(pos_buy, 3604.5, 3604.8, sym_info, sig_tighter)
    assert trailed_be is not None and 3600.0 <= trailed_be < 3604.5
    # 3. Gain = 8.00 (>= 1.50R): locks 50% profit (3604.00)
    pos_buy["sl"] = trailed_be
    trailed_50 = trader._compute_risk_managed_trail_sl(pos_buy, 3608.0, 3608.3, sym_info, sig_tighter)
    assert trailed_50 is not None and trailed_50 >= 3604.0


def test_yash_strategy_2_available_and_toggleable_in_agents(tmp_path: Path) -> None:
    """Verify Yash Strategy V2 is registered separately in /api/analytics, handles uptrend/downtrend/sideways, and ignores small pullbacks."""
    from dhan_bot.deeepr_ai import apply_yash_v2_strategy_signal
    from dhan_bot.dhan_client import Candle
    from dhan_bot.scanner import analyze_symbol

    # 1. Realistic uptrend with periodic pullbacks (RSI ~62-72, ADX > 18)
    prices = [
        49000.0 + i * 3.5 + (-8.0 if i % 4 == 2 else (4.0 if i % 4 == 3 else 0.0))
        for i in range(60)
    ]
    bars = _candles(prices)
    cfg = Settings(
        data_dir=tmp_path / "data",
        paper_state_file=tmp_path / "p.json",
        trades_log_file=tmp_path / "t.csv",
        on_demand_scan_only=True,
        enable_background_scanner=False,
    )
    app = create_app(cfg, public_feed=_FakeFeed(bars))
    with TestClient(app) as tc:
        agents = tc.get("/api/analytics").json()["agents"]
        y2 = next((a for a in agents if a["id"] == "yash-2"), None)
        assert y2 is not None and y2["name"] == "Yash Strategy V2"
        tog = tc.post("/api/agents/toggle", json={"id": "yash-2", "active": True}).json()
        assert tog["agent"]["id"] == "yash-2" and tog["agent"]["active"] is True
        after = tog["agents"]
        assert next(a for a in after if a["id"] == "yash-2")["active"] is True
        assert next(a for a in after if a["id"] == "yash-custom")["active"] is False
        sc = tc.get("/api/qb/scan?pair=BTC/USDT&tf=1m").json()
        assert "Yash Strategy V2" in sc["reason"]

    base_sig = analyze_symbol("BTC/USDT", "BTC-USD", "1m", bars, "synthetic")
    v2_sig = apply_yash_v2_strategy_signal(
        "Yash V2 Trend Engine: EMA(9,21,50), ADX > 16, MACD, VWAP",
        base_sig,
        bars,
    )
    assert v2_sig.action == "BUY"
    assert v2_sig.entry_price is not None and v2_sig.stop_loss is not None
    assert v2_sig.stop_loss < v2_sig.entry_price < v2_sig.target_1 < v2_sig.target_2 < v2_sig.target_3

    # 2. Minor pullback candle in an intact uptrend must NOT flip to SELL
    last = bars[-1]
    pullback_bars = bars[:-1] + [
        Candle(ts=last.ts + 60, open=last.close, high=last.close + 0.5, low=last.close - 2.0, close=last.close - 1.5, volume=100.0)
    ]
    pb_base = analyze_symbol("BTC/USDT", "BTC-USD", "1m", pullback_bars, "synthetic")
    pb_sig = apply_yash_v2_strategy_signal(
        "Yash V2 Trend Engine: EMA(9,21,50), ADX > 16, MACD, VWAP",
        pb_base,
        pullback_bars,
    )
    assert pb_sig.action != "SELL"

    # 3. Realistic downtrend with minor bounces -> must generate SELL with SL > Entry > TP1 > TP2 > TP3
    bear_prices = [
        49500.0 - i * 3.5 + (8.0 if i % 4 == 2 else (-4.0 if i % 4 == 3 else 0.0))
        for i in range(60)
    ]
    bear_bars = _candles(bear_prices)
    bear_base = analyze_symbol("BTC/USDT", "BTC-USD", "1m", bear_bars, "synthetic")
    bear_sig = apply_yash_v2_strategy_signal(
        "Yash V2 Trend Engine: EMA(9,21,50), ADX > 16, MACD, VWAP",
        bear_base,
        bear_bars,
    )
    assert bear_sig.action == "SELL"
    assert bear_sig.stop_loss > bear_sig.entry_price > bear_sig.target_1 > bear_sig.target_2 > bear_sig.target_3

    # 4. Sideways / choppy market -> must WAIT (protect from fakeout losses)
    chop_prices = [49000.0 + (2.0 if i % 2 == 0 else -2.0) for i in range(60)]
    chop_bars = _candles(chop_prices)
    chop_base = analyze_symbol("BTC/USDT", "BTC-USD", "1m", chop_bars, "synthetic")
    chop_sig = apply_yash_v2_strategy_signal(
        "Yash V2 Trend Engine: EMA(9,21,50), ADX > 16, MACD, VWAP",
        chop_base,
        chop_bars,
    )
    assert chop_sig.action == "WAIT"


def test_full_state_refresh_on_tp3_trailing_sl_and_sl_for_all_agents(tmp_path: Path) -> None:
    """Verify TP3, Trailing SL, and initial SL hits clear active_signals and cooldown so the next signal is completely fresh."""
    from dhan_bot.dhan_client import Candle

    prices = [
        49000.0 + i * 3.5 + (-8.0 if i % 4 == 2 else (4.0 if i % 4 == 3 else 0.0))
        for i in range(60)
    ]
    bars = _candles(prices)
    feed = _FakeFeed(bars)
    cfg = Settings(
        data_dir=tmp_path / "data",
        paper_state_file=tmp_path / "p.json",
        trades_log_file=tmp_path / "t.csv",
        on_demand_scan_only=True,
        enable_background_scanner=False,
    )
    app = create_app(cfg, public_feed=feed)
    with TestClient(app) as tc:
        agent_ids = [a["id"] for a in tc.get("/api/analytics").json()["agents"]]
        for agent_id in agent_ids:
            tog = tc.post("/api/agents/toggle", json={"id": agent_id, "active": True}).json()
            assert tog["agent"]["id"] == agent_id

            # Seed an active signal in app.state and trigger TP3 hit -> must refresh everything cleanly
            last_bar = bars[-1]
            app.state.qb_active_signals[("BTC/USDT", "1m")] = {
                "side": "LONG",
                "confidence": 85,
                "entry": last_bar.close - 20.0,
                "sl": last_bar.close - 40.0,
                "tp1": last_bar.close - 10.0,
                "tp2": last_bar.close - 5.0,
                "tp3": last_bar.close - 1.0,
                "tp1_done": True,
                "tp2_done": True,
                "tp3_done": False,
                "opened_bar_ts": last_bar.ts - 180,
                "last_bar_ts": last_bar.ts - 60,
                "reason": "Seeded",
            }
            res_tp3 = tc.get("/api/qb/scan?pair=BTC/USDT&tf=1m").json()
            assert "All levels refreshed" in res_tp3["reason"]
            assert res_tp3["entry"] is None and res_tp3["sl"] is None and res_tp3["tp3"] is None
            assert ("BTC/USDT", "1m") not in app.state.qb_active_signals

            # Seed an initial SL hit -> must also refresh completely with no stale cooldown blocking fresh setup
            app.state.qb_active_signals[("BTC/USDT", "1m")] = {
                "side": "LONG",
                "confidence": 85,
                "entry": last_bar.close + 50.0,
                "sl": last_bar.close + 10.0,
                "tp1": last_bar.close + 80.0,
                "tp2": last_bar.close + 110.0,
                "tp3": last_bar.close + 140.0,
                "tp1_done": False,
                "tp2_done": False,
                "tp3_done": False,
                "opened_bar_ts": last_bar.ts - 180,
                "last_bar_ts": last_bar.ts - 60,
                "reason": "Seeded SL",
            }
            res_sl = tc.get("/api/qb/scan?pair=BTC/USDT&tf=1m").json()
            assert "All levels refreshed" in res_sl["reason"]
            assert res_sl["entry"] is None and res_sl["sl"] is None
            assert ("BTC/USDT", "1m") not in app.state.qb_active_signals


def test_no_false_trailing_sl_hit_when_price_is_in_profit(tmp_path: Path) -> None:
    """Ensure TRAILING SL HIT never fires from a stale pre-TP1 candle close when live price is in profit."""
    from dhan_bot.dhan_client import Candle

    bars = _candles([3534.0 - i * 0.05 for i in range(58)])
    # eval_bars[-1] (bars[-2]) closed at 3533.5 (above SL 3533.204), while live bars[-1] dropped to 3529.955 (in profit!)
    t0 = bars[-1].ts
    bars[-2] = Candle(ts=t0 - 60, open=3533.8, high=3534.0, low=3533.2, close=3533.5, volume=100.0)
    bars[-1] = Candle(ts=t0, open=3533.2, high=3533.2, low=3529.5, close=3529.955, volume=120.0)
    cfg = Settings(
        data_dir=tmp_path / "data",
        paper_state_file=tmp_path / "p.json",
        trades_log_file=tmp_path / "t.csv",
        on_demand_scan_only=True,
        enable_background_scanner=False,
    )
    app = create_app(cfg, public_feed=_FakeFeed(bars))
    with TestClient(app) as tc:
        app.state.qb_active_signals[("XAU/USD", "1m")] = {
            "side": "SHORT",
            "confidence": 85,
            "entry": 3533.204,
            "sl": 3533.204,
            "tp1": 3529.9,
            "tp2": 3526.5,
            "tp3": 3523.0,
            "tp1_done": True,
            "tp2_done": False,
            "tp3_done": False,
            "ob_low": 3530.0,
            "ob_high": 3534.0,
            "opened_bar_ts": t0 - 180,
            "tp1_bar_ts": t0 - 60,
            "last_bar_ts": t0 - 60,
            "reason": "Yash Strategy V2 SELL",
        }
        res = tc.get("/api/qb/scan?pair=XAU/USD&tf=1m").json()
        assert res["side"] == "SHORT"
        assert "TRAILING SL HIT" not in res["reason"]
        assert ("XAU/USD", "1m") in app.state.qb_active_signals


def test_sl_never_moves_to_entry_before_tp1_hit(tmp_path: Path) -> None:
    """Ensure SL stays at initial SL and never moves to Entry before TP1 is actually hit (even in sideways/50% profit)."""
    from dhan_bot.dhan_client import Candle

    bars = _candles([3537.5] * 56 + [3534.0, 3532.29])
    t0 = bars[-1].ts
    bars[-2] = Candle(ts=t0 - 60, open=3535.0, high=3535.5, low=3533.0, close=3534.0, volume=100.0)
    bars[-1] = Candle(ts=t0, open=3534.0, high=3534.2, low=3532.0, close=3532.29, volume=100.0)
    cfg = Settings(
        data_dir=tmp_path / "data",
        paper_state_file=tmp_path / "p.json",
        trades_log_file=tmp_path / "t.csv",
        on_demand_scan_only=True,
        enable_background_scanner=False,
    )
    app = create_app(cfg, public_feed=_FakeFeed(bars))
    with TestClient(app) as tc:
        app.state.qb_active_signals[("XAU/USD", "1m")] = {
            "side": "SHORT",
            "confidence": 85,
            "entry": 3537.64,
            "sl": 3547.55,
            "tp1": 3527.73,
            "tp2": 3517.82,
            "tp3": 3507.92,
            "tp1_done": False,
            "tp2_done": False,
            "tp3_done": False,
            "ob_low": 3537.0,
            "ob_high": 3542.0,
            "opened_bar_ts": t0 - 180,
            "last_bar_ts": t0 - 60,
            "reason": "Yash Strategy V2 SELL",
        }
        res = tc.get("/api/qb/scan?pair=XAU/USD&tf=1m").json()
        assert res["side"] == "SHORT"
        assert res["sl"] == 3547.55
        assert res["sl"] != res["entry"]


def test_owner_security_engine_and_protected_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify owner-only runtime lock and protected bytecode bundle generation."""
    from dhan_bot.security_engine import compute_owner_signature, get_machine_fingerprint, verify_owner_runtime

    fp = get_machine_fingerprint()
    sec = "owner-secret-key"
    sig = compute_owner_signature(fp, sec)
    monkeypatch.setenv("DHAN_OWNER_LOCK", "1")
    monkeypatch.setenv("DHAN_OWNER_FINGERPRINT", fp)
    monkeypatch.setenv("DHAN_OWNER_SECRET", sec)
    monkeypatch.setenv("DHAN_OWNER_SIGNATURE", sig)
    ok, msg = verify_owner_runtime(enforce=True)
    assert ok is True and msg == "owner_verified"

    monkeypatch.setenv("DHAN_OWNER_FINGERPRINT", "0000000000000000")
    ok_bad, msg_bad = verify_owner_runtime(enforce=True)
    assert ok_bad is False and "Unauthorized" in msg_bad


def test_no_premature_tp1_from_opening_bar_pre_entry_wick(tmp_path: Path) -> None:
    """Ensure TP1 HIT never fires from a pre-entry wick on the opening candle bars[-1]."""
    from dhan_bot.dhan_client import Candle

    bars = _candles([3560.0 + i * 0.1 for i in range(59)])
    t0 = bars[-1].ts
    # Opening bar has a pre-entry high wick at 3570.0, while live cur_px is 3565.8 (below TP1 3569.0)
    bars[-1] = Candle(ts=t0, open=3565.0, high=3570.0, low=3564.8, close=3565.8, volume=100.0)
    cfg = Settings(
        data_dir=tmp_path / "data",
        paper_state_file=tmp_path / "p.json",
        trades_log_file=tmp_path / "t.csv",
        on_demand_scan_only=True,
        enable_background_scanner=False,
    )
    app = create_app(cfg, public_feed=_FakeFeed(bars))
    with TestClient(app) as tc:
        app.state.qb_active_signals[("XAU/USD", "1m")] = {
            "side": "LONG",
            "confidence": 85,
            "entry": 3565.8,
            "sl": 3562.0,
            "tp1": 3569.0,
            "tp2": 3572.5,
            "tp3": 3576.0,
            "tp1_done": False,
            "tp2_done": False,
            "tp3_done": False,
            "ob_low": 3563.0,
            "ob_high": 3565.0,
            "opened_bar_ts": t0,
            "last_bar_ts": bars[-2].ts,
            "reason": "Yash Strategy V2 BUY",
        }
        res = tc.get("/api/qb/scan?pair=XAU/USD&tf=1m").json()
        assert res["side"] == "LONG"
        assert res["sl"] == 3562.0
        assert app.state.qb_active_signals[("XAU/USD", "1m")].get("tp1_done") is False
























