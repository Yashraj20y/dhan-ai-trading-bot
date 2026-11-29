"""Market scanner signal engine using EMA(9/21/50) + MACD + RSI + ADX confluence."""

from dataclasses import dataclass
from typing import Literal, Sequence

from pydantic import BaseModel


@dataclass(frozen=True)
class Candle:
    """OHLCV bar."""

    ts: int
    open: float
    high: float
    low: float
    close: float
    volume: float


class ScanSignal(BaseModel):
    """Actionable scan result with SL and Target 1, 2, 3 levels."""

    symbol: str
    display_name: str
    timeframe: str
    source: Literal["dhan", "nse_public", "synthetic"]
    price: float
    change_pct: float
    action: Literal["BUY", "SELL", "WAIT"]
    confidence: int
    entry_price: float | None = None
    stop_loss: float | None = None
    target_1: float | None = None
    target_2: float | None = None
    target_3: float | None = None
    ema_fast: float
    ema_slow: float
    rsi: float
    atr: float
    adx: float = 0.0
    support_level: float = 0.0
    resistance_level: float = 0.0
    candle_pattern: str = "Neutral"
    market_regime: str = "Ranging"
    volume_ratio: float = 1.0
    vwap: float = 0.0
    hist_win_rate: float = 0.0
    hist_trades: int = 0
    ai_factors: list[str] = []
    chart_closes: list[float] = []
    chart_candles: list[dict[str, float]] = []
    chart_ema_fast: list[float] = []
    chart_ema_slow: list[float] = []
    reason: str
    dhan_security_id: str | None = None
    dhan_segment: str = "NSE_EQ"


def compute_ema(values: Sequence[float], period: int) -> list[float]:
    """Compute EMA seeded with initial SMA."""
    if len(values) < period:
        raise ValueError(f"Need at least {period} values for EMA({period})")
    k = 2.0 / (period + 1)
    out = [0.0] * len(values)
    out[period - 1] = sum(values[:period]) / period
    for i in range(period, len(values)):
        out[i] = values[i] * k + out[i - 1] * (1.0 - k)
    return out


def compute_rsi(closes: Sequence[float], period: int = 14) -> list[float]:
    """Compute Wilder's RSI (0..100)."""
    if len(closes) <= period:
        raise ValueError(f"Need > {period} closes for RSI({period})")
    deltas = [closes[i] - closes[i - 1] for i in range(1, len(closes))]
    gains = [max(d, 0.0) for d in deltas]
    losses = [max(-d, 0.0) for d in deltas]
    avg_g = sum(gains[:period]) / period
    avg_l = sum(losses[:period]) / period
    out = [50.0] * len(closes)
    out[period] = 100.0 if avg_l == 0 else 100.0 - (100.0 / (1.0 + avg_g / avg_l))
    for i in range(period + 1, len(closes)):
        avg_g = (avg_g * (period - 1) + gains[i - 1]) / period
        avg_l = (avg_l * (period - 1) + losses[i - 1]) / period
        out[i] = 100.0 if avg_l == 0 else 100.0 - (100.0 / (1.0 + avg_g / avg_l))
    return out


def compute_atr(candles: Sequence[Candle], period: int = 14) -> float:
    """Compute latest Wilder Average True Range."""
    if len(candles) <= period:
        raise ValueError(f"Need > {period} candles for ATR({period})")
    trs: list[float] = []
    for i in range(1, len(candles)):
        c = candles[i]
        prev_c = candles[i - 1].close
        tr = max(c.high - c.low, abs(c.high - prev_c), abs(c.low - prev_c))
        trs.append(tr)
    atr = sum(trs[:period]) / period
    for tr in trs[period:]:
        atr = (atr * (period - 1) + tr) / period
    return atr


def compute_macd(closes: Sequence[float]) -> tuple[float, float, float]:
    """Return latest (macd_line, signal_line, histogram) for standard (12, 26, 9)."""
    ema12 = compute_ema(closes, 12)
    ema26 = compute_ema(closes, 26)
    macd_series = [ema12[i] - ema26[i] for i in range(25, len(closes))]
    sig_series = compute_ema(macd_series, 9)
    macd_now = macd_series[-1]
    sig_now = sig_series[-1]
    return macd_now, sig_now, macd_now - sig_now


def compute_adx(candles: Sequence[Candle], period: int = 14) -> float:
    """Compute latest Wilder ADX(14) trend strength (0..100)."""
    if len(candles) <= period * 2:
        return 20.0
    trs, plus_dms, minus_dms = [], [], []
    for i in range(1, len(candles)):
        cur, prev = candles[i], candles[i - 1]
        up_move = cur.high - prev.high
        down_move = prev.low - cur.low
        plus_dms.append(up_move if (up_move > down_move and up_move > 0) else 0.0)
        minus_dms.append(down_move if (down_move > up_move and down_move > 0) else 0.0)
        trs.append(max(cur.high - cur.low, abs(cur.high - prev.close), abs(cur.low - prev.close)))

    sm_tr = sum(trs[:period])
    sm_plus = sum(plus_dms[:period])
    sm_minus = sum(minus_dms[:period])

    dx_vals: list[float] = []
    for i in range(period, len(trs)):
        if i > period:
            sm_tr = sm_tr - (sm_tr / period) + trs[i]
            sm_plus = sm_plus - (sm_plus / period) + plus_dms[i]
            sm_minus = sm_minus - (sm_minus / period) + minus_dms[i]
        if sm_tr == 0:
            dx_vals.append(0.0)
            continue
        p_di = 100.0 * (sm_plus / sm_tr)
        m_di = 100.0 * (sm_minus / sm_tr)
        denom = p_di + m_di
        dx_vals.append(0.0 if denom == 0 else 100.0 * abs(p_di - m_di) / denom)

    if len(dx_vals) < period:
        return dx_vals[-1] if dx_vals else 20.0
    adx = sum(dx_vals[:period]) / period
    for dx in dx_vals[period:]:
        adx = (adx * (period - 1) + dx) / period
    return adx


def compute_vwap(candles: Sequence[Candle]) -> float:
    """Compute volume-weighted average price over the provided bars."""
    total_pv = 0.0
    total_vol = 0.0
    for c in candles:
        if c.volume > 0:
            typical = (c.high + c.low + c.close) / 3.0
            total_pv += typical * c.volume
            total_vol += c.volume
    if total_vol <= 0:
        return candles[-1].close
    return total_pv / total_vol


def compute_historical_winrate(candles: Sequence[Candle], lookback: int = 120) -> tuple[float, int]:
    """Evaluate recent closed-bar EMA(9/21) + ATR(1:1.5) win rate for quick confidence context."""
    window = candles[-min(len(candles), lookback):]
    if len(window) < 40:
        return 0.0, 0

    closes = [c.close for c in window]
    ema_f = compute_ema(closes, 9)
    ema_s = compute_ema(closes, 21)

    wins = 0
    trades = 0
    pos_side: Literal["BUY", "SELL"] | None = None
    sl = 0.0
    tp = 0.0

    for i in range(22, len(window)):
        bar = window[i]
        if pos_side is not None:
            if pos_side == "BUY":
                if bar.low <= sl:
                    trades += 1
                    pos_side = None
                elif bar.high >= tp:
                    trades += 1
                    wins += 1
                    pos_side = None
            else:
                if bar.high >= sl:
                    trades += 1
                    pos_side = None
                elif bar.low <= tp:
                    trades += 1
                    wins += 1
                    pos_side = None
            continue

        prev_diff = ema_f[i - 1] - ema_s[i - 1]
        curr_diff = ema_f[i] - ema_s[i]
        rng = max(bar.high - bar.low, bar.close * 0.002)
        if prev_diff <= 0 and curr_diff > 0:
            pos_side = "BUY"
            sl = bar.close - rng * 1.5
            tp = bar.close + rng * 2.0
        elif prev_diff >= 0 and curr_diff < 0:
            pos_side = "SELL"
            sl = bar.close + rng * 1.5
            tp = bar.close - rng * 2.0

    if trades == 0:
        return 0.0, 0
    return round((wins / trades) * 100.0, 1), trades


def detect_candle_pattern(candles: Sequence[Candle]) -> str:
    """Identify basic price-action pattern on the latest completed candle."""
    cur = candles[-1]
    prev = candles[-2]
    body = abs(cur.close - cur.open)
    rng = max(cur.high - cur.low, 1e-9)
    upper_wick = cur.high - max(cur.open, cur.close)
    lower_wick = min(cur.open, cur.close) - cur.low

    prev_bear = prev.close < prev.open
    prev_bull = prev.close > prev.open
    cur_bull = cur.close > cur.open
    cur_bear = cur.close < cur.open

    if cur_bull and prev_bear and cur.close > prev.open and cur.open <= prev.close:
        return "Bullish Engulfing"
    if cur_bear and prev_bull and cur.close < prev.open and cur.open >= prev.close:
        return "Bearish Engulfing"
    if lower_wick >= body * 2.0 and upper_wick <= body * 0.6 and lower_wick / rng >= 0.5:
        return "Bullish Hammer / Pinbar"
    if upper_wick >= body * 2.0 and lower_wick <= body * 0.6 and upper_wick / rng >= 0.5:
        return "Shooting Star / Rejection"
    if body / rng >= 0.7:
        return "Strong Bullish Momentum" if cur_bull else "Strong Bearish Momentum"
    return "Consolidation / Indecision"


def get_htf_bias(candles: Sequence[Candle]) -> Literal["BULL", "BEAR", "NEUTRAL"]:
    """Determine higher-timeframe directional bias using EMA(9/21/50)."""
    if len(candles) < 52:
        return "NEUTRAL"
    closes = [c.close for c in candles]
    fast = compute_ema(closes, 9)[-1]
    slow = compute_ema(closes, 21)[-1]
    macro = compute_ema(closes, 50)[-1]
    price = closes[-1]
    if price > macro and fast > slow:
        return "BULL"
    if price < macro and fast < slow:
        return "BEAR"
    return "NEUTRAL"


def analyze_symbol(
    symbol: str,
    display_name: str,
    timeframe: str,
    candles: Sequence[Candle],
    source: Literal["dhan", "nse_public", "synthetic"],
    dhan_security_id: str | None = None,
    dhan_segment: str = "NSE_EQ",
    htf_bias: Literal["BULL", "BEAR", "NEUTRAL"] | None = None,
) -> ScanSignal:
    """Evaluate 4-indicator confluence (EMA 9/21/50 + MACD + RSI + ADX >= 22) + optional HTF bias."""
    if len(candles) < 52:
        raise ValueError(f"Need at least 52 candles to scan {symbol}, got {len(candles)}")

    closes = [c.close for c in candles]
    ema_fast = compute_ema(closes, 9)
    ema_slow = compute_ema(closes, 21)
    ema_macro = compute_ema(closes, 50)
    rsi_series = compute_rsi(closes, 14)
    atr = max(compute_atr(candles, 14), closes[-1] * 0.001)
    _, _, macd_hist = compute_macd(closes)
    adx = compute_adx(candles, 14)

    price = closes[-1]
    prev_price = closes[-2]
    change_pct = ((price - prev_price) / prev_price * 100.0) if prev_price else 0.0
    fast_now, slow_now, macro_now = ema_fast[-1], ema_slow[-1], ema_macro[-1]
    fast_prev, slow_prev = ema_fast[-2], ema_slow[-2]
    rsi = rsi_series[-1]

    bullish_cross = fast_prev <= slow_prev and fast_now > slow_now
    bearish_cross = fast_prev >= slow_prev and fast_now < slow_now

    # Score bullish & bearish confluence across Trend (EMA50), Structure (EMA9/21), Momentum (MACD), RSI, and ADX
    bull_score = sum([
        price > macro_now,
        fast_now > slow_now,
        price > fast_now,
        macd_hist > 0,
        48.0 <= rsi <= 68.0,
    ])
    bear_score = sum([
        price < macro_now,
        fast_now < slow_now,
        price < fast_now,
        macd_hist < 0,
        32.0 <= rsi <= 52.0,
    ])

    ema_gap = abs(fast_now - slow_now)
    meaningful_cross = ema_gap >= atr * 0.10
    cur_bar, prev_bar = candles[-1], candles[-2]
    bull_pullback = (
        price > macro_now
        and fast_now > slow_now
        and prev_bar.low <= ema_fast[-2] * 1.001
        and cur_bar.close > cur_bar.open
        and cur_bar.close > fast_now
        and 42.0 <= rsi <= 64.0
        and htf_bias != "BEAR"
    )
    bear_pullback = (
        price < macro_now
        and fast_now < slow_now
        and prev_bar.high >= ema_fast[-2] * 0.999
        and cur_bar.close < cur_bar.open
        and cur_bar.close < fast_now
        and 36.0 <= rsi <= 58.0
        and htf_bias != "BULL"
    )

    if adx < 20.0:
        action: Literal["BUY", "SELL", "WAIT"] = "WAIT"
        confidence = 40
        reason = f"Weak / Choppy Trend (ADX {adx:.1f} < 20, RSI {rsi:.1f})"
    elif (
        bullish_cross
        and meaningful_cross
        and price > macro_now
        and macd_hist > 0
        and 42.0 <= rsi <= 65.0
        and htf_bias != "BEAR"
    ):
        action = "BUY"
        confidence = min(96, int(82 + min(adx - 20, 14)))
        reason = f"Strong BUY: EMA9/21 Cross + Above EMA50 + MACD+ (ADX {adx:.1f}, RSI {rsi:.1f})"
    elif (
        bearish_cross
        and meaningful_cross
        and price < macro_now
        and macd_hist < 0
        and 35.0 <= rsi <= 58.0
        and htf_bias != "BULL"
    ):
        action = "SELL"
        confidence = min(96, int(82 + min(adx - 20, 14)))
        reason = f"Strong SELL: EMA9/21 Cross + Below EMA50 + MACD- (ADX {adx:.1f}, RSI {rsi:.1f})"
    elif bull_pullback and macd_hist > 0 and adx >= 20.0:
        action = "BUY"
        confidence = min(91, int(78 + min(adx - 20, 12)))
        reason = f"Pullback BUY Bounce off EMA9 + MACD+ (ADX {adx:.1f}, RSI {rsi:.1f})"
    elif bear_pullback and macd_hist < 0 and adx >= 20.0:
        action = "SELL"
        confidence = min(91, int(78 + min(adx - 20, 12)))
        reason = f"Pullback SELL Rejection at EMA9 + MACD- (ADX {adx:.1f}, RSI {rsi:.1f})"
    elif bull_score == 5 and 46.0 <= rsi <= 66.0 and adx >= 22.0 and htf_bias != "BEAR":
        action = "BUY"
        confidence = min(86, int(74 + (adx - 20) * 0.5))
        reason = f"Confirmed BUY Trend: EMA9>21>50 + MACD+ (ADX {adx:.1f}, RSI {rsi:.1f})"
    elif bear_score == 5 and 34.0 <= rsi <= 54.0 and adx >= 22.0 and htf_bias != "BULL":
        action = "SELL"
        confidence = min(86, int(74 + (adx - 20) * 0.5))
        reason = f"Confirmed SELL Trend: EMA9<21<50 + MACD- (ADX {adx:.1f}, RSI {rsi:.1f})"
    else:
        action = "WAIT"
        confidence = 45
        htf_note = f", HTF={htf_bias}" if htf_bias else ""
        reason = f"Wait for Full Confluence (ADX {adx:.1f}, RSI {rsi:.1f}{htf_note})"

    if action == "WAIT":
        entry_price = None
        stop_loss = None
        target_1 = None
        target_2 = None
        target_3 = None
    elif action == "SELL":
        entry_price = round(price, 2)
        recent_high = max(c.high for c in candles[-10:])
        raw_risk = max(recent_high - price, atr * 1.2)
        risk = min(max(raw_risk, price * 0.001), atr * 2.2)
        stop_loss = round(price + risk, 2)
        target_1 = round(price - risk * 1.0, 2)
        target_2 = round(price - risk * 2.0, 2)
        target_3 = round(price - risk * 3.0, 2)
    else:
        entry_price = round(price, 2)
        recent_low = min(c.low for c in candles[-10:])
        raw_risk = max(price - recent_low, atr * 1.2)
        risk = min(max(raw_risk, price * 0.001), atr * 2.2)
        stop_loss = round(price - risk, 2)
        target_1 = round(price + risk * 1.0, 2)
        target_2 = round(price + risk * 2.0, 2)
        target_3 = round(price + risk * 3.0, 2)

    lookback = candles[-30:]
    support_level = round(min(c.low for c in lookback), 2)
    resistance_level = round(max(c.high for c in lookback), 2)
    candle_pattern = detect_candle_pattern(candles)

    vols = [c.volume for c in candles[-21:-1] if c.volume > 0]
    avg_vol = (sum(vols) / len(vols)) if vols else 0.0
    volume_ratio = round((candles[-1].volume / avg_vol), 2) if avg_vol > 0 else 1.0
    vwap = round(compute_vwap(candles[-30:]), 2)
    hist_win_rate, hist_trades = compute_historical_winrate(candles, lookback=140)

    # Slight confidence boost when price agrees with VWAP institutional anchor
    if action == "BUY" and price >= vwap:
        confidence = min(98, confidence + 3)
    elif action == "SELL" and price <= vwap:
        confidence = min(98, confidence + 3)

    if adx < 20.0:
        market_regime = "Choppy / Range-Bound"
    elif price > macro_now and fast_now > slow_now:
        market_regime = "Strong Uptrend"
    elif price < macro_now and fast_now < slow_now:
        market_regime = "Strong Downtrend"
    else:
        market_regime = "Transition / Pullback"

    vwap_side = "Above VWAP (Bullish)" if price >= vwap else "Below VWAP (Bearish)"
    ai_factors = [
        f"Trend Structure: EMA9 ({fast_now:.2f}) vs EMA21 ({slow_now:.2f}) vs EMA50 ({macro_now:.2f})",
        f"Momentum: MACD Histogram {'Positive (+)' if macd_hist > 0 else 'Negative (-)'} | RSI {rsi:.1f}",
        f"Trend Strength: ADX {adx:.1f} ({'Trending >= 20' if adx >= 20 else 'Weak < 20'})",
        f"VWAP Anchor: {vwap:.2f} ({vwap_side})",
        f"Price Action: {candle_pattern} | Volume {volume_ratio:.2f}x avg",
        f"Key Zones: Support {support_level:.2f} | Resistance {resistance_level:.2f}",
    ]
    if hist_trades > 0:
        ai_factors.append(f"Recent Backtest: {hist_win_rate:.1f}% Win Rate over {hist_trades} setups")
    if htf_bias:
        ai_factors.append(f"Higher Timeframe Bias: {htf_bias}")

    return ScanSignal(
        symbol=symbol,
        display_name=display_name,
        timeframe=timeframe,
        source=source,
        price=round(price, 2),
        change_pct=round(change_pct, 2),
        action=action,
        confidence=confidence,
        entry_price=entry_price,
        stop_loss=stop_loss,
        target_1=target_1,
        target_2=target_2,
        target_3=target_3,
        ema_fast=round(fast_now, 2),
        ema_slow=round(slow_now, 2),
        rsi=round(rsi, 1),
        atr=round(atr, 2),
        adx=round(adx, 1),
        support_level=support_level,
        resistance_level=resistance_level,
        candle_pattern=candle_pattern,
        market_regime=market_regime,
        volume_ratio=volume_ratio,
        vwap=vwap,
        hist_win_rate=hist_win_rate,
        hist_trades=hist_trades,
        ai_factors=ai_factors,
        chart_closes=[round(v, 2) for v in closes[-40:]],
        chart_candles=[
            {
                "o": round(c.open, 2),
                "h": round(c.high, 2),
                "l": round(c.low, 2),
                "c": round(c.close, 2),
            }
            for c in candles[-40:]
        ],
        chart_ema_fast=[round(v, 2) for v in ema_fast[-40:]],
        chart_ema_slow=[round(v, 2) for v in ema_slow[-40:]],
        reason=reason,
        dhan_security_id=dhan_security_id,
        dhan_segment=dhan_segment,
    )
