"""Market scanner signal engine using EMA(9/21/50) + MACD + RSI + ADX confluence."""

from dataclasses import dataclass
from typing import Literal, Sequence

from pydantic import BaseModel

from dhan_bot.quant_pulse import compute_quant_pulse


def price_precision(symbol: str, dhan_segment: str = "NSE_EQ", price: float = 0.0) -> int:
    """Return TradingView-aligned decimal precision for an instrument."""
    su = symbol.strip().upper()
    seg = dhan_segment.strip().upper()
    if seg == "COMMODITY" or su in ("XAUUSD", "XAGUSD", "GOLD", "SILVER"):
        return 3
    if seg == "FX" or su in ("EURUSD", "GBPUSD", "USDJPY", "USDINR", "AUDUSD", "USDCAD", "USDCHF"):
        return 3 if su.endswith("JPY") else 5
    if seg == "CRYPTO" or su.endswith("-USD") or su.endswith("USDT"):
        apx = abs(price)
        if 0 < apx < 10.0:
            return 4
        if 0 < apx < 100.0:
            return 3
        return 2
    return 2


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
    macd_hist: float = 0.0
    hist_win_rate: float = 0.0
    hist_trades: int = 0
    hist_wins: int = 0
    hist_losses: int = 0
    hist_tp1_hits: int = 0
    hist_tp2_hits: int = 0
    hist_tp3_hits: int = 0
    hist_win_rate: float = 0.0
    hist_trades: int = 0
    ai_factors: list[str] = []
    chart_closes: list[float] = []
    chart_candles: list[dict[str, float]] = []
    chart_ema_fast: list[float] = []
    chart_ema_slow: list[float] = []
    chart_pulse: list[dict[str, float | int]] = []
    chart_markers: list[dict[str, object]] = []
    qptp_dir: int = 0
    qptp_major_reversal: bool = False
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


def compute_macd(
    closes: Sequence[float],
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[float, float, float]:
    """Return latest (macd_line, signal_line, histogram) for configurable EMA periods."""
    ema_fast = compute_ema(closes, fast)
    ema_slow = compute_ema(closes, slow)
    macd_series = [ema_fast[i] - ema_slow[i] for i in range(slow - 1, len(closes))]
    sig_series = compute_ema(macd_series, signal)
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


def compute_historical_setup_stats(
    candles: Sequence[Candle],
    lookback: int = 1000,
    timeframe: str = "5m",
) -> dict[str, float | int]:
    """Evaluate closed-bar EMA + ATR(14) setup frequency, win rate, and exact TP1/TP2/TP3 hit counts."""
    if len(candles) <= lookback:
        window = candles
    else:
        start = ((len(candles) - lookback) // 30) * 30
        window = candles[start : start + lookback]
    if len(window) < 40:
        return {"win_rate": 0.0, "trades": 0, "wins": 0, "losses": 0, "tp1_hits": 0, "tp2_hits": 0, "tp3_hits": 0}

    is_scalp = timeframe == "1m"
    fast_p, slow_p = (5, 13) if is_scalp else (9, 21)
    tp_mults = (0.95, 1.85, 2.85) if is_scalp else ((1.10, 2.05, 3.05) if timeframe == "5m" else (1.15, 2.15, 3.25))
    closes = [c.close for c in window]
    ema_f = compute_ema(closes, fast_p)
    ema_s = compute_ema(closes, slow_p)

    atr_series: list[float] = [max(window[0].high - window[0].low, window[0].close * 0.002)]
    for i in range(1, len(window)):
        c = window[i]
        prev_c = window[i - 1].close
        tr = max(c.high - c.low, abs(c.high - prev_c), abs(c.low - prev_c))
        atr_series.append((atr_series[-1] * 13.0 + tr) / 14.0)

    wins = 0
    losses = 0
    trades = 0
    tp1_hits = 0
    tp2_hits = 0
    tp3_hits = 0
    pos_side: Literal["BUY", "SELL"] | None = None
    sl = 0.0
    tp1 = 0.0
    tp2 = 0.0
    tp3 = 0.0
    hit1 = False
    hit2 = False

    start_idx = max(slow_p + 1, 22)
    for i in range(start_idx, len(window)):
        bar = window[i]
        if pos_side is not None:
            if pos_side == "BUY":
                if not hit1 and bar.high >= tp1:
                    hit1 = True
                    tp1_hits += 1
                if not hit2 and bar.high >= tp2:
                    hit2 = True
                    tp2_hits += 1
                if bar.high >= tp3:
                    tp3_hits += 1
                    trades += 1
                    wins += 1
                    pos_side = None
                elif bar.low <= sl:
                    trades += 1
                    if hit1:
                        wins += 1
                    else:
                        losses += 1
                    pos_side = None
            else:
                if not hit1 and bar.low <= tp1:
                    hit1 = True
                    tp1_hits += 1
                if not hit2 and bar.low <= tp2:
                    hit2 = True
                    tp2_hits += 1
                if bar.low <= tp3:
                    tp3_hits += 1
                    trades += 1
                    wins += 1
                    pos_side = None
                elif bar.high >= sl:
                    trades += 1
                    if hit1:
                        wins += 1
                    else:
                        losses += 1
                    pos_side = None
            continue

        prev_diff = ema_f[i - 1] - ema_s[i - 1]
        curr_diff = ema_f[i] - ema_s[i]
        risk = max(atr_series[i] * (1.6 if is_scalp else 1.8), bar.close * 0.002)
        if prev_diff <= 0 and curr_diff > 0:
            pos_side = "BUY"
            sl = bar.close - risk
            tp1 = bar.close + risk * tp_mults[0]
            tp2 = bar.close + risk * tp_mults[1]
            tp3 = bar.close + risk * tp_mults[2]
            hit1 = False
            hit2 = False
        elif prev_diff >= 0 and curr_diff < 0:
            pos_side = "SELL"
            sl = bar.close + risk
            tp1 = bar.close - risk * tp_mults[0]
            tp2 = bar.close - risk * tp_mults[1]
            tp3 = bar.close - risk * tp_mults[2]
            hit1 = False
            hit2 = False

    if trades == 0:
        return {"win_rate": 0.0, "trades": 0, "wins": 0, "losses": 0, "tp1_hits": 0, "tp2_hits": 0, "tp3_hits": 0}
    return {
        "win_rate": round((wins / trades) * 100.0, 1),
        "trades": trades,
        "wins": wins,
        "losses": losses,
        "tp1_hits": tp1_hits,
        "tp2_hits": tp2_hits,
        "tp3_hits": tp3_hits,
    }


def compute_historical_winrate(
    candles: Sequence[Candle],
    lookback: int = 360,
    timeframe: str = "5m",
) -> tuple[float, int]:
    """Evaluate closed-bar EMA + ATR(14) win rate on a chunk-anchored window for stable confidence."""
    stats = compute_historical_setup_stats(candles, lookback=lookback, timeframe=timeframe)
    return float(stats["win_rate"]), int(stats["trades"])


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


def has_upper_rejection(c: Candle, atr: float) -> bool:
    """True when candle shows an inverted hammer / shooting star upper rejection wick."""
    rng = max(c.high - c.low, 1e-9)
    if rng < atr * 0.70:
        return False
    body = abs(c.close - c.open)
    uwick = c.high - max(c.open, c.close)
    lwick = min(c.open, c.close) - c.low
    return uwick >= max(body * 1.65, rng * 0.55) and lwick <= rng * 0.22 and c.close <= c.high - rng * 0.55


def has_lower_rejection(c: Candle, atr: float) -> bool:
    """True when candle shows a hammer lower rejection wick."""
    rng = max(c.high - c.low, 1e-9)
    if rng < atr * 0.70:
        return False
    body = abs(c.close - c.open)
    lwick = min(c.open, c.close) - c.low
    uwick = c.high - max(c.open, c.close)
    return lwick >= max(body * 1.65, rng * 0.55) and uwick <= rng * 0.22 and c.close >= c.low + rng * 0.55


def detect_fake_pullback_reversal(
    candles: Sequence[Candle],
    atr: float,
    ema_f: float,
    adx: float,
    ema_s: float | None = None,
) -> tuple[Literal["BUY", "SELL"], str] | None:
    """Detect fast top/bottom reversals where an extended climax wave makes a weak LH/HL bounce that fails."""
    if len(candles) < 12 or adx < 16.0 or atr <= 0:
        return None
    cur = candles[-1]
    prev = candles[-2]
    rng = max(cur.high - cur.low, 1e-9)
    win = candles[-11:-1]
    eff_slow = (
        ema_s
        if ema_s is not None
        else compute_ema([c.close for c in candles[:-1]], min(len(candles) - 1, 21))[-1]
    )

    # Bearish Fake Pullback: climax high well above EMA21 -> dip to pb_low -> Lower-High bounce w/ upper rejection -> red breakdown
    hi_idx = max(range(len(win)), key=lambda k: win[k].high)
    if 1 <= hi_idx <= len(win) - 3:
        spike_hi = win[hi_idx].high
        after_hi = win[hi_idx + 1:]
        pb_rel = min(range(len(after_hi) - 1), key=lambda k: after_hi[k].low) if len(after_hi) >= 2 else 0
        pb_low = after_hi[pb_rel].low
        bounce_bars = after_hi[pb_rel + 1:] if (pb_rel + 1 < len(after_hi)) else after_hi
        bounce_hi = max(c.high for c in bounce_bars)
        has_rej = any(has_upper_rejection(c, atr) for c in bounce_bars) or has_upper_rejection(win[hi_idx], atr)
        solid_red = cur.close < cur.open and (cur.open - cur.close) >= atr * 0.30 and cur.close <= cur.low + rng * 0.35
        broke_fail = cur.close < pb_low or (cur.close < prev.open and cur.close < ema_f and any(has_upper_rejection(c, atr) for c in bounce_bars[-2:]))
        if (
            (spike_hi - eff_slow) >= atr * 1.15
            and (spike_hi - pb_low) >= atr * 1.30
            and bounce_hi <= spike_hi - atr * 0.12
            and has_rej
            and solid_red
            and broke_fail
            and cur.close < ema_f
        ):
            return ("SELL", f"Fake Pullback Reversal (LH {bounce_hi:.2f} < {spike_hi:.2f}, Broke {pb_low:.2f})")

    # Bullish Fake Pullback: flush low well below EMA21 -> bounce to pb_hi -> Higher-Low dip w/ lower rejection -> green breakout
    lo_idx = min(range(len(win)), key=lambda k: win[k].low)
    if 1 <= lo_idx <= len(win) - 3:
        flush_lo = win[lo_idx].low
        after_lo = win[lo_idx + 1:]
        pb_rel = max(range(len(after_lo) - 1), key=lambda k: after_lo[k].high) if len(after_lo) >= 2 else 0
        pb_hi = after_lo[pb_rel].high
        bounce_bars = after_lo[pb_rel + 1:] if (pb_rel + 1 < len(after_lo)) else after_lo
        bounce_lo = min(c.low for c in bounce_bars)
        has_rej = any(has_lower_rejection(c, atr) for c in bounce_bars) or has_lower_rejection(win[lo_idx], atr)
        solid_grn = cur.close > cur.open and (cur.close - cur.open) >= atr * 0.30 and cur.close >= cur.high - rng * 0.35
        broke_up = cur.close > pb_hi or (cur.close > prev.open and cur.close > ema_f and any(has_lower_rejection(c, atr) for c in bounce_bars[-2:]))
        if (
            (eff_slow - flush_lo) >= atr * 1.15
            and (pb_hi - flush_lo) >= atr * 1.30
            and bounce_lo >= flush_lo + atr * 0.12
            and has_rej
            and solid_grn
            and broke_up
            and cur.close > ema_f
        ):
            return ("BUY", f"Fake Pullback Reversal (HL {bounce_lo:.2f} > {flush_lo:.2f}, Broke {pb_hi:.2f})")
    return None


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
    """Evaluate indicator confluence tuned per timeframe (fast 1m scalp vs 5m/15m/1h swing)."""
    if len(candles) < 52:
        raise ValueError(f"Need at least 52 candles to scan {symbol}, got {len(candles)}")

    is_scalp = timeframe == "1m"
    fast_p, slow_p, macro_p = (5, 13, 50) if is_scalp else (9, 21, 50)
    rsi_p, atr_p, adx_p = (9, 10, 10) if is_scalp else (14, 14, 14)
    macd_cfg = (6, 13, 5) if is_scalp else (12, 26, 9)
    adx_min = 13.5 if is_scalp else 15.5
    adx_trend_min = 15.0 if is_scalp else 16.5

    closes = [c.close for c in candles]
    ema_fast = compute_ema(closes, fast_p)
    ema_slow = compute_ema(closes, slow_p)
    ema_macro = compute_ema(closes, macro_p)
    rsi_series = compute_rsi(closes, rsi_p)
    atr = max(compute_atr(candles, atr_p), closes[-1] * (0.0006 if is_scalp else 0.001))
    _, _, macd_hist = compute_macd(closes, *macd_cfg)
    _, _, macd_prev = compute_macd(closes[:-1], *macd_cfg)
    adx = compute_adx(candles, adx_p)

    price = closes[-1]
    prev_price = closes[-2]
    change_pct = ((price - prev_price) / prev_price * 100.0) if prev_price else 0.0
    fast_now, slow_now, macro_now = ema_fast[-1], ema_slow[-1], ema_macro[-1]
    fast_prev, slow_prev = ema_fast[-2], ema_slow[-2]
    rsi = rsi_series[-1]

    vols = [c.volume for c in candles[-21:-1] if c.volume > 0]
    avg_vol = (sum(vols) / len(vols)) if vols else 0.0
    volume_ratio = round((candles[-1].volume / avg_vol), 2) if avg_vol > 0 else 1.0
    vwap = compute_vwap(candles[-30:])

    bullish_cross = fast_prev <= slow_prev and fast_now > slow_now
    bearish_cross = fast_prev >= slow_prev and fast_now < slow_now

    # Score bullish & bearish confluence across Trend (EMA50), Structure (EMA fast/slow), Momentum (MACD), RSI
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
    meaningful_cross = ema_gap >= atr * (0.06 if is_scalp else 0.10)
    cur_bar, prev_bar = candles[-1], candles[-2]
    scalp_vol_ok = (not is_scalp) or (avg_vol == 0.0) or (cur_bar.volume == 0.0) or (volume_ratio >= 0.80)
    candle_bull_ok = (
        cur_bar.close >= cur_bar.open
        and cur_bar.close >= prev_bar.close
        and price >= vwap * 0.999
    )
    candle_bear_ok = (
        cur_bar.close <= cur_bar.open
        and cur_bar.close <= prev_bar.close
        and price <= vwap * 1.001
    )
    scalp_bull_ok = candle_bull_ok and ((not is_scalp) or (cur_bar.close > cur_bar.open and scalp_vol_ok))
    scalp_bear_ok = candle_bear_ok and ((not is_scalp) or (cur_bar.close < cur_bar.open and scalp_vol_ok))

    bull_pullback = (
        price > macro_now
        and fast_now > slow_now
        and prev_bar.low <= ema_fast[-2] * 1.001
        and cur_bar.close > cur_bar.open
        and cur_bar.close > fast_now
        and 42.0 <= rsi <= (66.0 if is_scalp else 64.0)
        and htf_bias != "BEAR"
        and scalp_bull_ok
    )
    bear_pullback = (
        price < macro_now
        and fast_now < slow_now
        and prev_bar.high >= ema_fast[-2] * 0.999
        and cur_bar.close < cur_bar.open
        and cur_bar.close < fast_now
        and (34.0 if is_scalp else 36.0) <= rsi <= 58.0
        and htf_bias != "BULL"
        and scalp_bear_ok
    )

    # Anti-chasing guard: allow wider extension only on genuine fresh volume-confirmed breakouts (as a Pullback Limit setup)
    not_overextended = abs(price - fast_now) <= atr * (1.60 if is_scalp else 1.75)
    fresh_cross_window = abs(fast_prev - slow_prev) <= atr * (0.45 if is_scalp else 0.55) or bullish_cross or bearish_cross
    vol_breakout = avg_vol > 0 and volume_ratio >= 1.65
    early_not_overextended = abs(price - fast_now) <= (
        max(atr * 3.5, price * 0.01) if (fresh_cross_window and vol_breakout) else max(atr * 1.65, price * 0.005)
    )
    bar_rng = max(cur_bar.high - cur_bar.low, price * 1e-6)
    bar_body = abs(cur_bar.close - cur_bar.open)
    solid_bull_bar = cur_bar.close > cur_bar.open and ((bar_body / bar_rng) >= 0.42 or cur_bar.close >= cur_bar.high - bar_rng * 0.25) and cur_bar.close > prev_bar.close
    solid_bear_bar = cur_bar.close < cur_bar.open and ((bar_body / bar_rng) >= 0.42 or cur_bar.close <= cur_bar.low + bar_rng * 0.25) and cur_bar.close < prev_bar.close
    early_adx_min = 15.0 if is_scalp else 17.5
    early_bull_rsi_max = 79.0 if (fresh_cross_window and vol_breakout) else (74.0 if htf_bias == "BULL" else 67.0)
    early_bear_rsi_min = 21.0 if (fresh_cross_window and vol_breakout) else (26.0 if htf_bias == "BEAR" else 33.0)
    macro_bull_ok = price > macro_now and fast_now > macro_now * 0.999
    macro_bear_ok = price < macro_now and fast_now < macro_now * 1.001
    early_bull_rsi_min = 42.0 if is_scalp else 45.0
    early_bear_rsi_max = 58.0 if is_scalp else 55.0
    early_vwap_bull_ok = price >= vwap * (0.9980 if is_scalp else 0.9995)
    early_vwap_bear_ok = price <= vwap * (1.0020 if is_scalp else 1.0005)
    early_ema_bull_ok = fast_now >= slow_now or (is_scalp and price > slow_now and fast_now >= slow_now * 0.9992 and fast_now > fast_prev)
    early_ema_bear_ok = fast_now <= slow_now or (is_scalp and price < slow_now and fast_now <= slow_now * 1.0008 and fast_now < fast_prev)
    early_macd_bull_ok = macd_hist > 0 or (is_scalp and macd_hist >= -atr * 0.06)
    early_macd_bear_ok = macd_hist < 0 or (is_scalp and macd_hist <= atr * 0.06)
    early_bull = (
        macro_bull_ok
        and price > fast_now
        and early_ema_bull_ok
        and solid_bull_bar
        and early_macd_bull_ok
        and macd_hist > macd_prev
        and early_vwap_bull_ok
        and early_bull_rsi_min <= rsi <= early_bull_rsi_max
        and htf_bias != "BEAR"
        and (adx >= early_adx_min or (fresh_cross_window and vol_breakout))
        and early_not_overextended
    )
    early_bear = (
        macro_bear_ok
        and price < fast_now
        and early_ema_bear_ok
        and solid_bear_bar
        and early_macd_bear_ok
        and macd_hist < macd_prev
        and early_vwap_bear_ok
        and early_bear_rsi_min <= rsi <= early_bear_rsi_max
        and htf_bias != "BULL"
        and (adx >= early_adx_min or (fresh_cross_window and vol_breakout))
        and early_not_overextended
    )

    trend_rev_adx_min = 17.5 if is_scalp else 20.0
    trend_rev_vol_ok = avg_vol == 0.0 or cur_bar.volume == 0.0 or volume_ratio >= 0.85 or adx >= 21.0
    trend_rev_bull = (
        adx >= trend_rev_adx_min
        and trend_rev_vol_ok
        and fast_now > slow_now
        and fast_now > fast_prev
        and meaningful_cross
        and price > fast_now
        and price > slow_now
        and solid_bull_bar
        and scalp_bull_ok
        and macd_hist > 0
        and price >= vwap * 0.9985
        and 44.0 <= rsi <= (88.0 if adx >= 28.0 else 74.0)
        and early_not_overextended
    )
    trend_rev_bear = (
        adx >= trend_rev_adx_min
        and trend_rev_vol_ok
        and fast_now < slow_now
        and fast_now < fast_prev
        and meaningful_cross
        and price < fast_now
        and price < slow_now
        and solid_bear_bar
        and scalp_bear_ok
        and macd_hist < 0
        and price <= vwap * 1.0015
        and (12.0 if adx >= 28.0 else 26.0) <= rsi <= 56.0
        and early_not_overextended
    )
    strong_cont_bull = (
        adx >= (20.5 if is_scalp else 24.0)
        and macro_bull_ok
        and fast_now > slow_now
        and (cur_bar.close > cur_bar.open or adx >= 26.0)
        and price > fast_now
        and macd_hist > 0
        and 42.0 <= rsi <= (88.0 if adx >= 28.0 else 76.0)
        and early_not_overextended
        and (htf_bias != "BEAR" or adx >= 26.0)
        and scalp_bull_ok
        and (scalp_vol_ok or adx >= 23.5)
    )
    strong_cont_bear = (
        adx >= (20.5 if is_scalp else 24.0)
        and macro_bear_ok
        and fast_now < slow_now
        and (cur_bar.close < cur_bar.open or adx >= 26.0)
        and price < fast_now
        and macd_hist < 0
        and (12.0 if adx >= 28.0 else 22.0) <= rsi <= 58.0
        and early_not_overextended
        and (htf_bias != "BULL" or adx >= 26.0)
        and scalp_bear_ok
        and (scalp_vol_ok or adx >= 23.5)
    )

    # Market-Structure Price-Action Breakout / VWAP Reclaim (symmetric, independent of slow EMA lag)
    struct_win = candles[-16:-1] if len(candles) >= 17 else candles[:-1]
    struct_hi = max(c.high for c in struct_win) if struct_win else cur_bar.high
    struct_lo = min(c.low for c in struct_win) if struct_win else cur_bar.low
    structure_bull = (
        solid_bull_bar
        and price > struct_hi
        and price > vwap
        and volume_ratio >= 1.15
        and 44.0 <= rsi <= 76.0
        and htf_bias != "BEAR"
        and early_not_overextended
    )
    structure_bear = (
        solid_bear_bar
        and price < struct_lo
        and price < vwap
        and volume_ratio >= 1.15
        and 24.0 <= rsi <= 56.0
        and htf_bias != "BULL"
        and early_not_overextended
    )

    box_win = candles[-10:]
    box_range = (max(c.high for c in box_win) - min(c.low for c in box_win)) if box_win else 0.0
    is_sideways_chop = adx < 15.5 and box_range < atr * 1.25 and volume_ratio < 1.35

    candle_pattern = detect_candle_pattern(candles)

    # Major-Structure Liquidity-Sweep & Fake-Breakout Trap Reversals (ignore micro-sweeps; require 30-bar swing + volume + strong move)
    res_prev = max(c.high for c in candles[-30:-2]) if len(candles) >= 32 else max(c.high for c in candles[:-2])
    sup_prev = min(c.low for c in candles[-30:-2]) if len(candles) >= 32 else min(c.low for c in candles[:-2])
    sweep_hi = res_prev
    sweep_lo = sup_prev
    major_swing_ok = (res_prev - sup_prev) >= atr * 2.0
    major_vol_ok = avg_vol == 0.0 or cur_bar.volume == 0.0 or volume_ratio >= 1.15
    cur_upper_wick = cur_bar.high - max(cur_bar.open, cur_bar.close)
    cur_lower_wick = min(cur_bar.open, cur_bar.close) - cur_bar.low
    prev_rng = max(prev_bar.high - prev_bar.low, price * 1e-6)
    prev_body = abs(prev_bar.close - prev_bar.open)
    prev_upper_wick = prev_bar.high - max(prev_bar.open, prev_bar.close)
    prev_lower_wick = min(prev_bar.open, prev_bar.close) - prev_bar.low

    prec = price_precision(symbol, dhan_segment, price)
    qptp = compute_quant_pulse(candles, prec=prec)
    bear_trend_active = (
        fast_now < slow_now
        and price < slow_now
        and (qptp.direction == -1 or (adx >= 18.0 and macd_hist < 0 and rsi < 45.0))
    )
    bull_trend_active = (
        fast_now > slow_now
        and price > slow_now
        and (qptp.direction == 1 or (adx >= 18.0 and macd_hist > 0 and rsi > 55.0))
    )

    fakeout_bear = (
        not is_sideways_chop
        and early_not_overextended
        and major_swing_ok
        and major_vol_ok
        and adx >= 16.5
        and max(cur_bar.high, prev_bar.high) > sweep_hi + atr * 0.18
        and (
            not bull_trend_active
            or candle_pattern in ("Shooting Star / Rejection", "Bearish Engulfing")
            or cur_bar.close < fast_now
            or cur_bar.close < prev_bar.low
        )
        and (
            # 1-candle Shooting Star / Bull Trap: major sweep above 30-bar high rejecting back near/below swing high
            (
                cur_bar.high > max(sweep_hi + atr * 0.18, prev_bar.high)
                and cur_bar.close <= sweep_hi + atr * 1.15
                and cur_upper_wick >= max(bar_body * 2.0, bar_rng * 0.58)
                and bar_rng >= atr * 1.25
                and (
                    cur_bar.close < cur_bar.open
                    or (candle_pattern == "Shooting Star / Rejection" and cur_bar.close <= cur_bar.high - bar_rng * 0.72)
                )
                and (
                    not bull_trend_active
                    or candle_pattern == "Shooting Star / Rejection"
                    or (cur_bar.close < cur_bar.open and cur_bar.close < sweep_hi and cur_bar.close < fast_now)
                )
            )
            # 2-candle Bull Trap: prior candle spiked high above major resistance, current strong red candle breaks below EMA9 & resistance
            or (
                prev_bar.high > sweep_hi + atr * 0.25
                and prev_rng >= atr * 0.90
                and cur_bar.close < cur_bar.open
                and cur_bar.close < prev_bar.open
                and cur_bar.close < sweep_hi
                and cur_bar.close < fast_now
                and bar_body >= atr * 0.40
                and bar_rng >= atr * 0.95
            )
            # High-Range Bearish Engulfing reversal right at major 30-bar resistance
            or (
                candle_pattern == "Bearish Engulfing"
                and (not bull_trend_active or cur_bar.close < fast_now)
                and max(cur_bar.high, prev_bar.high) >= res_prev - atr * 0.15
                and bar_rng >= atr * 1.25
                and bar_body >= bar_rng * 0.58
            )
        )
    )
    fakeout_bull = (
        not is_sideways_chop
        and early_not_overextended
        and major_swing_ok
        and major_vol_ok
        and adx >= 16.5
        and min(cur_bar.low, prev_bar.low) < sweep_lo - atr * 0.18
        and (
            not bear_trend_active
            or (cur_bar.close > cur_bar.open and cur_bar.close > fast_now and cur_bar.close > prev_bar.high)
        )
        and (
            # 1-candle Hammer / Bear Trap: major sweep low reclaiming back into/above 30-bar swing low
            (
                cur_bar.low < min(sweep_lo - atr * 0.18, prev_bar.low)
                and cur_bar.close >= sweep_lo - atr * 0.20
                and cur_lower_wick >= max(bar_body * 2.0, bar_rng * 0.58)
                and bar_rng >= atr * 1.25
                and (
                    cur_bar.close > cur_bar.open
                    or (candle_pattern == "Bullish Hammer / Pinbar" and cur_bar.close >= cur_bar.low + bar_rng * 0.72)
                )
                and (
                    not bear_trend_active
                    or (
                        cur_bar.close > cur_bar.open
                        and cur_bar.close > sweep_lo
                        and (
                            cur_bar.close > prev_bar.high
                            or (candle_pattern == "Bullish Hammer / Pinbar" and cur_bar.close >= fast_now)
                        )
                    )
                )
            )
            # 2-candle Bear Trap: prior candle flushed low below major support, current strong green candle breaks above EMA9 & support
            or (
                prev_bar.low < sweep_lo - atr * 0.25
                and prev_rng >= atr * 0.90
                and cur_bar.close > cur_bar.open
                and cur_bar.close > prev_bar.open
                and cur_bar.close > sweep_lo
                and cur_bar.close > fast_now
                and bar_body >= atr * 0.40
                and bar_rng >= atr * 0.95
            )
            # High-Range Bullish Engulfing reversal right at major 30-bar support
            or (
                candle_pattern == "Bullish Engulfing"
                and (not bear_trend_active or cur_bar.close > fast_now)
                and min(cur_bar.low, prev_bar.low) <= sup_prev + atr * 0.15
                and bar_rng >= atr * 1.25
                and bar_body >= bar_rng * 0.58
            )
        )
    )

    sweep_bull = (
        major_swing_ok
        and major_vol_ok
        and adx >= 16.5
        and min(cur_bar.low, prev_bar.low) < sweep_lo - atr * 0.18
        and cur_bar.close > sweep_lo
        and bar_rng >= atr * 1.00
        and solid_bull_bar
        and price > fast_now
        and htf_bias != "BEAR"
        and 38.0 <= rsi <= 66.0
        and early_not_overextended
    )
    sweep_bear = (
        major_swing_ok
        and major_vol_ok
        and adx >= 16.5
        and max(cur_bar.high, prev_bar.high) > sweep_hi + atr * 0.18
        and cur_bar.close < sweep_hi
        and bar_rng >= atr * 1.00
        and solid_bear_bar
        and price < fast_now
        and htf_bias != "BULL"
        and 34.0 <= rsi <= 62.0
        and early_not_overextended
    )

    qptp_bull = qptp.pinpoint_signal == "BUY" and htf_bias != "BEAR" and scalp_bull_ok and not_overextended and not is_sideways_chop
    qptp_bear = qptp.pinpoint_signal == "SELL" and htf_bias != "BULL" and scalp_bear_ok and not_overextended and not is_sideways_chop

    # Early Resistance Rejection SELL & Support Bounce BUY (catches reversals near RES/SUP instead of 4 candles late)
    res_30 = max(c.high for c in candles[-30:-1]) if len(candles) >= 31 else max(c.high for c in candles[:-1])
    sup_30 = min(c.low for c in candles[-30:-1]) if len(candles) >= 31 else min(c.low for c in candles[:-1])
    res_reject_bear = (
        max(c.high for c in candles[-4:]) >= res_30 - atr * 0.35
        and cur_bar.close < cur_bar.open
        and bar_body >= atr * 0.15
        and price < fast_now
        and (prev_bar.close <= prev_bar.open or cur_bar.close < prev_bar.low)
        and scalp_vol_ok
        and rsi >= 32.0
        and htf_bias != "BULL"
        and not is_sideways_chop
    )
    sup_bounce_bull = (
        min(c.low for c in candles[-4:]) <= sup_30 + atr * 0.35
        and cur_bar.close > cur_bar.open
        and bar_body >= atr * 0.15
        and price > fast_now
        and (prev_bar.close >= prev_bar.open or cur_bar.close > prev_bar.high)
        and scalp_vol_ok
        and rsi <= 68.0
        and htf_bias != "BEAR"
        and not is_sideways_chop
    )

    fake_pb = detect_fake_pullback_reversal(candles, atr, fast_now, adx, ema_s=slow_now)
    if is_sideways_chop or (qptp.direction == 0 and qptp.pinpoint_signal == "NONE" and adx < 14.5 and fake_pb is None and not (fakeout_bull or fakeout_bear or sweep_bull or sweep_bear or sup_bounce_bull or res_reject_bear)):
        action: Literal["BUY", "SELL", "WAIT"] = "WAIT"
        confidence = 40
        reason = f"Sideways / Range-Bound Guard (ADX {adx:.1f}, {qptp.reason})"
    elif adx < adx_min and fake_pb is None and not (fakeout_bull or fakeout_bear or early_bull or early_bear or structure_bull or structure_bear):
        action: Literal["BUY", "SELL", "WAIT"] = "WAIT"
        confidence = 40
        reason = f"Weak / Choppy Trend (ADX {adx:.1f} < {adx_min:.0f}, RSI {rsi:.1f})"
    elif fakeout_bull and not fakeout_bear:
        action = "BUY"
        confidence = min(94, int(89 + min(volume_ratio * 2.0, 5)))
        reason = f"Fake Breakout / Bear Trap BUY Reversal ({candle_pattern}, Sweep {sweep_lo:.{prec}f} -> {cur_bar.close:.{prec}f}, ADX {adx:.1f})"
    elif fakeout_bear and not fakeout_bull:
        action = "SELL"
        confidence = min(94, int(89 + min(volume_ratio * 2.0, 5)))
        reason = f"Fake Breakout / Bull Trap SELL Reversal ({candle_pattern}, Rejection {max(cur_bar.high, prev_bar.high):.{prec}f} -> {cur_bar.close:.{prec}f}, ADX {adx:.1f})"
    elif fake_pb is not None and (avg_vol == 0.0 or cur_bar.volume == 0.0 or volume_ratio >= 0.80):
        action = fake_pb[0]
        confidence = min(94, max(89, int(87 + min(max(adx - 14.0, 0.0), 8.0))))
        reason = f"{fake_pb[1]} (ADX {adx:.1f})"
    elif (
        bullish_cross
        and meaningful_cross
        and price > macro_now
        and macd_hist > 0
        and 42.0 <= rsi <= 66.0
        and htf_bias != "BEAR"
        and scalp_bull_ok
        and not_overextended
    ):
        action = "BUY"
        confidence = min(96, int(82 + min(adx - adx_min, 14)))
        reason = (
            f"Strong BUY: EMA{fast_p}/{slow_p} Cross + Above EMA{macro_p} + MACD+ "
            f"(ADX {adx:.1f}, RSI {rsi:.1f})"
        )
    elif (
        bearish_cross
        and meaningful_cross
        and price < macro_now
        and macd_hist < 0
        and 34.0 <= rsi <= 58.0
        and htf_bias != "BULL"
        and scalp_bear_ok
        and not_overextended
    ):
        action = "SELL"
        confidence = min(96, int(82 + min(adx - adx_min, 14)))
        reason = (
            f"Strong SELL: EMA{fast_p}/{slow_p} Cross + Below EMA{macro_p} + MACD- "
            f"(ADX {adx:.1f}, RSI {rsi:.1f})"
        )
    elif bull_pullback and macd_hist > 0 and adx >= adx_min:
        action = "BUY"
        confidence = min(91, int(78 + min(adx - adx_min, 12)))
        reason = f"Pullback BUY Bounce off EMA{fast_p} + MACD+ (ADX {adx:.1f}, RSI {rsi:.1f})"
    elif bear_pullback and macd_hist < 0 and adx >= adx_min:
        action = "SELL"
        confidence = min(91, int(78 + min(adx - adx_min, 12)))
        reason = f"Pullback SELL Rejection at EMA{fast_p} + MACD- (ADX {adx:.1f}, RSI {rsi:.1f})"
    elif early_bull:
        action = "BUY"
        confidence = min(84, int(73 + max(0.0, adx - early_adx_min)))
        reason = f"Early Fast BUY: Breakout Above EMA{fast_p}/{slow_p} + Rising MACD (ADX {adx:.1f}, RSI {rsi:.1f})"
    elif early_bear:
        action = "SELL"
        confidence = min(84, int(73 + max(0.0, adx - early_adx_min)))
        reason = f"Early Fast SELL: Breakdown Below EMA{fast_p}/{slow_p} + Falling MACD (ADX {adx:.1f}, RSI {rsi:.1f})"
    elif trend_rev_bull:
        action = "BUY"
        confidence = min(83, int(74 + min(adx - trend_rev_adx_min, 9)))
        reason = f"Fast Reversal BUY: Trend Shift Above EMA{fast_p}/{slow_p} + MACD+ (ADX {adx:.1f}, RSI {rsi:.1f})"
    elif trend_rev_bear:
        action = "SELL"
        confidence = min(83, int(74 + min(adx - trend_rev_adx_min, 9)))
        reason = f"Fast Reversal SELL: Trend Shift Below EMA{fast_p}/{slow_p} + MACD- (ADX {adx:.1f}, RSI {rsi:.1f})"
    elif sweep_bull:
        action = "BUY"
        confidence = min(89, int(79 + min(volume_ratio * 3.0, 10)))
        reason = f"Liquidity Sweep BUY Reversal: Stop-Hunt Reclaim + HTF Aligned (ADX {adx:.1f}, RSI {rsi:.1f})"
    elif sweep_bear:
        action = "SELL"
        confidence = min(89, int(79 + min(volume_ratio * 3.0, 10)))
        reason = f"Liquidity Sweep SELL Reversal: Stop-Hunt Rejection + HTF Aligned (ADX {adx:.1f}, RSI {rsi:.1f})"
    elif sup_bounce_bull:
        action = "BUY"
        confidence = min(87, int(77 + max(0.0, adx - 12.0) * 0.5))
        reason = f"Support Bounce BUY Reversal at SUP {sup_30:.{prec}f} (ADX {adx:.1f}, RSI {rsi:.1f})"
    elif res_reject_bear:
        action = "SELL"
        confidence = min(87, int(77 + max(0.0, adx - 12.0) * 0.5))
        reason = f"Resistance Rejection SELL Reversal at RES {res_30:.{prec}f} (ADX {adx:.1f}, RSI {rsi:.1f})"
    elif structure_bull:
        action = "BUY"
        confidence = min(85, int(75 + min(volume_ratio * 3.0, 10)))
        reason = f"Market Structure BUY Breakout: Above Swing High + VWAP ({volume_ratio:.1f}x Vol, RSI {rsi:.1f})"
    elif structure_bear:
        action = "SELL"
        confidence = min(85, int(75 + min(volume_ratio * 3.0, 10)))
        reason = f"Market Structure SELL Breakdown: Below Swing Low + VWAP ({volume_ratio:.1f}x Vol, RSI {rsi:.1f})"
    elif (bull_score >= 4 and macro_bull_ok and fast_now > slow_now and price > fast_now and macd_hist > 0 and (44.0 <= rsi <= (84.0 if adx >= 28.0 else 68.0)) and adx >= adx_trend_min and htf_bias != "BEAR" and scalp_bull_ok and not_overextended) or strong_cont_bull:
        action = "BUY"
        confidence = min(86, int(74 + (adx - adx_min) * 0.5))
        reason = f"Confirmed BUY Trend: EMA{fast_p} > EMA{slow_p} + MACD+ (ADX {adx:.1f}, RSI {rsi:.1f})"
    elif (bear_score >= 4 and macro_bear_ok and fast_now < slow_now and price < fast_now and macd_hist < 0 and ((0.0 if adx >= 28.0 else 32.0) <= rsi <= 56.0) and adx >= adx_trend_min and htf_bias != "BULL" and scalp_bear_ok and not_overextended) or strong_cont_bear:
        action = "SELL"
        confidence = min(86, int(74 + (adx - adx_min) * 0.5))
        reason = f"Confirmed SELL Trend: EMA{fast_p} < EMA{slow_p} + MACD- (ADX {adx:.1f}, RSI {rsi:.1f})"
    elif qptp_bull:
        action = "BUY"
        confidence = min(92, int(78 + qptp.confidence_boost + max(0.0, adx - 16.0) * 0.4))
        reason = f"{qptp.reason} + Anti-Sweep SL"
    elif qptp_bear:
        action = "SELL"
        confidence = min(92, int(78 + qptp.confidence_boost + max(0.0, adx - 16.0) * 0.4))
        reason = f"{qptp.reason} + Anti-Sweep SL"
    else:
        action = "WAIT"
        confidence = 45
        htf_note = f", HTF={htf_bias}" if htf_bias else ""
        reason = f"Wait for Full Confluence (ADX {adx:.1f}, RSI {rsi:.1f}{htf_note})"

    # Strictly enforce YASH indicator alignment for normal trend setups, while letting verified Fake Breakout / Fake Pullback reversals act immediately
    is_fakeout_signal = (
        ((fakeout_bull or (fake_pb is not None and fake_pb[0] == "BUY")) and action == "BUY")
        or ((fakeout_bear or (fake_pb is not None and fake_pb[0] == "SELL")) and action == "SELL")
    )
    if action == "BUY" and has_upper_rejection(cur_bar, atr) and not fakeout_bull:
        action = "WAIT"
        confidence = 44
        reason = "Wait: Inverted Hammer / Shooting Star Upper Rejection at High"
    elif action == "SELL" and has_lower_rejection(cur_bar, atr) and not fakeout_bear:
        action = "WAIT"
        confidence = 44
        reason = "Wait: Hammer Lower Rejection at Low"
    yash_bias = qptp.direction if qptp.direction != 0 else qptp.last_marker_dir
    if action == "BUY" and yash_bias == -1 and not is_fakeout_signal:
        action = "WAIT"
        confidence = 44
        reason = f"Wait: YASH Indicator is Downtrend ({qptp.reason})"
    elif action == "SELL" and yash_bias == 1 and not is_fakeout_signal:
        action = "WAIT"
        confidence = 44
        reason = f"Wait: YASH Indicator is Uptrend ({qptp.reason})"
    elif action == "WAIT" and not is_sideways_chop and adx >= 12.0 and "Sideways" not in qptp.reason and not_overextended:
        if (
            qptp.direction == 1
            and qptp.last_marker_dir == 1
            and price > qptp.pulse_line
            and htf_bias != "BEAR"
            and abs(price - qptp.pulse_line) <= atr * 3.5
            and cur_bar.close > cur_bar.open
            and scalp_vol_ok
            and not has_upper_rejection(cur_bar, atr)
        ):
            action = "BUY"
            confidence = min(88, int(76 + qptp.confidence_boost))
            reason = f"YASH Active Uptrend BUY ({qptp.reason})"
        elif (
            qptp.direction == -1
            and qptp.last_marker_dir == -1
            and price < qptp.pulse_line
            and htf_bias != "BULL"
            and abs(price - qptp.pulse_line) <= atr * 3.5
            and cur_bar.close < cur_bar.open
            and scalp_vol_ok
            and not has_lower_rejection(cur_bar, atr)
        ):
            action = "SELL"
            confidence = min(88, int(76 + qptp.confidence_boost))
            reason = f"YASH Active Downtrend SELL ({qptp.reason})"

    # Use wider wick-safe SL buffer with hard minimum floor so quiet ATR never produces a micro-SL
    is_crypto = dhan_segment == "CRYPTO" or symbol.endswith("-USD")
    is_fx = dhan_segment == "FX"
    is_commodity = dhan_segment == "COMMODITY"
    swing_bars = 10 if is_scalp else 14
    if is_crypto:
        min_risk_pct = 0.0040 if is_scalp else 0.0075
        max_atr_mult = 3.0 if is_scalp else 3.2
    elif is_fx:
        min_risk_pct = 0.0016 if is_scalp else 0.0018
        max_atr_mult = 2.8 if is_scalp else 2.8
    elif is_commodity:
        min_risk_pct = 0.0032 if is_scalp else 0.0040
        max_atr_mult = 2.9 if is_scalp else 2.9
    else:
        min_risk_pct = 0.0024 if is_scalp else 0.0030
        max_atr_mult = 2.8 if is_scalp else 2.8
    tp_mults = (0.95, 1.85, 2.85) if is_scalp else ((1.10, 2.05, 3.05) if timeframe == "5m" else (1.15, 2.15, 3.25))
    limit_ext_atr = 0.70 if is_scalp else 0.95
    sl_sweep_atr = 0.65 if is_scalp else 0.45

    if action == "WAIT":
        entry_price = None
        stop_loss = None
        target_1 = None
        target_2 = None
        target_3 = None
    elif action == "SELL":
        recent_high = max(c.high for c in candles[-swing_bars:])
        micro_buf = 10 ** -prec
        # Keep Sell entry tightly anchored 1 tick above live price so entries fill immediately without missing the move
        entry_price = round(price + micro_buf, prec)
        # Add liquidity-sweep buffer behind swing high so wicks do not prematurely tag SL
        raw_risk = max((recent_high - entry_price) + atr * sl_sweep_atr, atr * (2.15 if is_scalp else 1.95))
        risk = max(min(raw_risk, atr * max_atr_mult), entry_price * min_risk_pct)
        stop_loss = round(entry_price + risk, prec)
        target_1 = round(entry_price - risk * tp_mults[0], prec)
        target_2 = round(entry_price - risk * tp_mults[1], prec)
        target_3 = round(entry_price - risk * tp_mults[2], prec)
    else:
        recent_low = min(c.low for c in candles[-swing_bars:])
        micro_buf = 10 ** -prec
        # Keep Buy entry tightly anchored 1 tick below live price so entries fill immediately without missing the move
        entry_price = round(price - micro_buf, prec)
        # Add liquidity-sweep buffer below swing low so wicks do not prematurely tag SL
        raw_risk = max((entry_price - recent_low) + atr * sl_sweep_atr, atr * (2.15 if is_scalp else 1.95))
        risk = max(min(raw_risk, atr * max_atr_mult), entry_price * min_risk_pct)
        stop_loss = round(entry_price - risk, prec)
        target_1 = round(entry_price + risk * tp_mults[0], prec)
        target_2 = round(entry_price + risk * tp_mults[1], prec)
        target_3 = round(entry_price + risk * tp_mults[2], prec)

    lookback = candles[-30:]
    support_level = round(min(c.low for c in lookback), prec)
    resistance_level = round(max(c.high for c in lookback), prec)
    hist_stats = compute_historical_setup_stats(candles, lookback=1000, timeframe=timeframe)
    hist_win_rate = float(hist_stats["win_rate"])
    hist_trades = int(hist_stats["trades"])
    hist_wins = int(hist_stats["wins"])
    hist_losses = int(hist_stats["losses"])
    hist_tp1_hits = int(hist_stats["tp1_hits"])
    hist_tp2_hits = int(hist_stats["tp2_hits"])
    hist_tp3_hits = int(hist_stats["tp3_hits"])

    # Slight confidence boost when price agrees with VWAP / QPTP institutional anchor
    if action == "BUY" and price >= vwap:
        confidence = min(98, confidence + 3 + (2 if is_scalp and volume_ratio >= 1.25 else 0))
    elif action == "SELL" and price <= vwap:
        confidence = min(98, confidence + 3 + (2 if is_scalp and volume_ratio >= 1.25 else 0))
    if action in ("BUY", "SELL") and qptp.pinpoint_signal == action:
        confidence = min(98, confidence + qptp.confidence_boost)

    if adx < adx_min:
        market_regime = "Choppy / Range-Bound"
    elif price > macro_now and fast_now > slow_now:
        market_regime = "Strong Uptrend"
    elif price < macro_now and fast_now < slow_now:
        market_regime = "Strong Downtrend"
    else:
        market_regime = "Transition / Pullback"

    vwap_side = "Above VWAP (Bullish)" if price >= vwap else "Below VWAP (Bearish)"
    mode_tag = "1m Scalp" if is_scalp else f"{timeframe} Intraday"
    ai_factors = [
        f"Mode ({mode_tag}): EMA{fast_p} ({fast_now:.{prec}f}) vs EMA{slow_p} ({slow_now:.{prec}f}) vs EMA{macro_p} ({macro_now:.{prec}f})",
        f"Momentum: MACD({macd_cfg[0]},{macd_cfg[1]},{macd_cfg[2]}) {'Positive (+)' if macd_hist > 0 else 'Negative (-)'} | RSI({rsi_p}) {rsi:.1f}",
        f"Trend Strength: ADX({adx_p}) {adx:.1f} ({'Trending >= ' + str(int(adx_min)) if adx >= adx_min else 'Weak < ' + str(int(adx_min))})",
        f"VWAP Anchor: {vwap:.{prec}f} ({vwap_side})",
        f"Price Action: {candle_pattern} | Volume {volume_ratio:.2f}x avg",
        f"Yash Trend Pulse (YTP): {qptp.reason} (Line {qptp.pulse_line:.{prec}f})",
        f"Key Zones: Support {support_level:.{prec}f} | Resistance {resistance_level:.{prec}f}",
    ]
    if hist_trades > 0:
        ai_factors.append(
            f"Setup History: {hist_trades}x formed | {hist_wins} Wins ({hist_win_rate:.1f}%) | TP1: {hist_tp1_hits}, TP2: {hist_tp2_hits}, TP3: {hist_tp3_hits} | SL: {hist_losses}"
        )
    if htf_bias:
        ai_factors.append(f"Higher Timeframe Bias: {htf_bias}")

    return ScanSignal(
        symbol=symbol,
        display_name=display_name,
        timeframe=timeframe,
        source=source,
        price=round(price, prec),
        change_pct=round(change_pct, 2),
        action=action,
        confidence=confidence,
        entry_price=entry_price,
        stop_loss=stop_loss,
        target_1=target_1,
        target_2=target_2,
        target_3=target_3,
        ema_fast=round(fast_now, prec),
        ema_slow=round(slow_now, prec),
        rsi=round(rsi, 1),
        atr=round(atr, prec),
        adx=round(adx, 1),
        support_level=support_level,
        resistance_level=resistance_level,
        candle_pattern=candle_pattern,
        market_regime=market_regime,
        volume_ratio=volume_ratio,
        vwap=round(vwap, prec),
        hist_win_rate=hist_win_rate,
        hist_trades=hist_trades,
        hist_wins=hist_wins,
        hist_losses=hist_losses,
        hist_tp1_hits=hist_tp1_hits,
        hist_tp2_hits=hist_tp2_hits,
        hist_tp3_hits=hist_tp3_hits,
        ai_factors=ai_factors,
        chart_closes=[round(v, prec) for v in closes[-250:]],
        chart_candles=[
            {
                "t": c.ts,
                "o": round(c.open, prec),
                "h": round(c.high, prec),
                "l": round(c.low, prec),
                "c": round(c.close, prec),
            }
            for c in candles[-250:]
        ],
        chart_ema_fast=[round(v, prec) for v in ema_fast[-250:]],
        chart_ema_slow=[round(v, prec) for v in ema_slow[-250:]],
        chart_pulse=qptp.chart_pulse,
        chart_markers=(
            list(qptp.chart_markers or [])
            + (
                [{"ts": cur_bar.ts, "price": round(cur_bar.low if action == "BUY" else cur_bar.high, prec), "text": f"FAKEOUT {action}", "side": action}]
                if is_fakeout_signal
                else []
            )
        )[-10:],
        qptp_dir=qptp.direction,
        qptp_major_reversal=qptp.major_reversal,
        reason=reason,
        dhan_security_id=dhan_security_id,
        dhan_segment=dhan_segment,
    )
