"""Comprehensive professional market intelligence engine (Parts 1-15).

Reuses existing indicators and primitives from `dhan_bot.scanner`, `dhan_bot.quant_pulse`,
and `dhan_bot.quant_council` without duplicating working logic, and enforces strict
real-data availability (marking missing volume, depth, CVD, OI, options, and liquidation
feeds as explicitly unavailable rather than fabricating data).
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from dhan_bot.quant_council import detect_liquidity_sweep, detect_session_utc
from dhan_bot.quant_pulse import QuantPulseResult, compute_quant_pulse
from dhan_bot.scanner import (
    Candle,
    compute_adx,
    compute_atr,
    compute_ema,
    compute_macd,
    compute_rsi,
    compute_vwap,
    detect_candle_pattern,
    price_precision,
)


def _unavail(reason: str) -> dict[str, Any]:
    """Return explicit unavailable status when a connected feed lacks required data."""
    return {"available": False, "status": "unavailable", "reason": reason}


# ---------------------------------------------------------------------------
# Missing Standard Indicators (reusing scanner primitives where already built)
# ---------------------------------------------------------------------------


def compute_sma(values: Sequence[float], period: int = 20) -> list[float]:
    """Compute Simple Moving Average series."""
    if period <= 0 or len(values) < period:
        return [float(values[-1])] * len(values) if values else []
    out = [float(values[0])] * len(values)
    roll = sum(float(v) for v in values[:period])
    out[period - 1] = roll / period
    for i in range(period, len(values)):
        roll += float(values[i]) - float(values[i - period])
        out[i] = roll / period
    for i in range(period - 1):
        out[i] = sum(float(v) for v in values[: i + 1]) / (i + 1)
    return out


def compute_bollinger_bands(
    closes: Sequence[float],
    period: int = 20,
    num_std: float = 2.0,
) -> dict[str, float]:
    """Compute Bollinger Bands, bandwidth %, and %B using SMA + sample stdev."""
    if len(closes) < period:
        px = float(closes[-1]) if closes else 0.0
        return {"middle": px, "upper": px, "lower": px, "bandwidth_pct": 0.0, "percent_b": 0.5}
    window = [float(c) for c in closes[-period:]]
    mid = sum(window) / period
    var = sum((x - mid) ** 2 for x in window) / period
    std = math.sqrt(var)
    upper = mid + num_std * std
    lower = mid - num_std * std
    bw_pct = ((upper - lower) / mid) * 100.0 if mid > 0 else 0.0
    rng = max(upper - lower, 1e-9)
    pct_b = (float(closes[-1]) - lower) / rng
    return {
        "middle": round(mid, 5),
        "upper": round(upper, 5),
        "lower": round(lower, 5),
        "bandwidth_pct": round(bw_pct, 3),
        "percent_b": round(pct_b, 3),
        "std": round(std, 5),
    }


def compute_stochastic(
    candles: Sequence[Candle],
    k_period: int = 14,
    d_period: int = 3,
) -> dict[str, float]:
    """Compute Stochastic %K and %D oscillators from high/low/close."""
    if len(candles) < k_period + d_period:
        return {"k": 50.0, "d": 50.0, "prev_k": 50.0, "prev_d": 50.0}
    k_vals: list[float] = []
    for i in range(k_period - 1, len(candles)):
        win = candles[i - k_period + 1 : i + 1]
        hi = max(c.high for c in win)
        lo = min(c.low for c in win)
        k_vals.append(50.0 if hi <= lo else ((candles[i].close - lo) / (hi - lo)) * 100.0)
    if len(k_vals) < d_period + 1:
        k_now = k_vals[-1] if k_vals else 50.0
        return {"k": round(k_now, 2), "d": round(k_now, 2), "prev_k": round(k_now, 2), "prev_d": round(k_now, 2)}
    d_now = sum(k_vals[-d_period:]) / d_period
    d_prev = sum(k_vals[-d_period - 1 : -1]) / d_period
    return {
        "k": round(k_vals[-1], 2),
        "d": round(d_now, 2),
        "prev_k": round(k_vals[-2], 2),
        "prev_d": round(d_prev, 2),
    }


# ---------------------------------------------------------------------------
# Pivot / Geometry Helpers
# ---------------------------------------------------------------------------


def _extract_swings(
    candles: Sequence[Candle],
    left: int = 3,
    right: int = 2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Identify validated swing highs and swing lows from OHLC bars."""
    highs: list[dict[str, Any]] = []
    lows: list[dict[str, Any]] = []
    n = len(candles)
    for i in range(left, n - right):
        hi_i = candles[i].high
        lo_i = candles[i].low
        if all(hi_i >= candles[j].high for j in range(i - left, i + right + 1) if j != i):
            highs.append({"idx": i, "ts": candles[i].ts, "price": hi_i})
        if all(lo_i <= candles[j].low for j in range(i - left, i + right + 1) if j != i):
            lows.append({"idx": i, "ts": candles[i].ts, "price": lo_i})
    return highs, lows


def _lin_slope(points: Sequence[dict[str, Any]]) -> float:
    """Ordinary least-squares slope per bar index for a sequence of swing pivots."""
    if len(points) < 2:
        return 0.0
    xs = [float(p["idx"]) for p in points]
    ys = [float(p["price"]) for p in points]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    denom = sum((x - mx) ** 2 for x in xs)
    if denom <= 1e-12:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom


# ---------------------------------------------------------------------------
# Part 3: Professional Market Structure + OBs, FVGs, Liquidity & OTE
# ---------------------------------------------------------------------------


def analyze_market_structure(candles: Sequence[Candle], atr: float, prec: int = 2) -> dict[str, Any]:
    """Analyze External/Internal structure, BOS, CHoCH, MSS, Liquidity, OBs, FVGs & OTE."""
    n = len(candles)
    cur = candles[-1]
    major_hi, major_lo = _extract_swings(candles, left=4, right=3)
    minor_hi, minor_lo = _extract_swings(candles[-36:] if n > 36 else candles, left=2, right=1)

    ext_hi = major_hi[-2:] if len(major_hi) >= 2 else minor_hi[-2:]
    ext_lo = major_lo[-2:] if len(major_lo) >= 2 else minor_lo[-2:]

    hh = len(ext_hi) >= 2 and ext_hi[-1]["price"] > ext_hi[-2]["price"]
    lh = len(ext_hi) >= 2 and ext_hi[-1]["price"] < ext_hi[-2]["price"]
    hl = len(ext_lo) >= 2 and ext_lo[-1]["price"] > ext_lo[-2]["price"]
    ll = len(ext_lo) >= 2 and ext_lo[-1]["price"] < ext_lo[-2]["price"]

    int_hh = len(minor_hi) >= 2 and minor_hi[-1]["price"] > minor_hi[-2]["price"]
    int_hl = len(minor_lo) >= 2 and minor_lo[-1]["price"] > minor_lo[-2]["price"]
    int_lh = len(minor_hi) >= 2 and minor_hi[-1]["price"] < minor_hi[-2]["price"]
    int_ll = len(minor_lo) >= 2 and minor_lo[-1]["price"] < minor_lo[-2]["price"]

    ext_bias = "BULLISH" if (hh and hl) else ("BEARISH" if (lh and ll) else "RANGING")
    int_bias = "BULLISH" if (int_hh and int_hl) else ("BEARISH" if (int_lh and int_ll) else "RANGING")

    ref_hi = ext_hi[-1]["price"] if ext_hi else max(c.high for c in candles[-20:-1])
    ref_lo = ext_lo[-1]["price"] if ext_lo else min(c.low for c in candles[-20:-1])
    bos_bull = cur.close > ref_hi
    bos_bear = cur.close < ref_lo
    choch_bull = ext_bias in ("BEARISH", "RANGING") and (cur.close > (minor_hi[-1]["price"] if minor_hi else ref_hi))
    choch_bear = ext_bias in ("BULLISH", "RANGING") and (cur.close < (minor_lo[-1]["price"] if minor_lo else ref_lo))

    bodies = [abs(c.close - c.open) for c in candles[-21:-1]]
    avg_body = max(sum(bodies) / max(len(bodies), 1), atr * 0.15)
    cur_body = abs(cur.close - cur.open)
    displacement_ratio = round(cur_body / max(avg_body, 1e-9), 2)
    has_displacement = displacement_ratio >= 1.55 and cur_body >= atr * 0.75

    # Market Structure Shift (MSS): Break of internal/major structure accompanied by displacement
    mss = (
        "BULLISH_MSS" if ((choch_bull or bos_bull) and (has_displacement or cur.close > cur.open))
        else ("BEARISH_MSS" if ((choch_bear or bos_bear) and (has_displacement or cur.close < cur.open)) else "NONE")
    )

    # Strong vs Weak Highs/Lows: a low that caused BOS above prior high is a Strong Low; high swept without BOS is Weak High
    strong_low = bool(ext_lo and ext_bias == "BULLISH" and bos_bull)
    strong_high = bool(ext_hi and ext_bias == "BEARISH" and bos_bear)

    # Equal Highs / Equal Lows liquidity pools
    eq_tol = max(atr * 0.18, cur.close * 0.0005)
    eq_highs = any(
        abs(minor_hi[i]["price"] - minor_hi[j]["price"]) <= eq_tol
        for i in range(max(0, len(minor_hi) - 5), len(minor_hi))
        for j in range(i + 1, len(minor_hi))
    ) if len(minor_hi) >= 2 else False
    eq_lows = any(
        abs(minor_lo[i]["price"] - minor_lo[j]["price"]) <= eq_tol
        for i in range(max(0, len(minor_lo) - 5), len(minor_lo))
        for j in range(i + 1, len(minor_lo))
    ) if len(minor_lo) >= 2 else False

    sweep = detect_liquidity_sweep(candles, atr)
    bsl = round(max([p["price"] for p in minor_hi[-4:]] + [ref_hi]), prec)
    ssl = round(min([p["price"] for p in minor_lo[-4:]] + [ref_lo]), prec)
    int_hi_liq = round(minor_hi[-1]["price"], prec) if minor_hi else bsl
    int_lo_liq = round(minor_lo[-1]["price"], prec) if minor_lo else ssl

    # Dealing Range: Premium / Discount / Equilibrium / Optimal Trade Entry (0.618 - 0.786)
    rng_hi = max(c.high for c in candles[-40:])
    rng_lo = min(c.low for c in candles[-40:])
    span = max(rng_hi - rng_lo, 1e-9)
    pos_pct = ((cur.close - rng_lo) / span) * 100.0
    equilibrium = round((rng_hi + rng_lo) / 2.0, prec)
    zone = "EQUILIBRIUM" if 45.0 <= pos_pct <= 55.0 else ("PREMIUM" if pos_pct > 55.0 else "DISCOUNT")

    fib_bull = {
        "0.236": round(rng_hi - span * 0.236, prec),
        "0.382": round(rng_hi - span * 0.382, prec),
        "0.500": equilibrium,
        "0.618": round(rng_hi - span * 0.618, prec),
        "0.786": round(rng_hi - span * 0.786, prec),
    }
    fib_bear = {
        "0.236": round(rng_lo + span * 0.236, prec),
        "0.382": round(rng_lo + span * 0.382, prec),
        "0.500": equilibrium,
        "0.618": round(rng_lo + span * 0.618, prec),
        "0.786": round(rng_lo + span * 0.786, prec),
    }
    fib_ext = {
        "1.272_bull": round(rng_lo + span * 1.272, prec),
        "1.618_bull": round(rng_lo + span * 1.618, prec),
        "2.000_bull": round(rng_lo + span * 2.0, prec),
        "1.272_bear": round(rng_hi - span * 1.272, prec),
        "1.618_bear": round(rng_hi - span * 1.618, prec),
        "2.000_bear": round(rng_hi - span * 2.0, prec),
    }
    in_bull_ote = fib_bull["0.786"] <= cur.close <= fib_bull["0.618"]
    in_bear_ote = fib_bear["0.618"] <= cur.close <= fib_bear["0.786"]

    # Fair Value Gaps (FVG / Imbalance) in last 24 candles
    bull_fvgs: list[dict[str, float]] = []
    bear_fvgs: list[dict[str, float]] = []
    start_f = max(2, n - 24)
    for i in range(start_f, n):
        c1, c3 = candles[i - 2], candles[i]
        if c3.low > c1.high + atr * 0.05 and cur.low > c1.high * 0.998:
            bull_fvgs.append({"low": round(c1.high, prec), "high": round(c3.low, prec), "ts": c3.ts})
        elif c3.high < c1.low - atr * 0.05 and cur.high < c1.low * 1.002:
            bear_fvgs.append({"low": round(c3.high, prec), "high": round(c1.low, prec), "ts": c3.ts})

    # Order Blocks, Breaker Blocks, Mitigation Blocks, Rejection Blocks (Supply & Demand)
    bull_obs: list[dict[str, float]] = []
    bear_obs: list[dict[str, float]] = []
    breaker_blocks: list[dict[str, Any]] = []
    mitigation_blocks: list[dict[str, Any]] = []
    for i in range(max(1, n - 28), n - 2):
        c0 = candles[i]
        nxt = candles[i + 1]
        if c0.close < c0.open and (candles[i + 2].close - c0.high) >= atr * 0.8 and nxt.close > c0.high:
            ob = {"low": round(c0.low, prec), "high": round(c0.high, prec), "ts": c0.ts}
            if cur.close < ob["low"]:
                breaker_blocks.append({"type": "BEARISH_BREAKER", **ob})
            elif ob["low"] <= cur.close <= ob["high"] + atr * 0.35:
                mitigation_blocks.append({"type": "DEMAND_MITIGATION", **ob})
            bull_obs.append(ob)
        elif c0.close > c0.open and (c0.low - candles[i + 2].close) >= atr * 0.8 and nxt.close < c0.low:
            ob = {"low": round(c0.low, prec), "high": round(c0.high, prec), "ts": c0.ts}
            if cur.close > ob["high"]:
                breaker_blocks.append({"type": "BULLISH_BREAKER", **ob})
            elif ob["low"] - atr * 0.35 <= cur.close <= ob["high"]:
                mitigation_blocks.append({"type": "SUPPLY_MITIGATION", **ob})
            bear_obs.append(ob)

    # Rejection Block: long wick tail at swing extreme
    latest_bull_rej = (min(cur.open, cur.close) - cur.low) >= atr * 0.55 and cur.close > cur.open
    latest_bear_rej = (cur.high - max(cur.open, cur.close)) >= atr * 0.55 and cur.close < cur.open

    return {
        "external_bias": ext_bias,
        "internal_bias": int_bias,
        "swings": {"hh": hh, "hl": hl, "lh": lh, "ll": ll, "strong_low": strong_low, "strong_high": strong_high},
        "bos": "BULLISH" if bos_bull else ("BEARISH" if bos_bear else "NONE"),
        "choch": "BULLISH" if choch_bull else ("BEARISH" if choch_bear else "NONE"),
        "mss": mss,
        "displacement": {"detected": has_displacement, "ratio": displacement_ratio},
        "liquidity": {
            "bsl": bsl,
            "ssl": ssl,
            "internal_high": int_hi_liq,
            "internal_low": int_lo_liq,
            "equal_highs": eq_highs,
            "equal_lows": eq_lows,
            "sweep": sweep,
            "rejection": "BULLISH_LIQ_REJECTION" if latest_bull_rej else ("BEARISH_LIQ_REJECTION" if latest_bear_rej else "NONE"),
        },
        "zones": {
            "range_high": round(rng_hi, prec),
            "range_low": round(rng_lo, prec),
            "equilibrium": equilibrium,
            "position_pct": round(pos_pct, 1),
            "active_zone": zone,
            "demand_zone": bull_obs[-1] if bull_obs else {"low": round(rng_lo, prec), "high": round(rng_lo + atr * 0.7, prec)},
            "supply_zone": bear_obs[-1] if bear_obs else {"low": round(rng_hi - atr * 0.7, prec), "high": round(rng_hi, prec)},
        },
        "fibonacci": {
            "bull_retracement": fib_bull,
            "bear_retracement": fib_bear,
            "extensions": fib_ext,
            "in_bull_ote": in_bull_ote,
            "in_bear_ote": in_bear_ote,
        },
        "order_blocks": {"bullish": bull_obs[-3:], "bearish": bear_obs[-3:]},
        "breaker_blocks": breaker_blocks[-2:],
        "mitigation_blocks": mitigation_blocks[-2:],
        "rejection_block": "BULLISH" if latest_bull_rej else ("BEARISH" if latest_bear_rej else "NONE"),
        "fvg": {"bullish": bull_fvgs[-3:], "bearish": bear_fvgs[-3:], "imbalance_present": bool(bull_fvgs or bear_fvgs)},
    }


# ---------------------------------------------------------------------------
# Part 1 + Part 2: Original Patterns, Divergences, False Signals & Chart Geometry
# ---------------------------------------------------------------------------


def analyze_patterns_and_traps(
    candles: Sequence[Candle],
    atr: float,
    adx: float,
    rsi_series: Sequence[float],
    closes: Sequence[float],
    ema_fast: Sequence[float],
    ema_slow: Sequence[float],
    bb: Mapping[str, float],
    stoch: Mapping[str, float],
    structure: Mapping[str, Any],
    base_reason: str,
) -> dict[str, Any]:
    """Detect candlestick patterns, traps, divergences, false crossovers & geometric chart patterns."""
    n = len(candles)
    c0, c1, c2 = candles[-1], candles[-2], candles[-3]
    rng0 = max(c0.high - c0.low, 1e-9)
    body0 = abs(c0.close - c0.open)
    uw0 = c0.high - max(c0.open, c0.close)
    lw0 = min(c0.open, c0.close) - c0.low
    rng1 = max(c1.high - c1.low, 1e-9)
    body1 = abs(c1.close - c1.open)

    base_candle_pat = detect_candle_pattern(candles)
    is_doji = (body0 / rng0) <= 0.14
    is_pinbar_bull = lw0 >= max(body0 * 1.8, rng0 * 0.55) and uw0 <= rng0 * 0.25
    is_pinbar_bear = uw0 >= max(body0 * 1.8, rng0 * 0.55) and lw0 <= rng0 * 0.25
    is_inside_bar = c0.high <= c1.high and c0.low >= c1.low
    is_outside_bar = c0.high > c1.high and c0.low < c1.low
    tweezer_tol = max(atr * 0.12, c0.close * 0.0003)
    tweezer_top = abs(c0.high - c1.high) <= tweezer_tol and c1.close > c1.open and c0.close < c0.open
    tweezer_bottom = abs(c0.low - c1.low) <= tweezer_tol and c1.close < c1.open and c0.close > c0.open
    morning_star = c2.close < c2.open and abs(c2.close - c2.open) >= atr * 0.4 and body1 <= rng1 * 0.45 and c0.close > c0.open and c0.close >= (c2.open + c2.close) / 2.0
    evening_star = c2.close > c2.open and abs(c2.close - c2.open) >= atr * 0.4 and body1 <= rng1 * 0.45 and c0.close < c0.open and c0.close <= (c2.open + c2.close) / 2.0

    # Breakout Retest, Failed Breakout, Whipsaw, SFP (Swing Failure Pattern)
    sup_win = min(c.low for c in candles[-18:-3]) if n >= 19 else min(c.low for c in candles[:-2])
    res_win = max(c.high for c in candles[-18:-3]) if n >= 19 else max(c.high for c in candles[:-2])
    breakout_retest_bull = c1.close > res_win and c0.low <= res_win + atr * 0.25 and c0.close > res_win and c0.close >= c0.open
    breakout_retest_bear = c1.close < sup_win and c0.high >= sup_win - atr * 0.25 and c0.close < sup_win and c0.close <= c0.open

    sfp_bear = max(c0.high, c1.high) > res_win and c0.close < res_win and c0.close < c0.open
    sfp_bull = min(c0.low, c1.low) < sup_win and c0.close > sup_win and c0.close > c0.open

    # Whipsaw: both >+1 ATR above & below EMA fast in last 4 bars without directional hold
    whipsaw = (
        max(c.high for c in candles[-4:]) > ema_fast[-1] + atr * 0.4
        and min(c.low for c in candles[-4:]) < ema_fast[-1] - atr * 0.4
        and adx < 18.0
    )

    # Oscillator Traps & Divergences
    rsi_div = "NONE"
    div_failure = False
    if len(rsi_series) >= 24:
        p1_hi = max(candles[-24:-12], key=lambda c: c.high)
        p2_hi = max(candles[-10:], key=lambda c: c.high)
        i1 = candles.index(p1_hi)
        i2 = candles.index(p2_hi)
        if p2_hi.high > p1_hi.high and rsi_series[i2] < rsi_series[i1] - 3.5:
            rsi_div = "BEARISH_RSI_DIVERGENCE"
            if c0.close > p2_hi.high:
                div_failure = True
        p1_lo = min(candles[-24:-12], key=lambda c: c.low)
        p2_lo = min(candles[-10:], key=lambda c: c.low)
        j1 = candles.index(p1_lo)
        j2 = candles.index(p2_lo)
        if p2_lo.low < p1_lo.low and rsi_series[j2] > rsi_series[j1] + 3.5:
            rsi_div = "BULLISH_RSI_DIVERGENCE"
            if c0.close < p2_lo.low:
                div_failure = True

    _, _, mh_now = compute_macd(closes) if len(closes) >= 35 else (0.0, 0.0, 0.0)
    _, _, mh_prev = compute_macd(closes[:-1]) if len(closes) >= 36 else (0.0, 0.0, 0.0)
    macd_false_cross = (
        (mh_prev > 0 and mh_now < 0 and c0.close > ema_slow[-1])
        or (mh_prev < 0 and mh_now > 0 and c0.close < ema_slow[-1])
    )
    ema_false_cross = (
        abs(ema_fast[-1] - ema_slow[-1]) < atr * 0.08
        and ((ema_fast[-2] <= ema_slow[-2] and ema_fast[-1] > ema_slow[-1] and c0.close < c0.open)
             or (ema_fast[-2] >= ema_slow[-2] and ema_fast[-1] < ema_slow[-1] and c0.close > c0.open))
    )
    bb_false_break = (
        (c0.high > bb["upper"] and c0.close < bb["upper"])
        or (c0.low < bb["lower"] and c0.close > bb["lower"])
    )
    stoch_false = (
        (stoch["k"] > stoch["d"] and stoch["prev_k"] <= stoch["prev_d"] and stoch["k"] > 78.0 and c0.close < c0.open)
        or (stoch["k"] < stoch["d"] and stoch["prev_k"] >= stoch["prev_d"] and stoch["k"] < 22.0 and c0.close > c0.open)
    )

    has_real_vol = sum(1 for c in candles[-20:] if c.volume > 0) >= 6
    vol_divergence: Any
    vol_climax: Any
    if has_real_vol:
        vols = [c.volume for c in candles[-20:]]
        avg_v = max(sum(vols[:-1]) / max(len(vols) - 1, 1), 1e-9)
        recent_v = sum(vols[-5:]) / 5.0
        prior_v = max(sum(vols[-12:-5]) / 7.0, 1e-9)
        price_rising = closes[-1] > closes[-6]
        price_falling = closes[-1] < closes[-6]
        if price_rising and recent_v < prior_v * 0.72:
            vol_divergence = "BEARISH_VOLUME_DIVERGENCE"
        elif price_falling and recent_v < prior_v * 0.72:
            vol_divergence = "BULLISH_VOLUME_DIVERGENCE"
        else:
            vol_divergence = "NONE"
        vol_climax = {"detected": (c0.volume / avg_v) >= 2.6, "ratio": round(c0.volume / avg_v, 2)}
    else:
        vol_divergence = _unavail("Bar volume unavailable from connected feed")
        vol_climax = _unavail("Bar volume unavailable from connected feed")

    vol_compression = bb["bandwidth_pct"] <= 0.35 or (rng0 < atr * 0.65 and adx < 18.0)
    vol_expansion = bb["bandwidth_pct"] >= 1.15 or rng0 >= atr * 1.65

    # Geometric Chart Patterns (Part 2) on recent 40 candles
    win = candles[-40:] if n >= 40 else candles
    sh, sl_p = _extract_swings(win, left=2, right=2)
    hi_slope = _lin_slope(sh[-4:]) if len(sh) >= 2 else 0.0
    lo_slope = _lin_slope(sl_p[-4:]) if len(sl_p) >= 2 else 0.0
    norm = max(atr * 0.04, 1e-9)

    rising_wedge = hi_slope > norm and lo_slope > hi_slope * 1.25
    falling_wedge = hi_slope < -norm and lo_slope < 0 and lo_slope > hi_slope * 0.75
    asc_triangle = abs(hi_slope) <= norm and lo_slope > norm
    desc_triangle = abs(lo_slope) <= norm and hi_slope < -norm
    sym_triangle = hi_slope < -norm and lo_slope > norm

    # Double / Triple Tops & Bottoms + Head & Shoulders / Inverse H&S
    p_tol = max(atr * 0.35, c0.close * 0.0012)
    dbl_top = len(sh) >= 2 and abs(sh[-1]["price"] - sh[-2]["price"]) <= p_tol and c0.close < max(sh[-1]["price"], sh[-2]["price"]) - atr * 0.4
    dbl_bot = len(sl_p) >= 2 and abs(sl_p[-1]["price"] - sl_p[-2]["price"]) <= p_tol and c0.close > min(sl_p[-1]["price"], sl_p[-2]["price"]) + atr * 0.4
    triple_top = len(sh) >= 3 and max(p["price"] for p in sh[-3:]) - min(p["price"] for p in sh[-3:]) <= p_tol * 1.2
    triple_bot = len(sl_p) >= 3 and max(p["price"] for p in sl_p[-3:]) - min(p["price"] for p in sl_p[-3:]) <= p_tol * 1.2
    hs_top = len(sh) >= 3 and sh[-2]["price"] > sh[-1]["price"] + atr * 0.25 and sh[-2]["price"] > sh[-3]["price"] + atr * 0.25 and abs(sh[-1]["price"] - sh[-3]["price"]) <= p_tol * 1.5
    inv_hs = len(sl_p) >= 3 and sl_p[-2]["price"] < sl_p[-1]["price"] - atr * 0.25 and sl_p[-2]["price"] < sl_p[-3]["price"] - atr * 0.25 and abs(sl_p[-1]["price"] - sl_p[-3]["price"]) <= p_tol * 1.5

    # Flags, Pennants, Parabolic, Rounding, Cup & Handle
    pole_up = (win[-10].close - win[-24].close) >= atr * 3.0 if len(win) >= 25 else False
    pole_dn = (win[-24].close - win[-10].close) >= atr * 3.0 if len(win) >= 25 else False
    consol = (max(c.high for c in win[-9:]) - min(c.low for c in win[-9:])) <= atr * 2.2
    bull_flag = pole_up and consol and hi_slope <= 0
    bear_flag = pole_dn and consol and lo_slope >= 0
    bull_pennant = pole_up and sym_triangle
    bear_pennant = pole_dn and sym_triangle
    parabolic = len(closes) >= 8 and abs(closes[-1] - closes[-8]) >= atr * 5.2 and abs(closes[-1] - ema_slow[-1]) >= atr * 2.6

    seg = max(4, len(win) // 3)
    m_start = sum(c.close for c in win[:seg]) / seg
    m_mid = sum(c.close for c in win[seg : seg * 2]) / seg
    m_end = sum(c.close for c in win[-seg:]) / seg
    rounding_bottom = m_mid < m_start - atr * 0.6 and m_end > m_mid + atr * 0.6
    rounding_top = m_mid > m_start + atr * 0.6 and m_end < m_mid - atr * 0.6
    cup_and_handle = rounding_bottom and c0.close >= max(c.high for c in win[-8:-1]) - atr * 0.5 and abs(m_end - m_start) <= atr * 1.5

    channel_breakout = (len(sh) >= 2 and c0.close > sh[-1]["price"] and abs(hi_slope - lo_slope) <= norm) or (len(sl_p) >= 2 and c0.close < sl_p[-1]["price"] and abs(hi_slope - lo_slope) <= norm)
    trendline_breakout = (hi_slope < -norm and c0.close > sh[-1]["price"]) if sh else False
    if not trendline_breakout and lo_slope > norm and sl_p:
        trendline_breakout = c0.close < sl_p[-1]["price"]

    chart_patterns: list[str] = []
    for name, flag in (
        ("Rising Wedge", rising_wedge),
        ("Falling Wedge", falling_wedge),
        ("Ascending Triangle", asc_triangle),
        ("Descending Triangle", desc_triangle),
        ("Symmetrical Triangle", sym_triangle),
        ("Bullish Flag", bull_flag),
        ("Bearish Flag", bear_flag),
        ("Bullish Pennant", bull_pennant),
        ("Bearish Pennant", bear_pennant),
        ("Head and Shoulders", hs_top),
        ("Inverse Head and Shoulders", inv_hs),
        ("Double Top", dbl_top),
        ("Double Bottom", dbl_bot),
        ("Triple Top", triple_top),
        ("Triple Bottom", triple_bot),
        ("Cup and Handle", cup_and_handle),
        ("Rounding Bottom", rounding_bottom),
        ("Rounding Top", rounding_top),
        ("Parabolic Move", parabolic),
        ("Channel Breakout", channel_breakout),
        ("Trendline Breakout", trendline_breakout),
        ("Swing Failure Pattern (SFP Bull)", sfp_bull),
        ("Swing Failure Pattern (SFP Bear)", sfp_bear),
    ):
        if flag:
            chart_patterns.append(name)

    candle_tags = [base_candle_pat]
    for cname, cond in (
        ("Doji", is_doji),
        ("Pin Bar Bullish", is_pinbar_bull),
        ("Pin Bar Bearish", is_pinbar_bear),
        ("Morning Star", morning_star),
        ("Evening Star", evening_star),
        ("Inside Bar", is_inside_bar),
        ("Outside Bar", is_outside_bar),
        ("Tweezer Top", tweezer_top),
        ("Tweezer Bottom", tweezer_bottom),
    ):
        if cond and cname not in candle_tags:
            candle_tags.append(cname)

    is_fake_bo = "Fake Breakout" in base_reason or "Bull Trap" in base_reason or sfp_bear
    is_fake_bd = "Fake Breakdown" in base_reason or "Bear Trap" in base_reason or sfp_bull

    return {
        "candlestick_patterns": candle_tags,
        "chart_patterns": chart_patterns or ["None"],
        "traps_and_breakouts": {
            "fake_breakout": is_fake_bo,
            "fake_breakdown": is_fake_bd,
            "bull_trap": is_fake_bo,
            "bear_trap": is_fake_bd,
            "liquidity_sweep": structure["liquidity"]["sweep"]["detected"],
            "stop_hunt": structure["liquidity"]["sweep"]["detected"] or sfp_bull or sfp_bear,
            "whipsaw": whipsaw,
            "breakout_retest": "BULLISH" if breakout_retest_bull else ("BEARISH" if breakout_retest_bear else "NONE"),
            "failed_breakout": is_fake_bo or is_fake_bd,
        },
        "divergences_and_false_signals": {
            "rsi_divergence": rsi_div,
            "divergence_failure": div_failure,
            "macd_false_crossover": macd_false_cross,
            "ema_false_crossover": ema_false_cross,
            "bb_false_breakout": bb_false_break,
            "stochastic_false_signal": stoch_false,
            "volume_divergence": vol_divergence,
            "volume_climax": vol_climax,
            "volatility_compression": vol_compression,
            "volatility_expansion": vol_expansion,
        },
    }


# ---------------------------------------------------------------------------
# Part 4: Professional Market Levels (PDH/PDL/PWH/PMH/Opens/Session/OR)
# ---------------------------------------------------------------------------


def analyze_professional_levels(
    candles: Sequence[Candle],
    daily_bars: Sequence[Candle],
    prec: int = 2,
) -> dict[str, Any]:
    """Compute PDH/PDL/PWH/PWL/PMH/PML/Opens/Session H-L & Opening Range strictly from real bars."""
    cur_ts = candles[-1].ts
    cur_dt = datetime.fromtimestamp(cur_ts, tz=timezone.utc)
    day_start_ts = int(cur_dt.replace(hour=0, minute=0, second=0, microsecond=0).timestamp())

    today_bars = [c for c in candles if c.ts >= day_start_ts] or list(candles[-12:])
    daily_open = round(today_bars[0].open, prec)
    or_bars = today_bars[: max(1, min(6, len(today_bars)))]
    opening_range = {"high": round(max(c.high for c in or_bars), prec), "low": round(min(c.low for c in or_bars), prec)}

    session = detect_session_utc(cur_ts)
    sess_start_hr = 13 if session == "NEW_YORK" else (7 if session == "LONDON" else (0 if session == "ASIAN" else cur_dt.hour))
    sess_start_ts = int(cur_dt.replace(hour=sess_start_hr, minute=0, second=0, microsecond=0).timestamp())
    sess_bars = [c for c in candles if c.ts >= sess_start_ts] or today_bars
    sess_or = sess_bars[: max(1, min(6, len(sess_bars)))]

    levels: dict[str, Any] = {
        "daily_open": daily_open,
        "session": session,
        "session_high": round(max(c.high for c in sess_bars), prec),
        "session_low": round(min(c.low for c in sess_bars), prec),
        "session_opening_range": {
            "high": round(max(c.high for c in sess_or), prec),
            "low": round(min(c.low for c in sess_or), prec),
        },
        "opening_range": opening_range,
    }

    if len(daily_bars) >= 2:
        prev_day = daily_bars[-2]
        levels["pdh"] = round(prev_day.high, prec)
        levels["pdl"] = round(prev_day.low, prec)
        levels["previous_session_close"] = round(prev_day.close, prec)
        levels["daily_open"] = round(daily_bars[-1].open, prec)
    else:
        prev_day_intraday = [c for c in candles if day_start_ts - 86400 <= c.ts < day_start_ts]
        if prev_day_intraday:
            levels["pdh"] = round(max(c.high for c in prev_day_intraday), prec)
            levels["pdl"] = round(min(c.low for c in prev_day_intraday), prec)
            levels["previous_session_close"] = round(prev_day_intraday[-1].close, prec)
        else:
            levels["pdh"] = _unavail("Insufficient prior-day bars")
            levels["pdl"] = _unavail("Insufficient prior-day bars")
            levels["previous_session_close"] = _unavail("Insufficient prior-day bars")

    if len(daily_bars) >= 14:
        cur_week = cur_dt.isocalendar()[:2]
        this_week = [b for b in daily_bars if datetime.fromtimestamp(b.ts, tz=timezone.utc).isocalendar()[:2] == cur_week]
        prev_weeks = [b for b in daily_bars if datetime.fromtimestamp(b.ts, tz=timezone.utc).isocalendar()[:2] < cur_week]
        last_w = prev_weeks[-7:] if prev_weeks else daily_bars[-14:-7]
        levels["pwh"] = round(max(b.high for b in last_w), prec)
        levels["pwl"] = round(min(b.low for b in last_w), prec)
        levels["weekly_open"] = round((this_week[0] if this_week else daily_bars[-7]).open, prec)
    else:
        levels["pwh"] = _unavail("Requires >= 14 daily bars")
        levels["pwl"] = _unavail("Requires >= 14 daily bars")
        levels["weekly_open"] = _unavail("Requires >= 14 daily bars")

    if len(daily_bars) >= 30:
        cur_ym = (cur_dt.year, cur_dt.month)
        this_mo = [b for b in daily_bars if (datetime.fromtimestamp(b.ts, tz=timezone.utc).year, datetime.fromtimestamp(b.ts, tz=timezone.utc).month) == cur_ym]
        prev_mo = [b for b in daily_bars if (datetime.fromtimestamp(b.ts, tz=timezone.utc).year, datetime.fromtimestamp(b.ts, tz=timezone.utc).month) < cur_ym]
        if prev_mo:
            levels["pmh"] = round(max(b.high for b in prev_mo), prec)
            levels["pml"] = round(min(b.low for b in prev_mo), prec)
        else:
            levels["pmh"] = _unavail("Requires prior calendar month bars")
            levels["pml"] = _unavail("Requires prior calendar month bars")
        levels["monthly_open"] = round(this_mo[0].open, prec) if this_mo else _unavail("Current month open missing")
    else:
        levels["pmh"] = _unavail("Requires >= 30 daily bars")
        levels["pml"] = _unavail("Requires >= 30 daily bars")
        levels["monthly_open"] = _unavail("Requires >= 30 daily bars")

    return levels


# ---------------------------------------------------------------------------
# Part 5 + Part 7: Volume Profile & VWAP Suite (Strictly gated by real volume)
# ---------------------------------------------------------------------------


def _build_profile(bars: Sequence[Candle], prec: int = 2, bins: int = 24) -> dict[str, Any]:
    """Compute POC, VAH, VAL (70% Value Area), HVNs, LVNs & Auction Balance from OHLCV."""
    lo = min(c.low for c in bars)
    hi = max(c.high for c in bars)
    span = max(hi - lo, 1e-9)
    step = span / bins
    hist = [0.0] * bins
    for c in bars:
        if c.volume <= 0:
            continue
        typ = (c.high + c.low + c.close) / 3.0
        idx = min(bins - 1, max(0, int((typ - lo) / step)))
        hist[idx] += c.volume
    total_v = sum(hist)
    if total_v <= 0:
        return _unavail("Zero volume in profile window")

    poc_idx = max(range(bins), key=lambda i: hist[i])
    va_target = total_v * 0.70
    va_vol = hist[poc_idx]
    l_idx = r_idx = poc_idx
    while va_vol < va_target and (l_idx > 0 or r_idx < bins - 1):
        lv = hist[l_idx - 1] if l_idx > 0 else -1.0
        rv = hist[r_idx + 1] if r_idx < bins - 1 else -1.0
        if rv >= lv and r_idx < bins - 1:
            r_idx += 1
            va_vol += hist[r_idx]
        elif l_idx > 0:
            l_idx -= 1
            va_vol += hist[l_idx]
        else:
            break

    avg_bin = total_v / bins
    hvns = [round(lo + (i + 0.5) * step, prec) for i, v in enumerate(hist) if v >= avg_bin * 1.45]
    lvns = [round(lo + (i + 0.5) * step, prec) for i, v in enumerate(hist) if 0 < v <= avg_bin * 0.45]
    poc = round(lo + (poc_idx + 0.5) * step, prec)
    val = round(lo + l_idx * step, prec)
    vah = round(lo + (r_idx + 1) * step, prec)
    cur_px = bars[-1].close
    rel = (
        "VALUE_ACCEPTED_INSIDE" if val <= cur_px <= vah
        else ("ABOVE_VAH_IMBALANCE" if cur_px > vah else "BELOW_VAL_IMBALANCE")
    )
    mid_bin = bins // 2
    upper_share = sum(hist[mid_bin:]) / total_v
    dist_shape = "P_SHAPE_BULL" if upper_share >= 0.62 else ("b_SHAPE_BEAR" if upper_share <= 0.38 else "BALANCED_D_SHAPE")
    return {
        "available": True,
        "poc": poc,
        "vah": vah,
        "val": val,
        "hvn": hvns[:4],
        "lvn": lvns[:4],
        "distribution_shape": dist_shape,
        "acceptance": rel,
    }


def analyze_volume_profile_and_vwap(candles: Sequence[Candle], prec: int = 2) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute Volume Profiles (Fixed/Session/Visible) + VWAP Suite when real volume is present."""
    has_real_vol = sum(1 for c in candles if c.volume > 0) >= max(5, len(candles) // 3)
    if not has_real_vol:
        reason = "Volume Profile & VWAP unavailable: connected feed provides zero/missing volume"
        return _unavail(reason), _unavail(reason)

    cur_dt = datetime.fromtimestamp(candles[-1].ts, tz=timezone.utc)
    day_ts = int(cur_dt.replace(hour=0, minute=0, second=0, microsecond=0).timestamp())
    sess_bars = [c for c in candles if c.ts >= day_ts]
    if len(sess_bars) < 5:
        sess_bars = list(candles[-24:])

    vp_visible = _build_profile(candles[-120:], prec=prec)
    vp_session = _build_profile(sess_bars, prec=prec)
    vp_fixed = _build_profile(candles[-60:], prec=prec)

    rolling_vwap = compute_vwap(candles[-30:])  # Reuses existing scanner primitive
    session_vwap = compute_vwap(sess_bars)

    hi_idx = max(range(len(candles)), key=lambda i: candles[i].high)
    lo_idx = min(range(len(candles)), key=lambda i: candles[i].low)
    anchored_high_vwap = compute_vwap(candles[hi_idx:])
    anchored_low_vwap = compute_vwap(candles[lo_idx:])

    devs = [(c.close - session_vwap) for c in sess_bars if c.volume > 0]
    sigma = max(math.sqrt(sum(d * d for d in devs) / max(len(devs), 1)), candles[-1].close * 0.0004)
    c0, c1 = candles[-1], candles[-2]
    z_score = round((c0.close - session_vwap) / sigma, 2)
    vwap_reclaim = c1.close < session_vwap and c0.close > session_vwap and c0.close > c0.open
    vwap_rejection = c0.high >= session_vwap and c0.close < session_vwap and c0.close < c0.open

    vp_out = {
        "available": True,
        "visible_range": vp_visible,
        "session_profile": vp_session,
        "fixed_range": vp_fixed,
        "poc": vp_visible.get("poc"),
        "vah": vp_visible.get("vah"),
        "val": vp_visible.get("val"),
        "hvn": vp_visible.get("hvn", []),
        "lvn": vp_visible.get("lvn", []),
        "distribution": vp_visible.get("distribution_shape"),
        "acceptance_state": vp_visible.get("acceptance"),
    }
    vwap_out = {
        "available": True,
        "vwap": round(rolling_vwap, prec),
        "session_vwap": round(session_vwap, prec),
        "anchored_vwap_high": round(anchored_high_vwap, prec),
        "anchored_vwap_low": round(anchored_low_vwap, prec),
        "bands": {
            "upper_2s": round(session_vwap + 2 * sigma, prec),
            "upper_1s": round(session_vwap + sigma, prec),
            "lower_1s": round(session_vwap - sigma, prec),
            "lower_2s": round(session_vwap - 2 * sigma, prec),
        },
        "z_score": z_score,
        "reclaim": vwap_reclaim,
        "rejection": vwap_rejection,
    }
    return vp_out, vwap_out


# ---------------------------------------------------------------------------
# Part 6 + Part 12: Order Flow, Market Depth, Derivatives & Real Availability
# ---------------------------------------------------------------------------


def analyze_order_flow_and_derivatives(
    candles: Sequence[Candle],
    atr: float,
    micro: Mapping[str, Any] | None,
    prec: int = 2,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Analyze real Order Flow (BBO, L2 Depth, Taker CVD, Footprint, Time&Sales) & Derivatives."""
    m = micro or {}
    bbo = m.get("bbo") or _unavail("BBO quote feed unavailable")
    depth = m.get("depth") or _unavail("Order book depth unavailable")
    taker_map: Mapping[int, Mapping[str, Any]] = m.get("taker_bars") or {}
    agg_info: Mapping[str, Any] = m.get("agg_trades") or {}
    deriv = m.get("derivatives") or _unavail("Derivatives OI/Funding unavailable")
    options = m.get("options") or _unavail("Options chain / PCR / GEX feed not connected")
    liq = m.get("liquidation") or _unavail("Liquidation stream not connected")

    # Taker CVD / Aggressive Buying & Selling / Absorption / Exhaustion (ONLY from real taker volume!)
    flow_series: list[tuple[Candle, float, float, int]] = []
    for c in candles[-40:]:
        tb = taker_map.get(c.ts)
        if tb and float(tb.get("total_vol") or 0.0) > 0 and float(tb.get("taker_buy_vol") or 0.0) >= 0:
            tv = float(tb["total_vol"])
            buy_v = min(tv, float(tb["taker_buy_vol"]))
            sell_v = max(0.0, tv - buy_v)
            flow_series.append((c, buy_v, sell_v, int(tb.get("trade_count") or 0)))

    if len(flow_series) >= 6:
        deltas = [bv - sv for _, bv, sv, _ in flow_series]
        cvd = []
        running = 0.0
        for d in deltas:
            running += d
            cvd.append(running)
        tot_buy = sum(bv for _, bv, _, _ in flow_series[-10:])
        tot_sell = sum(sv for _, _, sv, _ in flow_series[-10:])
        tot = max(tot_buy + tot_sell, 1e-9)
        buy_pressure_pct = round((tot_buy / tot) * 100.0, 1)
        last_bar, lbv, lsv, _ = flow_series[-1]
        last_delta = round(lbv - lsv, 4)

        # Delta divergence over last 15 bars
        half = len(flow_series) // 2
        px_hi_1 = max(x[0].high for x in flow_series[:half])
        px_hi_2 = max(x[0].high for x in flow_series[half:])
        px_lo_1 = min(x[0].low for x in flow_series[:half])
        px_lo_2 = min(x[0].low for x in flow_series[half:])
        cvd_hi_1 = max(cvd[:half])
        cvd_hi_2 = max(cvd[half:])
        cvd_lo_1 = min(cvd[:half])
        cvd_lo_2 = min(cvd[half:])
        delta_div = (
            "BEARISH_CVD_DIVERGENCE" if (px_hi_2 > px_hi_1 and cvd_hi_2 < cvd_hi_1)
            else ("BULLISH_CVD_DIVERGENCE" if (px_lo_2 < px_lo_1 and cvd_lo_2 > cvd_lo_1) else "NONE")
        )
        avg_v = sum(bv + sv for _, bv, sv, _ in flow_series[:-1]) / max(len(flow_series) - 1, 1)
        absorption = (
            (lbv + lsv) >= avg_v * 1.4
            and abs(last_bar.close - last_bar.open) <= atr * 0.45
        )
        exhaustion = (lbv + lsv) >= avg_v * 2.0 and ((lbv > lsv * 1.5 and last_bar.close < last_bar.open) or (lsv > lbv * 1.5 and last_bar.close > last_bar.open))
        taker_flow: dict[str, Any] = {
            "available": True,
            "cvd": round(cvd[-1], 4),
            "bar_delta": last_delta,
            "aggressive_buying_vol": round(lbv, 4),
            "aggressive_selling_vol": round(lsv, 4),
            "buying_pressure_pct": buy_pressure_pct,
            "selling_pressure_pct": round(100.0 - buy_pressure_pct, 1),
            "delta_divergence": delta_div,
            "absorption": absorption,
            "exhaustion": exhaustion,
        }
    else:
        taker_flow = _unavail("Real taker buy/sell volume not provided by connected feed")

    # Footprint & Time & Sales (ONLY from real aggTrades / Binance trade stream!)
    trades_list = agg_info.get("trades") if agg_info.get("available") else None
    if isinstance(trades_list, list) and trades_list:
        step = max(atr * 0.25, trades_list[-1]["price"] * 0.0002, 1e-6)
        buckets: dict[float, list[float]] = {}
        for tr in trades_list:
            lvl = round(round(float(tr["price"]) / step) * step, prec)
            b = buckets.setdefault(lvl, [0.0, 0.0])
            if tr.get("is_sell_aggressor"):
                b[1] += float(tr["qty"])
            else:
                b[0] += float(tr["qty"])
        fp_levels = sorted(
            [
                {"price": px, "buy_vol": round(v[0], 4), "sell_vol": round(v[1], 4), "delta": round(v[0] - v[1], 4)}
                for px, v in buckets.items()
            ],
            key=lambda x: x["buy_vol"] + x["sell_vol"],
            reverse=True,
        )[:6]
        t_span = max(1, int(trades_list[-1]["ts"]) - int(trades_list[0]["ts"]))
        footprint = {"available": True, "levels": fp_levels, "source": agg_info.get("source", "aggTrades")}
        time_sales = {
            "available": True,
            "trade_count": len(trades_list),
            "ticks_per_sec": round(len(trades_list) / t_span, 2),
            "avg_trade_size": round(sum(float(t["qty"]) for t in trades_list) / len(trades_list), 4),
        }
    else:
        footprint = _unavail("Tick-by-tick price cluster footprint requires exchange trade stream")
        trade_cnts = [int(x[3]) for x in flow_series if x[3] > 0]
        if trade_cnts:
            time_sales = {"available": True, "latest_bar_trades": trade_cnts[-1], "avg_bar_trades": round(sum(trade_cnts) / len(trade_cnts), 1)}
        else:
            time_sales = _unavail("Tick / Time & Sales count unavailable from connected feed")

    order_flow_out = {
        "bid_ask_spread": bbo,
        "market_depth": depth,
        "bid_ask_imbalance": depth.get("imbalance") if depth.get("available") else _unavail("Requires L2 order book depth"),
        "cvd_and_delta": taker_flow,
        "footprint": footprint,
        "time_and_sales": time_sales,
    }

    # Derivatives, RVOL, OI Divergence & Honest Unavailability
    has_real_vol = sum(1 for c in candles[-20:] if c.volume > 0) >= 6
    if has_real_vol:
        vols = [c.volume for c in candles[-21:-1] if c.volume > 0]
        avg_v = sum(vols) / max(len(vols), 1)
        rvol: Any = {"available": True, "rvol": round(candles[-1].volume / max(avg_v, 1e-9), 2)}
    else:
        rvol = _unavail("RVOL requires real exchange volume")

    oi_div: Any = _unavail("OI divergence requires futures open interest history")
    if deriv.get("available") and "oi_change_pct" in deriv and len(candles) >= 6:
        px_chg = ((candles[-1].close - candles[-6].close) / candles[-6].close) * 100.0 if candles[-6].close else 0.0
        oi_c = float(deriv["oi_change_pct"])
        if px_chg > 0.1 and oi_c > 0.05:
            oi_regime = "LONG_BUILDUP_BULLISH"
        elif px_chg > 0.1 and oi_c < -0.05:
            oi_regime = "SHORT_COVERING_DIVERGENCE"
        elif px_chg < -0.1 and oi_c > 0.05:
            oi_regime = "SHORT_BUILDUP_BEARISH"
        elif px_chg < -0.1 and oi_c < -0.05:
            oi_regime = "LONG_UNWIND_LIQUIDATION"
        else:
            oi_regime = "NEUTRAL_OI"
        oi_div = {"available": True, "price_change_pct": round(px_chg, 3), "oi_change_pct": oi_c, "interpretation": oi_regime}

    # Empirical intraday UTC hour & weekday bias from actual fetched bars
    by_hr: dict[int, list[float]] = {}
    for i in range(1, len(candles)):
        if candles[i - 1].close <= 0:
            continue
        hr = datetime.fromtimestamp(candles[i].ts, tz=timezone.utc).hour
        by_hr.setdefault(hr, []).append(((candles[i].close - candles[i - 1].close) / candles[i - 1].close) * 100.0)
    cur_hr = datetime.fromtimestamp(candles[-1].ts, tz=timezone.utc).hour
    hr_rets = by_hr.get(cur_hr) or []
    seasonality = {
        "available": bool(hr_rets),
        "utc_hour": cur_hr,
        "sample_bars": len(hr_rets),
        "avg_hour_return_pct": round(sum(hr_rets) / len(hr_rets), 4) if hr_rets else 0.0,
    }

    derivatives_out = {
        "rvol": rvol,
        "futures": deriv,
        "oi_divergence": oi_div,
        "options_pcr_gex_oi": options,
        "liquidation_heatmap": liq,
        "seasonality": seasonality,
    }
    return order_flow_out, derivatives_out


# ---------------------------------------------------------------------------
# Part 8 + Part 9 + Part 10 + Part 11: Sessions, Correlations, Theories & Regime
# ---------------------------------------------------------------------------


def analyze_correlations(
    candles: Sequence[Candle],
    peer_candles: Sequence[Candle],
    peer_symbol: str,
) -> dict[str, Any]:
    """Compute real Pearson correlation, breakdown, and relative strength vs peer benchmark."""
    if len(candles) < 20 or len(peer_candles) < 20 or not peer_symbol:
        return _unavail("Insufficient benchmark peer candle series for correlation analysis")

    peer_map = {c.ts: c.close for c in peer_candles}
    paired: list[tuple[float, float]] = []
    for c in candles[-60:]:
        if c.ts in peer_map:
            paired.append((c.close, peer_map[c.ts]))
    if len(paired) < 16:
        # Align by tail lengths when exact timestamps differ slightly across exchanges
        m = min(len(candles), len(peer_candles), 48)
        paired = [(candles[-m + i].close, peer_candles[-m + i].close) for i in range(m)]

    r_a = [(paired[i][0] - paired[i - 1][0]) / paired[i - 1][0] for i in range(1, len(paired)) if paired[i - 1][0] > 0]
    r_b = [(paired[i][1] - paired[i - 1][1]) / paired[i - 1][1] for i in range(1, len(paired)) if paired[i - 1][1] > 0]
    m_len = min(len(r_a), len(r_b))
    if m_len < 12:
        return _unavail("Insufficient overlapping return observations")
    r_a, r_b = r_a[-m_len:], r_b[-m_len:]

    def _corr(xs: Sequence[float], ys: Sequence[float]) -> float:
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
        return round(num / den, 3) if den > 1e-12 else 0.0

    long_corr = _corr(r_a, r_b)
    recent_corr = _corr(r_a[-10:], r_b[-10:]) if m_len >= 12 else long_corr
    breakdown = abs(long_corr) >= 0.40 and (abs(long_corr - recent_corr) >= 0.45 or (long_corr * recent_corr < -0.10))

    ret_a = ((paired[-1][0] - paired[-min(20, len(paired))][0]) / max(paired[-min(20, len(paired))][0], 1e-9)) * 100.0
    ret_b = ((paired[-1][1] - paired[-min(20, len(paired))][1]) / max(paired[-min(20, len(paired))][1], 1e-9)) * 100.0
    rs_spread = round(ret_a - ret_b, 3)

    corr_type = "POSITIVE" if long_corr >= 0.35 else ("NEGATIVE" if long_corr <= -0.35 else "UNCORRELATED")
    cross_confirm = (long_corr >= 0.45 and (r_a[-1] * r_b[-1] > 0)) or (long_corr <= -0.45 and (r_a[-1] * r_b[-1] < 0))
    return {
        "available": True,
        "peer_symbol": peer_symbol,
        "correlation": long_corr,
        "recent_correlation": recent_corr,
        "correlation_type": corr_type,
        "correlation_breakdown": breakdown,
        "relative_strength_pct": rs_spread,
        "relative_status": "RELATIVE_STRENGTH" if rs_spread > 0.08 else ("RELATIVE_WEAKNESS" if rs_spread < -0.08 else "INLINE"),
        "cross_asset_confirmation": cross_confirm,
    }


def analyze_theories_and_behaviour(
    candles: Sequence[Candle],
    atr: float,
    adx: float,
    qptp: QuantPulseResult,
    structure: Mapping[str, Any],
    traps_pkg: Mapping[str, Any],
    levels: Mapping[str, Any],
    vp: Mapping[str, Any],
    order_flow: Mapping[str, Any],
) -> dict[str, Any]:
    """Classify Wyckoff (Spring/UTAD), Elliott Wave, Dow Theory, AMD & Fakeout Probability."""
    cur = candles[-1]
    traps = traps_pkg["traps_and_breakouts"]
    divs = traps_pkg["divergences_and_false_signals"]
    liq = structure["liquidity"]
    sweep = liq["sweep"]
    zones = structure["zones"]

    # Wyckoff Accumulation/Distribution, Spring & UTAD
    rng_bars = candles[-36:] if len(candles) >= 36 else candles
    tr_hi = max(c.high for c in rng_bars[:-3]) if len(rng_bars) > 6 else zones["range_high"]
    tr_lo = min(c.low for c in rng_bars[:-3]) if len(rng_bars) > 6 else zones["range_low"]
    wyckoff_spring = (traps["bear_trap"] or (sweep["detected"] and sweep["side"] == "BUY")) and cur.low <= tr_lo + atr * 0.35 and cur.close > tr_lo
    wyckoff_utad = (traps["bull_trap"] or (sweep["detected"] and sweep["side"] == "SELL")) and cur.high >= tr_hi - atr * 0.35 and cur.close < tr_hi

    if wyckoff_spring:
        wyckoff_phase = "ACCUMULATION_SPRING"
    elif wyckoff_utad:
        wyckoff_phase = "DISTRIBUTION_UTAD"
    elif structure["external_bias"] == "BULLISH" and adx >= 19.0:
        wyckoff_phase = "MARKUP"
    elif structure["external_bias"] == "BEARISH" and adx >= 19.0:
        wyckoff_phase = "MARKDOWN"
    elif zones["active_zone"] == "DISCOUNT":
        wyckoff_phase = "ACCUMULATION"
    elif zones["active_zone"] == "PREMIUM":
        wyckoff_phase = "DISTRIBUTION"
    else:
        wyckoff_phase = "REACCUMULATION_OR_RANGE"

    # Elliott Wave swing-leg heuristic (pivots count & wave phase)
    hi_sw, lo_sw = _extract_swings(candles[-55:] if len(candles) >= 55 else candles, left=3, right=2)
    combined = sorted([(p["idx"], "H", p["price"]) for p in hi_sw] + [(p["idx"], "L", p["price"]) for p in lo_sw], key=lambda x: x[0])
    filtered: list[tuple[int, str, float]] = []
    for item in combined:
        if not filtered or filtered[-1][1] != item[1]:
            filtered.append(item)
        elif item[1] == "H" and item[2] > filtered[-1][2]:
            filtered[-1] = item
        elif item[1] == "L" and item[2] < filtered[-1][2]:
            filtered[-1] = item

    if len(filtered) >= 5:
        w_dir = "BULLISH" if structure["external_bias"] == "BULLISH" else "BEARISH"
        leg_n = ((len(filtered) - 1) % 5) + 1
        ew_stage = f"WAVE_{leg_n}_IMPULSE ({w_dir})" if leg_n in (1, 3, 5) else f"WAVE_{leg_n}_CORRECTION ({w_dir})"
    elif len(filtered) >= 3:
        ew_stage = "ABC_CORRECTION"
    else:
        ew_stage = "DEVELOPING"

    # Power of Three (AMD): Accumulation -> Manipulation Sweep -> Distribution Expansion
    if sweep["detected"] or wyckoff_spring or wyckoff_utad:
        amd_phase = "MANIPULATION_SWEEP"
    elif structure["displacement"]["detected"] and adx >= 20.0:
        amd_phase = "DISTRIBUTION_EXPANSION"
    else:
        amd_phase = "ACCUMULATION_RANGE"

    # Dow Theory confirmation
    dow_confirmed = (structure["swings"]["hh"] and structure["swings"]["hl"]) or (structure["swings"]["lh"] and structure["swings"]["ll"])

    # Session & Overlap Info
    sess = levels.get("session", detect_session_utc(cur.ts))
    hr = datetime.fromtimestamp(cur.ts, tz=timezone.utc).hour
    overlap = "LONDON_NEW_YORK_OVERLAP" if 13 <= hr < 16 else ("ASIAN_LONDON_OVERLAP" if 7 <= hr < 8 else "NONE")
    sor = levels.get("session_opening_range") or {}
    sess_breakout = (
        "FAKE_BREAKOUT_REJECTION" if (traps["fake_breakout"] or traps["fake_breakdown"])
        else ("ABOVE_SESSION_OR" if sor and cur.close > float(sor.get("high") or cur.close)
              else ("BELOW_SESSION_OR" if sor and cur.close < float(sor.get("low") or cur.close) else "INSIDE_SESSION_OR"))
    )

    # Auction & False Breakout Probability Score (0..100)
    fake_prob = 20
    if traps["fake_breakout"] or traps["fake_breakdown"]:
        fake_prob += 45
    if divs["rsi_divergence"] != "NONE":
        fake_prob += 15
    if divs["bb_false_breakout"]:
        fake_prob += 12
    if isinstance(divs["volume_divergence"], str) and "DIVERGENCE" in divs["volume_divergence"]:
        fake_prob += 12
    if traps["whipsaw"] or divs["volatility_compression"]:
        fake_prob += 10
    cvd_info = order_flow.get("cvd_and_delta") or {}
    if cvd_info.get("available") and cvd_info.get("delta_divergence") != "NONE":
        fake_prob += 12
    if vp.get("available") and vp.get("acceptance_state") == "VALUE_ACCEPTED_INSIDE" and (cur.high > zones["range_high"] * 0.999 or cur.low < zones["range_low"] * 1.001):
        fake_prob += 10
    fake_prob = max(5, min(95, fake_prob))

    failed_auction = traps["failed_breakout"] or (vp.get("available") and vp.get("acceptance_state") == "VALUE_ACCEPTED_INSIDE" and (liq["rejection"] != "NONE"))
    acceptance = vp.get("acceptance_state") if vp.get("available") else ("ACCEPTED_TREND" if adx >= 20.0 else "ROTATING_BALANCE")

    return {
        "sessions": {
            "active_session": sess,
            "overlap": overlap,
            "session_high": levels.get("session_high"),
            "session_low": levels.get("session_low"),
            "session_opening_range": sor,
            "session_breakout_behaviour": sess_breakout,
            "session_volatility": "HIGH" if divs["volatility_expansion"] else ("LOW_COMPRESSION" if divs["volatility_compression"] else "NORMAL"),
        },
        "market_behaviour": {
            "trend_strength": "STRONG" if adx >= 24.0 else ("MODERATE" if adx >= 17.0 else "WEAK_CHOP"),
            "efficiency_ratio": qptp.efficiency_ratio,
            "momentum_exhaustion": divs["rsi_divergence"] != "NONE" or bool(cvd_info.get("available") and cvd_info.get("exhaustion")),
            "volatility_regime": "EXPANSION" if divs["volatility_expansion"] else ("COMPRESSION" if divs["volatility_compression"] else "NORMAL"),
            "fake_breakout_probability": fake_prob,
            "failed_auction": bool(failed_auction),
            "price_rejection": liq["rejection"],
            "market_acceptance": acceptance,
            "reversal_confirmed": bool(traps["fake_breakout"] or traps["fake_breakdown"] or structure["mss"] != "NONE"),
        },
        "theories": {
            "wyckoff_phase": wyckoff_phase,
            "wyckoff_spring": wyckoff_spring,
            "wyckoff_utad": wyckoff_utad,
            "elliott_wave": ew_stage,
            "dow_theory_confirmed": dow_confirmed,
            "market_auction_theory": "FAILED_AUCTION" if failed_auction else ("IMBALANCE_TREND" if structure["displacement"]["detected"] else "BALANCE_VALUE"),
            "power_of_three_amd": amd_phase,
        },
    }


# ---------------------------------------------------------------------------
# Part 14: Master Professional Intelligence Engine & Custom Strategy Confluence
# ---------------------------------------------------------------------------


def analyze_market_intelligence(
    symbol: str,
    timeframe: str,
    candles: Sequence[Candle],
    *,
    base_reason: str = "",
    dhan_segment: str = "CRYPTO",
    micro: Mapping[str, Any] | None = None,
    qptp: QuantPulseResult | None = None,
) -> dict[str, Any]:
    """Run integrated professional market analysis reusing existing indicators cleanly."""
    if len(candles) < 35:
        return {"available": False, "reason": f"Need >= 35 bars for {symbol}"}

    is_scalp = timeframe == "1m"
    closes = [c.close for c in candles]
    prec = price_precision(symbol, dhan_segment, closes[-1])

    # Reuse scanner indicators
    ema_f = compute_ema(closes, 5 if is_scalp else 9)
    ema_s = compute_ema(closes, 13 if is_scalp else 21)
    sma_20 = compute_sma(closes, 20)
    rsi_arr = compute_rsi(closes, 9 if is_scalp else 14)
    atr = max(compute_atr(candles, 10 if is_scalp else 14), closes[-1] * 0.0008)
    adx = compute_adx(candles[-45:], 10 if is_scalp else 14)
    bb = compute_bollinger_bands(closes, 20, 2.0)
    stoch = compute_stochastic(candles, 14, 3)
    qptp_res = qptp or compute_quant_pulse(candles, prec=prec)

    structure = analyze_market_structure(candles, atr, prec=prec)
    traps_pkg = analyze_patterns_and_traps(
        candles, atr, adx, rsi_arr, closes, ema_f, ema_s, bb, stoch, structure, base_reason
    )
    m = micro or {}
    levels = analyze_professional_levels(candles, m.get("daily_bars") or [], prec=prec)
    vp, vwap_suite = analyze_volume_profile_and_vwap(candles, prec=prec)
    order_flow, derivatives = analyze_order_flow_and_derivatives(candles, atr, m, prec=prec)
    correlations = analyze_correlations(candles, m.get("peer_candles") or [], str(m.get("peer_symbol") or ""))
    theories_pkg = analyze_theories_and_behaviour(candles, atr, adx, qptp_res, structure, traps_pkg, levels, vp, order_flow)

    # Integrated Directional Confluence Score for YASH Custom Strategy Adjustments
    bull_pts = 0
    bear_pts = 0
    boosts: list[str] = []
    warnings: list[str] = []

    traps = traps_pkg["traps_and_breakouts"]
    divs = traps_pkg["divergences_and_false_signals"]
    theories = theories_pkg["theories"]
    beh = theories_pkg["market_behaviour"]
    zones = structure["zones"]
    fib = structure["fibonacci"]

    if theories["wyckoff_spring"] or traps["bear_trap"]:
        bull_pts += 12
        boosts.append("Wyckoff Spring / Bear Trap Sweep")
    if theories["wyckoff_utad"] or traps["bull_trap"]:
        bear_pts += 12
        boosts.append("Wyckoff UTAD / Bull Trap Rejection")
    if structure["mss"] == "BULLISH_MSS" or structure["bos"] == "BULLISH":
        bull_pts += 6
        boosts.append(f"Structure {structure['mss'] if structure['mss'] != 'NONE' else 'Bullish BOS'}")
    if structure["mss"] == "BEARISH_MSS" or structure["bos"] == "BEARISH":
        bear_pts += 6
        boosts.append(f"Structure {structure['mss'] if structure['mss'] != 'NONE' else 'Bearish BOS'}")
    if fib["in_bull_ote"] or (structure["order_blocks"]["bullish"] and zones["active_zone"] == "DISCOUNT"):
        bull_pts += 5
        boosts.append("Discount / OTE / Bullish OB Confluence")
    if fib["in_bear_ote"] or (structure["order_blocks"]["bearish"] and zones["active_zone"] == "PREMIUM"):
        bear_pts += 5
        boosts.append("Premium / OTE / Bearish OB Confluence")
    if structure["fvg"]["bullish"]:
        bull_pts += 3
    if structure["fvg"]["bearish"]:
        bear_pts += 3

    if divs["rsi_divergence"] == "BULLISH_RSI_DIVERGENCE":
        bull_pts += 5
        warnings.append("Bullish RSI Divergence (caution on SELL)")
    elif divs["rsi_divergence"] == "BEARISH_RSI_DIVERGENCE":
        bear_pts += 5
        warnings.append("Bearish RSI Divergence (caution on BUY)")

    if vwap_suite.get("available"):
        if vwap_suite.get("reclaim"):
            bull_pts += 4
            boosts.append("Session VWAP Reclaim")
        elif vwap_suite.get("rejection"):
            bear_pts += 4
            boosts.append("Session VWAP Rejection")

    cvd_info = order_flow.get("cvd_and_delta") or {}
    if cvd_info.get("available"):
        bp = float(cvd_info.get("buying_pressure_pct") or 50.0)
        if bp >= 58.0:
            bull_pts += 4
        elif bp <= 42.0:
            bear_pts += 4
        if cvd_info.get("delta_divergence") == "BEARISH_CVD_DIVERGENCE":
            warnings.append("Bearish CVD Divergence (aggressor buying weakening)")
            bear_pts += 4
        elif cvd_info.get("delta_divergence") == "BULLISH_CVD_DIVERGENCE":
            warnings.append("Bullish CVD Divergence (absorption beneath low)")
            bull_pts += 4

    if traps["whipsaw"]:
        warnings.append("Whipsaw around fast EMA — tighten confirmation")
    if correlations.get("available") and correlations.get("correlation_breakdown"):
        warnings.append(f"Intermarket Correlation Breakdown vs {correlations.get('peer_symbol')}")

    net_bias = "BULLISH" if bull_pts >= bear_pts + 5 else ("BEARISH" if bear_pts >= bull_pts + 5 else "NEUTRAL")

    # Compact summary strings cleanly consumable by existing UI `ai_factors` & Copilot without changing UI layout
    poc_str = f"POC {vp['poc']} ({vp['val']}..{vp['vah']})" if vp.get("available") else "Vol Profile N/A"
    flow_str = (
        f"CVD {cvd_info['cvd']:+.2f} | BuyPress {cvd_info['buying_pressure_pct']}%"
        if cvd_info.get("available")
        else "Order Flow N/A (feed lacks taker flow)"
    )
    summary_factors = [
        f"Structure: {structure['external_bias']} (BOS {structure['bos']} | MSS {structure['mss']} | Zone {zones['active_zone']})",
        f"Patterns: {', '.join(traps_pkg['chart_patterns'][:2])} | Fakeout Risk: {beh['fake_breakout_probability']}%",
        f"Theories: Wyckoff {theories['wyckoff_phase']} | Elliott {theories['elliott_wave']} | AMD {theories['power_of_three_amd']}",
        f"Liquidity/VWAP: BSL {structure['liquidity']['bsl']} / SSL {structure['liquidity']['ssl']} | {poc_str}",
        f"Flow/Session: {theories_pkg['sessions']['active_session']} | {flow_str}",
    ]

    return {
        "available": True,
        "symbol": symbol,
        "timeframe": timeframe,
        "indicators": {
            "sma20": round(sma_20[-1], prec),
            "ema_fast": round(ema_f[-1], prec),
            "ema_slow": round(ema_s[-1], prec),
            "rsi": round(rsi_arr[-1], 2),
            "adx": round(adx, 2),
            "atr": round(atr, prec),
            "bollinger": bb,
            "stochastic": stoch,
            "quant_pulse": {"dir": qptp_res.direction, "er": qptp_res.efficiency_ratio, "pinpoint": qptp_res.pinpoint_signal},
        },
        "patterns_and_traps": traps_pkg,
        "market_structure": structure,
        "professional_levels": levels,
        "volume_profile": vp,
        "order_flow": order_flow,
        "vwap_analysis": vwap_suite,
        "sessions": theories_pkg["sessions"],
        "correlations": correlations,
        "market_behaviour": beh,
        "theories": theories,
        "derivatives": derivatives,
        "confluence": {
            "bias": net_bias,
            "bull_points": bull_pts,
            "bear_points": bear_pts,
            "boosts": boosts,
            "warnings": warnings,
            "summary_factors": summary_factors,
        },
    }
