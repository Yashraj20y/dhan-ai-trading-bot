"""Proprietary Yash Trend Pulse (YTP) indicator engine.

Designed specifically for:
1. Filtering out sideways / choppy ranges via Efficiency Ratio + Volatility Pulse.
2. Catching fast 3-bar (3-minute) directional trend ignitions cleanly.
3. Giving pinpoint pullback/ignition entries right near the adaptive pulse line
   with a wick-safe structural SL cushion and high-probability TP1 target.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Sequence

if TYPE_CHECKING:
    from dhan_bot.scanner import Candle


@dataclass(slots=True)
class QuantPulseResult:
    direction: Literal[1, -1, 0]  # 1=Uptrend, -1=Downtrend, 0=Sideways
    last_marker_dir: Literal[1, -1, 0]  # Direction of latest YASH chart arrow
    pinpoint_signal: Literal["BUY", "SELL", "NONE"]
    pulse_line: float
    efficiency_ratio: float
    confidence_boost: int
    reason: str
    chart_pulse: list[dict[str, float | int]]
    chart_markers: list[dict[str, object]]
    major_reversal: bool = False


def compute_quant_pulse(
    candles: Sequence[Candle],
    prec: int = 2,
    er_period: int = 10,
    atr_period: int = 14,
) -> QuantPulseResult:
    """Compute proprietary Yash Trend Pulse (YTP) series and current pinpoint signal."""
    n = len(candles)
    if n < max(er_period + 5, atr_period + 5):
        last = candles[-1] if candles else Candle(ts=0, open=0.0, high=0.0, low=0.0, close=0.0, volume=0.0)
        return QuantPulseResult(
            direction=0,
            last_marker_dir=0,
            pinpoint_signal="NONE",
            pulse_line=round(last.close, prec),
            efficiency_ratio=0.0,
            confidence_boost=0,
            reason="Insufficient bars for YASH Pulse",
            chart_pulse=[],
            chart_markers=[],
        )

    # True range & rolling ATR
    tr = [0.0] * n
    tr[0] = max(candles[0].high - candles[0].low, 1e-9)
    for i in range(1, n):
        c = candles[i]
        pc = candles[i - 1].close
        tr[i] = max(c.high - c.low, abs(c.high - pc), abs(c.low - pc), 1e-9)

    atr = [0.0] * n
    atr[atr_period - 1] = sum(tr[:atr_period]) / atr_period
    for i in range(atr_period, n):
        atr[i] = (atr[i - 1] * (atr_period - 1) + tr[i]) / atr_period

    # Efficiency Ratio (ER) + Adaptive Pulse Baseline + Macro EMA21 + Ratcheted Trend State
    er_arr = [0.0] * n
    adapt_arr = [candles[0].close] * n
    macro_arr = [candles[0].close] * n
    pulse_arr = [candles[0].close] * n
    dir_arr: list[int] = [0] * n
    markers: list[dict[str, object]] = []
    k_macro = 2.0 / 22.0

    start = max(er_period, atr_period)
    for i in range(1, start):
        macro_arr[i] = k_macro * candles[i].close + (1.0 - k_macro) * macro_arr[i - 1]
    for i in range(start, n):
        macro_arr[i] = k_macro * candles[i].close + (1.0 - k_macro) * macro_arr[i - 1]
        net_move = candles[i].close - candles[i - er_period].close
        path_sum = sum(abs(candles[k].close - candles[k - 1].close) for k in range(i - er_period + 1, i + 1))
        er = min(1.0, abs(net_move) / path_sum) if path_sum > 1e-9 else 0.0
        er_arr[i] = er

        # Adaptive EMA speed scales with Efficiency Ratio so 3-bar breakouts respond quickly
        alpha = 0.14 + 0.42 * (er ** 1.35)
        adapt_arr[i] = alpha * candles[i].close + (1.0 - alpha) * adapt_arr[i - 1]

        cur_atr = max(atr[i], candles[i].close * 0.0005)
        band = cur_atr * 1.45
        upper_band = adapt_arr[i] + band
        lower_band = adapt_arr[i] - band

        prev_dir = dir_arr[i - 1]
        prev_pulse = pulse_arr[i - 1]

        # 2-bar & 3-bar fast directional pulse (catches 2-5 candle moves early!)
        c2 = candles[i].close - candles[i - 2].close if i >= 2 else net_move
        c3 = candles[i].close - candles[i - 3].close if i >= 3 else net_move
        bar_rng = max(candles[i].high - candles[i].low, 1e-9)
        bull_close = (candles[i].close > candles[i].open or (candles[i].close >= candles[i].open and candles[i].close > candles[i - 1].close)) and (
            (candles[i].close - candles[i].low) / bar_rng >= 0.45 or er >= 0.45
        )
        bear_close = (candles[i].close < candles[i].open or (candles[i].close <= candles[i].open and candles[i].close < candles[i - 1].close)) and (
            (candles[i].high - candles[i].close) / bar_rng >= 0.45 or er >= 0.45
        )

        # Sideways / weak micro-move chop guard: require strong Kaufman ER & healthy volatility
        avg_atr_20 = sum(atr[max(start, i - 19) : i + 1]) / max(1, i - max(start, i - 19) + 1)
        vol_pulse = cur_atr / max(avg_atr_20, 1e-9)
        is_chop = er < 0.28 or vol_pulse < 0.65 or (vol_pulse < 0.80 and abs(c3) < cur_atr * 0.80)

        if prev_dir == 1:
            p_val = max(prev_pulse, lower_band)
            if is_chop:
                new_dir = 0
                p_val = adapt_arr[i]
            elif candles[i].close < p_val and c3 < 0:
                new_dir = -1
                p_val = upper_band
            else:
                new_dir = 1
        elif prev_dir == -1:
            p_val = min(prev_pulse, upper_band)
            if is_chop:
                new_dir = 0
                p_val = adapt_arr[i]
            elif candles[i].close > p_val and c3 > 0:
                new_dir = 1
                p_val = lower_band
            else:
                new_dir = -1
        else:
            macro_bull = candles[i].close > macro_arr[i] or er >= 0.48
            macro_bear = candles[i].close < macro_arr[i] or er >= 0.48
            if not is_chop and macro_bull and (c3 > cur_atr * 0.45 or (er >= 0.45 and c3 > 0)) and bull_close and candles[i].close > adapt_arr[i]:
                new_dir = 1
                p_val = lower_band
            elif not is_chop and macro_bear and (c3 < -cur_atr * 0.45 or (er >= 0.45 and c3 < 0)) and bear_close and candles[i].close < adapt_arr[i]:
                new_dir = -1
                p_val = upper_band
            else:
                new_dir = 0
                p_val = adapt_arr[i]

        max_band_dev = min(cur_atr * 2.2, candles[i].close * 0.0025)
        p_val = max(candles[i].close - max_band_dev, min(candles[i].close + max_band_dev, p_val))
        dir_arr[i] = new_dir
        pulse_arr[i] = p_val

        # Record Pinpoint Entry Markers ONLY on closed candles (i < n - 1) over full history so arrows never shift or disappear!
        if i < n - 1:
            near_pulse = (
                candles[i].low <= adapt_arr[i] + cur_atr * 0.35 and candles[i].close > adapt_arr[i]
            ) if new_dir == 1 else (
                candles[i].high >= adapt_arr[i] - cur_atr * 0.35 and candles[i].close < adapt_arr[i]
            )
            is_major_flip = abs(c3) >= cur_atr * 0.65 and er >= 0.38
            need_bull_flip = not markers or markers[-1]["shape"] != "arrowUp"
            need_bear_flip = not markers or markers[-1]["shape"] != "arrowDown"
            if new_dir == 1 and er >= 0.36 and c3 > cur_atr * 0.50 and candles[i].close > macro_arr[i] and candles[i].close > adapt_arr[i] and (
                (prev_dir != 1 and bull_close and candles[i].close > candles[i - 1].high)
                or (prev_dir == 1 and near_pulse and bull_close and candles[i].close > candles[i - 1].high)
            ):
                if not markers or (i - int(markers[-1]["_idx"])) >= 5 or (is_major_flip and markers[-1]["shape"] == "arrowDown"):
                    markers.append(
                        {
                            "_idx": i,
                            "time": candles[i].ts,
                            "position": "belowBar",
                            "color": "#16c784",
                            "shape": "arrowUp",
                            "text": "YASH BUY",
                        }
                    )
            elif new_dir == -1 and candles[i].close < macro_arr[i] and (
                (er >= 0.28 and c3 < -cur_atr * 0.90 and need_bear_flip and bear_close and candles[i].close < candles[i - 1].low)
                or (er >= 0.34 and ((prev_dir != -1 and bear_close and candles[i].close < candles[i - 1].low) or (prev_dir == -1 and near_pulse and bear_close)))
            ):
                if not markers or (i - int(markers[-1]["_idx"])) >= 5 or (is_major_flip and markers[-1]["shape"] == "arrowUp"):
                    markers.append(
                        {
                            "_idx": i,
                            "time": candles[i].ts,
                            "position": "aboveBar",
                            "color": "#ea3943",
                            "shape": "arrowDown",
                            "text": "YASH SELL",
                        }
                    )

    cur_dir = dir_arr[-1]
    cur_er = er_arr[-1]
    cur_pulse = pulse_arr[-1]
    cur_atr = max(atr[-1], candles[-1].close * 0.0005)
    c_last = candles[-1]
    rng_last = max(c_last.high - c_last.low, 1e-9)
    c3_now = c_last.close - candles[-4].close if n >= 4 else 0.0

    pinpoint: Literal["BUY", "SELL", "NONE"] = "NONE"
    boost = 0
    reason = f"YASH Sideways Filter (ER {cur_er:.2f})"

    if cur_dir == 1 and cur_er >= 0.34 and c3_now > cur_atr * 0.45:
        near_zone = c_last.low <= adapt_arr[-1] + cur_atr * 0.55 or dir_arr[-2] != 1 or dir_arr[-3] != 1
        strong_close = (c_last.close - c_last.low) / rng_last >= 0.52
        if near_zone and strong_close:
            pinpoint = "BUY"
            boost = 6 if cur_er >= 0.45 else 4
            reason = f"YASH Pinpoint Uptrend (ER {cur_er:.2f}, 3-bar +{c3_now:.{prec}f})"
        else:
            reason = f"YASH Uptrend Active (ER {cur_er:.2f})"
    elif cur_dir == -1 and cur_er >= 0.34 and c3_now < -cur_atr * 0.45:
        near_zone = c_last.high >= adapt_arr[-1] - cur_atr * 0.55 or dir_arr[-2] != -1 or dir_arr[-3] != -1
        strong_close = (c_last.high - c_last.close) / rng_last >= 0.52
        if near_zone and strong_close:
            pinpoint = "SELL"
            boost = 6 if cur_er >= 0.38 else 4
            reason = f"YASH Pinpoint Downtrend (ER {cur_er:.2f}, 3-bar {c3_now:.{prec}f})"
        else:
            reason = f"YASH Downtrend Active (ER {cur_er:.2f})"

    chart_pulse = [
        {"t": candles[i].ts, "v": round(pulse_arr[i], prec), "d": dir_arr[i]}
        for i in range(max(0, n - 250), n)
    ]
    clean_markers = [{k: v for k, v in m.items() if k != "_idx"} for m in markers[-24:]]

    last_m_dir: Literal[1, -1, 0] = 0
    if clean_markers:
        last_m_dir = 1 if clean_markers[-1]["text"] == "YASH BUY" else -1

    c2_now = c_last.close - candles[-3].close if n >= 3 else c3_now
    major_rev = (cur_dir != 0 and ((abs(c3_now) >= cur_atr * 0.65 and cur_er >= 0.36) or (abs(c2_now) >= cur_atr * 0.65 and cur_er >= 0.34)))
    return QuantPulseResult(
        direction=1 if cur_dir == 1 else (-1 if cur_dir == -1 else 0),
        last_marker_dir=last_m_dir,
        pinpoint_signal=pinpoint,
        major_reversal=major_rev,
        pulse_line=round(cur_pulse, prec),
        efficiency_ratio=round(cur_er, 2),
        confidence_boost=boost,
        reason=reason,
        chart_pulse=chart_pulse,
        chart_markers=clean_markers,
    )
