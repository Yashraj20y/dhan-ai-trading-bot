"""Deeepr AI style crypto/multi-asset verdict engine, natural-language Copilot, and Strategy Builder."""

import re
from typing import Any, Literal, Sequence

from dhan_bot.market_intelligence import (
    analyze_market_intelligence,
    compute_bollinger_bands,
    compute_sma,
    compute_stochastic,
)
from dhan_bot.protections import compute_pro_metrics
from dhan_bot.scanner import (
    Candle,
    ScanSignal,
    compute_adx,
    compute_atr,
    compute_ema,
    compute_macd,
    compute_rsi,
    compute_vwap,
    detect_fake_pullback_reversal,
    has_lower_rejection,
    has_upper_rejection,
    price_precision,
)
from dhan_bot.trade_memory import TradeMemoryEngine

_SCAN_TRIGGER_PHRASES = (
    "scan market",
    "market scan",
    "scan now",
    "स्कैन मार्केट",
    "मार्केट स्कैन",
    "स्कैन करो",
)


def is_scan_command(text: str) -> bool:
    """Return True when the user's prompt or voice input explicitly commands a market scan."""
    low = (text or "").strip().lower()
    return any(p in low for p in _SCAN_TRIGGER_PHRASES)


def build_deeepr_verdict(
    sig: ScanSignal,
    memory: TradeMemoryEngine | None = None,
    intel: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate structured Deeepr AI conviction thesis, volatility check, and Risk:Reward breakdown."""
    prec = price_precision(sig.symbol, sig.dhan_segment, sig.price)
    atr_pct = round((sig.atr / sig.price) * 100.0, 3) if sig.price > 0 else 0.0
    vol_regime = "High Volatility" if atr_pct >= 0.65 else ("Moderate Volatility" if atr_pct >= 0.2 else "Low Volatility")
    risk_dist = abs(sig.entry_price - sig.stop_loss) if (sig.entry_price and sig.stop_loss) else sig.atr
    t1_rr = round(abs((sig.target_1 or 0.0) - (sig.entry_price or 0.0)) / risk_dist, 2) if (sig.target_1 and risk_dist > 0) else 0.0
    t3_rr = round(abs((sig.target_3 or 0.0) - (sig.entry_price or 0.0)) / risk_dist, 2) if (sig.target_3 and risk_dist > 0) else 0.0

    sym_lessons = [l for l in (memory.state.lessons if memory else []) if l.symbol == sig.symbol.upper()][:3]
    sym_rules = [r for r in (memory.state.rules if memory else []) if r.symbol == sig.symbol.upper() and r.enabled]

    if sig.action == "BUY":
        thesis_hi = (
            f"{sig.symbol} ({sig.timeframe}) में बुलिश ट्रेंड सक्रिय है: कीमत EMA{sig.ema_fast}/{sig.ema_slow} और "
            f"VWAP ({round(sig.vwap, prec)}) से तालमेल में है (ADX {sig.adx}, RSI {sig.rsi})।"
        )
        thesis_en = f"Bullish alignment in {sig.symbol} ({sig.timeframe}) with ADX {sig.adx} and RSI {sig.rsi}; max TP3 R:R {t3_rr}R."
    elif sig.action == "SELL":
        thesis_hi = (
            f"{sig.symbol} ({sig.timeframe}) में बेयरिश दबाव साफ़ है: ब्रेकडाउन मोमेंटम (ADX {sig.adx}, RSI {sig.rsi}) "
            f"नीचे टारगेट {sig.target_1}–{sig.target_3} की ओर संकेत दे रहा है।"
        )
        thesis_en = f"Bearish breakdown structure in {sig.symbol} ({sig.timeframe}) with ADX {sig.adx} and RSI {sig.rsi}; R:R up to {t3_rr}R."
    else:
        thesis_hi = (
            f"{sig.symbol} ({sig.timeframe}) अभी कन्फ़र्मेशन का इंतज़ार कर रहा है — {sig.reason}। बिना पूरे सिग्नल के एंट्री सुरक्षित नहीं है।"
        )
        thesis_en = f"Standby on {sig.symbol} ({sig.timeframe}): {sig.reason}."

    return {
        "symbol": sig.symbol,
        "timeframe": sig.timeframe,
        "action": sig.action,
        "conviction": sig.confidence,
        "market_regime": sig.market_regime,
        "volatility_regime": vol_regime,
        "atr_pct": atr_pct,
        "rr_t1": t1_rr,
        "rr_t3": t3_rr,
        "setup_count": sig.hist_trades,
        "wins": sig.hist_wins,
        "losses": sig.hist_losses,
        "tp1_hits": sig.hist_tp1_hits,
        "tp2_hits": sig.hist_tp2_hits,
        "tp3_hits": sig.hist_tp3_hits,
        "win_rate": sig.hist_win_rate,
        "support": sig.support_level,
        "resistance": sig.resistance_level,
        "active_memory_guards": [r.title for r in sym_rules],
        "recent_sl_notes": [l.diagnosis_hi for l in sym_lessons if l.outcome != "WIN"][:2],
        "thesis_hi": thesis_hi,
        "thesis_en": thesis_en,
        "intelligence": intel or {},
    }


def _resolve_symbol_from_query(query: str, signals: Sequence[ScanSignal]) -> str | None:
    q = query.upper()
    aliases = {
        "GOLD": "XAUUSD",
        "XAU": "XAUUSD",
        "BITCOIN": "BTC-USD",
        "BTC": "BTC-USD",
        "ETHEREUM": "ETH-USD",
        "ETH": "ETH-USD",
        "SOLANA": "SOL-USD",
        "SOL": "SOL-USD",
        "EUR": "EURUSD",
        "GBP": "GBPUSD",
        "JPY": "USDJPY",
        "NIFTY": "NIFTY50",
        "BANKNIFTY": "BANKNIFTY",
        "RELIANCE": "RELIANCE",
    }
    for s in signals:
        if s.symbol.upper() in q:
            return s.symbol
    for word, target in aliases.items():
        if word in q:
            return target
    return signals[0].symbol if signals else None


def answer_copilot_query(
    question: str,
    signals: Sequence[ScanSignal],
    memory: TradeMemoryEngine,
    selected_symbol: str | None = None,
) -> dict[str, Any]:
    """Answer live-data trading questions cleanly in Deeepr AI Copilot style."""
    q = (question or "").strip()
    if is_scan_command(q):
        return {
            "trigger_scan": True,
            "symbol": selected_symbol,
            "reply": "ऑन-डिमांड मार्केट स्कैन शुरू किया जा रहा है — अभी ताज़ा सिग्नल्स और Deeepr AI विश्लेषण लोड हो रहा है।",
            "bullets": ["Live candles fetched fresh", "Trade memory self-correction rules applied"],
        }

    if not signals:
        return {
            "trigger_scan": False,
            "symbol": selected_symbol,
            "reply": "अभी कोई लाइव स्कैन सिग्नल लोड नहीं है क्योंकि On-Demand मोड चालू है। पहले 'Scan Market' दबाएँ या बोलें, फिर मैं हर पेयर का पूरा Deeepr AI विश्लेषण बताऊँगी।",
            "bullets": [
                f"Active Memory Rules: {sum(1 for r in memory.state.rules if r.enabled)}",
                f"SL Losses Learned: {memory.state.total_sl_losses} | Wins: {memory.state.total_wins}",
            ],
        }

    sym = _resolve_symbol_from_query(q, signals) or selected_symbol or signals[0].symbol
    sig = next((s for s in signals if s.symbol.upper() == sym.upper()), signals[0])
    verdict = build_deeepr_verdict(sig, memory)

    q_low = q.lower()
    intel = verdict.get("intelligence") or {}
    if not intel and len(sig.chart_candles) >= 35:
        chart_bars = [
            Candle(
                ts=int(c["t"]),
                open=float(c["o"]),
                high=float(c["h"]),
                low=float(c["l"]),
                close=float(c["c"]),
                volume=0.0,
            )
            for c in sig.chart_candles[-120:]
        ]
        if chart_bars:
            intel = analyze_market_intelligence(sig.symbol, sig.timeframe, chart_bars, base_reason=sig.reason, dhan_segment=sig.dhan_segment)

    if any(k in q_low for k in ("sl", "loss", "mistake", "memory", "गलती", "मेमोरी", "स्टॉप", "क्यों")):
        losses = [l for l in memory.state.lessons if l.outcome != "WIN"][:3]
        rules = [r for r in memory.state.rules if r.enabled]
        if losses:
            reply = f"मेमोरी रिपोर्ट ({sig.symbol}): कुल {memory.state.total_sl_losses} SL लॉस विश्लेषित, {len(rules)} ऑटो-करेक्शन नियम सक्रिय। पिछला मुख्य कारण: {losses[0].diagnosis_hi}"
        else:
            reply = f"अभी तक कोई SL लॉस दर्ज नहीं हुआ है — {sig.symbol} पर सभी {memory.state.total_wins} ट्रेड साफ रिकॉर्ड में हैं।"
        bullets = [f"Guard: {r.title} (बचाव: {r.avoided_count} बार)" for r in rules[:4]] or [verdict["thesis_hi"]]
        return {"trigger_scan": False, "symbol": sig.symbol, "reply": reply, "verdict": verdict, "bullets": bullets}

    if intel.get("available") and any(
        k in q_low for k in ("wyckoff", "elliott", "order block", "fvg", "ote", "poc", "vah", "val", "volume profile", "order flow", "cvd", "session", "correlat", "fake", "pattern", "pdh", "pdl", "liquidity", "oi", "funding", "option", "gex")
    ):
        ms = intel["market_structure"]
        th = intel["theories"]
        beh = intel["market_behaviour"]
        vp = intel["volume_profile"]
        of = intel["order_flow"]
        lvl = intel["professional_levels"]
        vp_txt = f"POC {vp['poc']} (VAL {vp['val']}–VAH {vp['vah']})" if vp.get("available") else vp.get("reason", "Unavailable")
        cvd_i = of.get("cvd_and_delta") or {}
        of_txt = f"CVD {cvd_i['cvd']} | BuyPress {cvd_i['buying_pressure_pct']}%" if cvd_i.get("available") else cvd_i.get("reason", "Unavailable")
        reply = (
            f"Pro Intelligence ({sig.symbol} {sig.timeframe}): Structure {ms['external_bias']} "
            f"(BOS {ms['bos']}, MSS {ms['mss']}, Zone {ms['zones']['active_zone']}), "
            f"Wyckoff {th['wyckoff_phase']}, Elliott {th['elliott_wave']}, "
            f"Fakeout Risk {beh['fake_breakout_probability']}%, Session {intel['sessions']['active_session']}."
        )
        bullets = [
            f"Liquidity & OTE: BSL {ms['liquidity']['bsl']} | SSL {ms['liquidity']['ssl']} | Bull OTE {ms['fibonacci']['in_bull_ote']} | Bear OTE {ms['fibonacci']['in_bear_ote']}",
            f"Levels: PDH {lvl.get('pdh')} | PDL {lvl.get('pdl')} | Daily Open {lvl.get('daily_open')}",
            f"Volume Profile: {vp_txt}",
            f"Order Flow: {of_txt}",
        ]
        return {"trigger_scan": False, "symbol": sig.symbol, "reply": reply, "verdict": verdict, "bullets": bullets, "intelligence": intel}

    reply = (
        f"Deeepr AI विश्लेषण — {sig.symbol} ({sig.timeframe}): अभी सिग्नल {sig.action} "
        f"(Score {sig.confidence}% | {sig.market_regime}) है, LTP {sig.price}। {verdict['thesis_hi']}"
    )
    bullets = [
        f"Indicators: RSI {sig.rsi} | ADX {sig.adx} | EMA {sig.ema_fast}/{sig.ema_slow} | VWAP {sig.vwap}",
        f"Zones: Support {sig.support_level} | Resistance {sig.resistance_level} | Volatility {verdict['volatility_regime']} ({verdict['atr_pct']}%)",
        (
            f"Plan: Entry {sig.entry_price} | SL {sig.stop_loss} | T1 {sig.target_1} → T3 {sig.target_3} ({verdict['rr_t3']}R)"
            if sig.action != "WAIT"
            else f"Standby Reason: {sig.reason}"
        ),
    ]
    if verdict["active_memory_guards"]:
        bullets.append("Memory Guards Active: " + ", ".join(verdict["active_memory_guards"]))
    return {"trigger_scan": False, "symbol": sig.symbol, "reply": reply, "verdict": verdict, "bullets": bullets}


def compile_and_backtest_strategy(
    rule_text: str,
    symbol: str,
    timeframe: str,
    candles: Sequence[Candle],
) -> dict[str, Any]:
    """Parse plain-English trading rules (Deeepr Strategy Builder) and backtest on live bars."""
    if len(candles) < 40:
        raise ValueError(f"Need at least 40 candles to backtest {symbol}, got {len(candles)}.")

    txt = (rule_text or "").strip().lower()
    m_ema = re.search(r"ema\s*\(?\s*(\d+)\s*[/,> ]+\s*(\d+)\s*\)?", txt)
    ema_fast_p = max(3, min(30, int(m_ema.group(1)))) if m_ema else 9
    ema_slow_p = max(ema_fast_p + 2, min(100, int(m_ema.group(2)))) if m_ema else 21

    m_rsi_buy = re.search(r"rsi\s*(?:<|below|under|<=)\s*(\d+(?:\.\d+)?)", txt)
    rsi_buy_max = float(m_rsi_buy.group(1)) if m_rsi_buy else 68.0
    m_rsi_sell = re.search(r"rsi\s*(?:>|above|over|>=)\s*(\d+(?:\.\d+)?)", txt)
    rsi_sell_min = float(m_rsi_sell.group(1)) if m_rsi_sell else 32.0

    m_adx = re.search(r"adx\s*(?:>|>=|above)\s*(\d+(?:\.\d+)?)", txt)
    adx_min = float(m_adx.group(1)) if m_adx else 18.0

    m_sl = re.search(r"sl\s*(\d+(?:\.\d+)?)\s*x?\s*atr", txt)
    sl_mult = max(0.5, min(5.0, float(m_sl.group(1)))) if m_sl else 1.5
    m_tp = re.search(r"tp\s*(\d+(?:\.\d+)?)\s*x?\s*atr", txt)
    tp_mult = max(0.8, min(8.0, float(m_tp.group(1)))) if m_tp else 2.5

    allow_buy = ("sell only" not in txt) and ("short only" not in txt)
    allow_sell = ("buy only" not in txt) and ("long only" not in txt)
    use_macd = "macd" in txt
    use_vwap = "vwap" in txt

    closes = [c.close for c in candles]
    ema_f = compute_ema(closes, ema_fast_p)
    ema_s = compute_ema(closes, ema_slow_p)
    ema_50 = compute_ema(closes, min(len(closes), 50))
    rsi_arr = compute_rsi(closes, 14)

    trades: list[dict[str, Any]] = []
    pos: dict[str, Any] | None = None
    equity = 100.0
    peak_eq = 100.0
    max_dd = 0.0
    wins = 0
    gross_win = 0.0
    gross_loss = 0.0

    start_idx = max(ema_slow_p + 10, 35)
    for i in range(start_idx, len(candles)):
        bar = candles[i]
        if pos is not None:
            hit_exit: tuple[float, str] | None = None
            if pos["side"] == "BUY":
                if bar.low <= pos["sl"]:
                    hit_exit = (pos["sl"], "BE" if pos["sl"] >= pos["entry"] else "SL")
                elif bar.high >= pos["tp"]:
                    hit_exit = (pos["tp"], "TP")
                elif bar.high >= pos["entry"] + pos["atr"] * 0.95 and pos["sl"] < pos["entry"]:
                    pos["sl"] = pos["entry"]
            else:
                if bar.high >= pos["sl"]:
                    hit_exit = (pos["sl"], "BE" if pos["sl"] <= pos["entry"] else "SL")
                elif bar.low <= pos["tp"]:
                    hit_exit = (pos["tp"], "TP")
                elif bar.low <= pos["entry"] - pos["atr"] * 0.95 and pos["sl"] > pos["entry"]:
                    pos["sl"] = pos["entry"]

            if hit_exit is not None:
                exit_px, res_tag = hit_exit
                ret_pct = ((exit_px - pos["entry"]) / pos["entry"] * 100.0) * (1.0 if pos["side"] == "BUY" else -1.0)
                equity *= 1.0 + (ret_pct / 100.0)
                peak_eq = max(peak_eq, equity)
                max_dd = max(max_dd, (peak_eq - equity) / peak_eq * 100.0)
                if ret_pct >= 0:
                    wins += 1
                    gross_win += ret_pct
                else:
                    gross_loss += abs(ret_pct)
                trades.append({
                    "side": pos["side"],
                    "entry": round(pos["entry"], 4),
                    "exit": round(exit_px, 4),
                    "result": res_tag,
                    "return_pct": round(ret_pct, 3),
                })
                pos = None
                continue

        window = candles[: i + 1]
        atr = max(compute_atr(window, 14), bar.close * 0.001)
        adx = compute_adx(window[-40:], 14)
        _, _, mh = compute_macd(closes[: i + 1], 12, 26, 9) if i >= 35 else (0.0, 0.0, 0.0)
        vwap = compute_vwap(window[-25:])
        rsi = rsi_arr[i]
        if adx < adx_min:
            continue

        bull_ok = (
            allow_buy
            and ema_f[i] > ema_s[i]
            and bar.close > ema_f[i]
            and bar.close > bar.open
            and (bar.close > ema_50[i] or adx >= 24.0)
            and 40.0 <= rsi <= rsi_buy_max
            and mh > 0
            and (not use_vwap or bar.close >= vwap)
        )
        bear_ok = (
            allow_sell
            and ema_f[i] < ema_s[i]
            and bar.close < ema_f[i]
            and bar.close < bar.open
            and (bar.close < ema_50[i] or adx >= 24.0)
            and rsi_sell_min <= rsi <= 60.0
            and mh < 0
            and (not use_vwap or bar.close <= vwap)
        )
        if bull_ok:
            pos = {"side": "BUY", "entry": bar.close, "atr": atr, "sl": bar.close - atr * sl_mult, "tp": bar.close + atr * tp_mult}
        elif bear_ok:
            pos = {"side": "SELL", "entry": bar.close, "atr": atr, "sl": bar.close + atr * sl_mult, "tp": bar.close - atr * tp_mult}

    total = len(trades)
    win_rate = round((wins / total) * 100.0, 1) if total else 0.0
    net_ret = round(equity - 100.0, 2)
    pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else (round(gross_win, 2) if gross_win > 0 else 0.0)
    pro = compute_pro_metrics([t["return_pct"] for t in trades], starting_balance=100.0, days_period=30)
    return {
        "symbol": symbol.upper(),
        "timeframe": timeframe,
        "parsed_rules": {
            "ema_fast": ema_fast_p,
            "ema_slow": ema_slow_p,
            "rsi_buy_max": rsi_buy_max,
            "rsi_sell_min": rsi_sell_min,
            "adx_min": adx_min,
            "sl_atr": sl_mult,
            "tp_atr": tp_mult,
            "macd_filter": use_macd,
            "vwap_filter": use_vwap,
        },
        "total_trades": total,
        "wins": wins,
        "win_rate_pct": win_rate,
        "profit_factor": pf,
        "net_return_pct": net_ret,
        "max_drawdown_pct": round(max_dd, 2),
        "sharpe": pro["sharpe"],
        "sortino": pro["sortino"],
        "calmar": pro["calmar"],
        "expectancy": pro["expectancy"],
        "expectancy_ratio": pro["expectancy_ratio"],
        "recent_trades": trades[-8:][::-1],
    }


def calibrate_custom_levels(
    action: str,
    entry: float,
    candles: Sequence[Candle],
    atr: float,
    prec: int,
    timeframe: str,
    sl_mult: float = 1.5,
    tp_mult: float = 2.5,
) -> tuple[float, float, float, float]:
    """Compute wick-safe structural SL and volatility-realistic TP1/TP2/TP3 targets."""
    sw_win = candles[-20:] if len(candles) >= 20 else candles
    sw_lo = min(c.low for c in sw_win)
    sw_hi = max(c.high for c in sw_win)
    if timeframe == "1m":
        min_px_floor = entry * (0.0020 if entry >= 10000 else (0.0016 if 2000 <= entry < 10000 else 0.0010))
        base_floor = max(atr * max(3.00, sl_mult), min_px_floor)
        struct_dist = ((entry - sw_lo) if action == "BUY" else (sw_hi - entry)) + atr * 0.85
        eff_risk = max(min(max(struct_dist, base_floor), max(atr * 4.60, min_px_floor * 1.45)), min_px_floor)
        tp_unit = eff_risk
        tp_ratios = (0.65, 1.25, 2.0)
    else:
        min_px_floor = entry * (0.0020 if entry >= 10000 else 0.0016)
        base_floor = max(atr * max(2.80, sl_mult), min_px_floor)
        struct_dist = ((entry - sw_lo) if action == "BUY" else (sw_hi - entry)) + atr * 0.85
        eff_risk = max(min(max(struct_dist, base_floor), max(atr * 4.40, min_px_floor * 1.45)), min_px_floor)
        tp_unit = eff_risk
        tp_ratios = (0.65, 1.25, 2.0)
    sign = 1 if action == "BUY" else -1
    sl_px = round(entry - sign * eff_risk, prec)
    tp1_px = round(entry + sign * tp_unit * tp_ratios[0], prec)
    tp2_px = round(entry + sign * tp_unit * tp_ratios[1], prec)
    tp3_px = round(entry + sign * tp_unit * tp_ratios[2], prec)
    return sl_px, tp1_px, tp2_px, tp3_px


def apply_custom_strategy_signal(
    rule_text: str,
    base_sig: ScanSignal,
    candles: Sequence[Candle],
    htf_bias: str | None = None,
    intel: dict[str, Any] | None = None,
) -> ScanSignal:
    """Evaluate a user-defined strategy + integrated Professional Market Intelligence on live closed bars."""
    if not rule_text.strip() or len(candles) < 35:
        return base_sig

    if intel is None:
        intel = analyze_market_intelligence(
            base_sig.symbol,
            base_sig.timeframe,
            candles,
            base_reason=base_sig.reason,
            dhan_segment=base_sig.dhan_segment,
        )

    def _enrich(sig_obj: ScanSignal) -> ScanSignal:
        updates: dict[str, Any] = {}
        needs_pass_cal = "YASH Custom Strategy" not in (sig_obj.reason or "")
        if sig_obj.action in ("BUY", "SELL") and needs_pass_cal:
            updates["reason"] = f"YASH Custom Strategy {sig_obj.action} ({sig_obj.reason})"
        if sig_obj.action in ("BUY", "SELL") and sig_obj.entry_price is not None and needs_pass_cal:
            is_gold = sig_obj.dhan_segment == "COMMODITY" or any(k in sig_obj.symbol.upper() for k in ("XAU", "GC=F"))
            atr_pct_floor = 0.00045 if (base_sig.timeframe == "1m" and is_gold) else (0.0003 if base_sig.timeframe == "1m" else 0.0007)
            c_atr = max(compute_atr(candles, 14), sig_obj.price * atr_pct_floor)
            c_prec = price_precision(sig_obj.symbol, sig_obj.dhan_segment, sig_obj.price)
            c_entry = round(sig_obj.price, c_prec)
            c_sl, c_tp1, c_tp2, c_tp3 = calibrate_custom_levels(
                sig_obj.action, c_entry, candles, c_atr, c_prec, base_sig.timeframe
            )
            updates.update({"entry_price": c_entry, "stop_loss": c_sl, "target_1": c_tp1, "target_2": c_tp2, "target_3": c_tp3})
        if intel and intel.get("available"):
            extra = list((intel.get("confluence") or {}).get("summary_factors") or [])
            merged = list(sig_obj.ai_factors or [])
            for f in extra:
                if f not in merged:
                    merged.append(f)
            updates["ai_factors"] = merged[:14]
        return sig_obj.model_copy(update=updates) if updates else sig_obj

    try:
        from .private_strategy import apply_private_strategy  # type: ignore[import-not-found]
        return _enrich(apply_private_strategy(rule_text, base_sig, candles, htf_bias))
    except ImportError:
        pass

    low = rule_text.lower()
    ema_nums = re.findall(r"ema\s*\(?\s*(\d+)\s*,\s*(\d+)", low)
    ema_fast_p = int(ema_nums[0][0]) if ema_nums else 9
    ema_slow_p = int(ema_nums[0][1]) if ema_nums else 21
    rsi_buy_m = re.search(r"rsi\s*<\s*(\d+)", low)
    rsi_sell_m = re.search(r"rsi\s*>\s*(\d+)", low)
    adx_m = re.search(r"adx\s*>\s*(\d+)", low)
    sl_m = re.search(r"sl\s*([\d.]+)", low)
    tp_m = re.search(r"tp\s*([\d.]+)", low)

    rsi_buy_max = float(rsi_buy_m.group(1)) if rsi_buy_m else 70.0
    rsi_sell_min = float(rsi_sell_m.group(1)) if rsi_sell_m else 30.0
    adx_min = float(adx_m.group(1)) if adx_m else 14.0
    sl_mult = max(0.5, float(sl_m.group(1))) if sl_m else 1.5
    tp_mult = max(1.0, float(tp_m.group(1))) if tp_m else 2.5
    use_macd = "macd" in low
    use_vwap = "vwap" in low or "market" in low
    use_sma = "sma" in low
    use_bb = "bollinger" in low or "bb" in low
    use_stoch = "stoch" in low
    req_wyckoff = "wyckoff" in low
    req_smc = any(k in low for k in ("order block", "fvg", "ote", "liquidity", "smart money", "smc"))
    req_flow = any(k in low for k in ("order flow", "cvd"))
    allow_buy = "only sell" not in low and "sell only" not in low
    allow_sell = "only buy" not in low and "buy only" not in low

    closes = [c.close for c in candles]
    ema_f_series = compute_ema(closes, ema_fast_p)
    ema_f = ema_f_series[-1]
    ema_s = compute_ema(closes, ema_slow_p)[-1]
    ema_macro = compute_ema(closes, min(len(closes), 50))[-1]
    rsi = compute_rsi(closes, 14)[-1]
    atr = max(compute_atr(candles, 14), base_sig.price * (0.0003 if base_sig.timeframe == "1m" else 0.0008))
    adx = compute_adx(candles[-40:], 14)
    _, _, mh = compute_macd(closes, 12, 26, 9)
    vwap = compute_vwap(candles[-25:])
    price = closes[-1]
    prec = price_precision(base_sig.symbol, base_sig.dhan_segment, price)
    last_c = candles[-1]
    prev_c = candles[-2] if len(candles) >= 2 else candles[-1]
    sup_px = min(c.low for c in candles[-30:])
    res_px = max(c.high for c in candles[-30:])
    imp_mult = 0.35 if base_sig.timeframe == "1m" else 0.45
    fast_bull_impulse = (
        last_c.close > last_c.open
        and (last_c.close - last_c.open) >= atr * imp_mult
        and last_c.close > prev_c.high
        and (last_c.low - sup_px) <= atr * 1.5
    )
    fast_bear_impulse = (
        last_c.close < last_c.open
        and (last_c.open - last_c.close) >= atr * imp_mult
        and last_c.close < prev_c.low
        and (res_px - last_c.high) <= atr * 1.5
    )
    move_ok = abs(last_c.close - last_c.open) >= atr * (0.12 if base_sig.timeframe == "1m" else 0.15) or abs(last_c.close - prev_c.close) >= atr * 0.22
    ema_gap_ok = abs(ema_f - ema_s) >= atr * (0.14 if base_sig.timeframe == "1m" else 0.12)
    ema_f_slope_up = len(ema_f_series) < 2 or ema_f > ema_f_series[-2]
    ema_f_slope_dn = len(ema_f_series) < 2 or ema_f < ema_f_series[-2]
    bull_confirmed = (
        fast_bull_impulse
        or (
            move_ok
            and ema_gap_ok
            and (
                (last_c.close > last_c.open and (prev_c.close >= prev_c.open or last_c.close > prev_c.high))
                or (adx >= 20.0 and last_c.close >= last_c.open and ema_f > ema_s and last_c.close > ema_s)
            )
        )
    )
    bear_confirmed = (
        fast_bear_impulse
        or (
            move_ok
            and ema_gap_ok
            and (
                (last_c.close < last_c.open and (prev_c.close <= prev_c.open or last_c.close < prev_c.low))
                or (adx >= 20.0 and last_c.close <= last_c.open and ema_f < ema_s and last_c.close < ema_s)
            )
        )
    )
    last_m_dir = (
        1 if (base_sig.chart_markers and base_sig.chart_markers[-1].get("text") == "YASH BUY")
        else (-1 if (base_sig.chart_markers and base_sig.chart_markers[-1].get("text") == "YASH SELL") else 0)
    )
    stale_m_ok = (last_m_dir == 1 and last_c.close >= last_c.open and price >= ema_f) or (last_m_dir == -1 and last_c.close <= last_c.open and price <= ema_f)
    yash_eff_dir = base_sig.qptp_dir if base_sig.qptp_dir != 0 else (last_m_dir if stale_m_ok else 0)
    eff_rsi_buy_max = max(rsi_buy_max, 72.0) if (adx >= 24.0 and yash_eff_dir == 1) else rsi_buy_max
    ema_tol = atr * 0.15 if adx >= 18.0 else 0.0
    eff_adx_min = min(adx_min, 15.5) if (abs(ema_f - ema_s) >= atr * 0.16) else max(adx_min, 15.0)

    htf_allow_buy = htf_bias != "BEARISH" or (adx >= 28.0 and yash_eff_dir == 1 and price > ema_macro)
    htf_allow_sell = htf_bias != "BULLISH" or (adx >= 28.0 and yash_eff_dir == -1 and price < ema_macro)

    inv_hammer_top = has_upper_rejection(last_c, atr) or (has_upper_rejection(prev_c, atr) and last_c.close < prev_c.high and not fast_bull_impulse)
    bull_hammer_bottom = has_lower_rejection(last_c, atr) or (has_lower_rejection(prev_c, atr) and last_c.close > prev_c.low and not fast_bear_impulse)

    recent_red = any(c.close < c.open for c in candles[-4:-1])
    recent_green = any(c.close > c.open for c in candles[-4:-1])
    buy_room_ok = (res_px - price) >= atr * 0.85 or price >= res_px
    sell_room_ok = (price - sup_px) >= atr * 0.85 or price <= sup_px
    major_uptrend_pullback = (ema_f > ema_s and price > ema_macro) or (htf_bias == "BULLISH" and price > ema_s)
    major_downtrend_bounce = (ema_f < ema_s and price < ema_macro) or (htf_bias == "BEARISH" and price < ema_s)
    hammer_bull_reversal = (
        allow_buy
        and yash_eff_dir != -1
        and adx >= max(adx_min, 15.5)
        and rsi <= max(rsi_buy_max, 72.0)
        and buy_room_ok
        and (not major_downtrend_bounce or yash_eff_dir == 1)
        and last_c.close > last_c.open
        and (not has_upper_rejection(last_c, atr))
        and (base_sig.timeframe != "1m" or rsi <= 64.0 or (adx >= 35.0 and yash_eff_dir == 1))
        and (
            (has_lower_rejection(prev_c, atr) and last_c.close > prev_c.close and (yash_eff_dir == 1 or base_sig.volume_ratio >= 0.90))
            or (has_lower_rejection(last_c, atr) and yash_eff_dir == 1 and base_sig.volume_ratio >= 0.85 and (recent_red or (last_c.low - sup_px) <= atr * 1.8))
        )
    )
    hammer_bear_reversal = (
        allow_sell
        and yash_eff_dir != 1
        and adx >= max(adx_min, 15.5)
        and rsi >= min(rsi_sell_min, 28.0)
        and sell_room_ok
        and (not major_uptrend_pullback or yash_eff_dir == -1)
        and last_c.close < last_c.open
        and (not has_lower_rejection(last_c, atr))
        and (base_sig.timeframe != "1m" or rsi >= 36.0 or (adx >= 35.0 and yash_eff_dir == -1))
        and (
            (has_upper_rejection(prev_c, atr) and last_c.close < prev_c.close and (yash_eff_dir == -1 or base_sig.volume_ratio >= 0.90))
            or (has_upper_rejection(last_c, atr) and yash_eff_dir == -1 and base_sig.volume_ratio >= 0.85 and (recent_green or (res_px - last_c.high) <= atr * 1.8))
        )
    )

    ema_crosses = sum(
        1 for i in range(-9, 0)
        if (closes[i] > ema_f_series[i]) != (closes[i - 1] > ema_f_series[i - 1])
    ) if len(closes) >= 12 else 0
    is_sideways_chop = (
        (adx < 11.0 and yash_eff_dir == 0)
        or (ema_crosses >= 4 and adx < 23.0 and yash_eff_dir == 0)
        or (abs(ema_f - ema_s) < atr * 0.12 and adx < 18.0 and yash_eff_dir == 0)
    )

    intel_avail = bool(intel and intel.get("available"))
    ms_i = (intel or {}).get("market_structure") or {}
    th_i = (intel or {}).get("theories") or {}
    pt_i = (intel or {}).get("patterns_and_traps") or {}
    beh_i = (intel or {}).get("market_behaviour") or {}
    of_i = (intel or {}).get("order_flow") or {}
    vw_i = (intel or {}).get("vwap_analysis") or {}
    traps_m = pt_i.get("traps_and_breakouts") or {}
    cvd_m = of_i.get("cvd_and_delta") or {}
    zone_m = (ms_i.get("zones") or {}).get("active_zone")
    fake_prob = float(beh_i.get("fake_breakout_probability", 0) or 0)

    res_prev = max(c.high for c in candles[-30:-1]) if len(candles) >= 2 else res_px
    sup_prev = min(c.low for c in candles[-30:-1]) if len(candles) >= 2 else sup_px
    trend_buy_room_ok = (res_prev - price) >= atr * 0.45 or (
        price > res_prev + atr * 0.05 and last_c.close > last_c.open and base_sig.volume_ratio >= 1.15 and price <= res_prev + atr * 1.15
    )
    trend_sell_room_ok = (price - sup_prev) >= atr * 0.45 or (
        price < sup_prev - atr * 0.05 and last_c.close < last_c.open and base_sig.volume_ratio >= 1.15 and price >= sup_prev - atr * 1.15
    )
    not_chasing_bull = base_sig.timeframe != "1m" or (price - ema_f) <= atr * 1.15
    not_chasing_bear = base_sig.timeframe != "1m" or (ema_f - price) <= atr * 1.15
    max_trend_rsi_buy = eff_rsi_buy_max if (base_sig.timeframe != "1m" or (adx >= 35.0 and yash_eff_dir == 1 and base_sig.volume_ratio >= 1.50)) else min(eff_rsi_buy_max, 64.0)
    min_trend_rsi_sell = rsi_sell_min if (base_sig.timeframe != "1m" or (adx >= 35.0 and yash_eff_dir == -1 and base_sig.volume_ratio >= 1.50)) else max(rsi_sell_min, 36.0)

    intel_buy_ok = (not intel_avail) or (
        not (cvd_m.get("available") and cvd_m.get("buying_pressure_pct", 50.0) < 42.0)
        and not (fake_prob >= 65.0 and not fast_bull_impulse)
        and not (zone_m == "PREMIUM" and rsi > 62.0 and not (fast_bull_impulse and base_sig.volume_ratio >= 1.35))
        and not (zone_m == "PREMIUM" and th_i.get("wyckoff_phase") == "DISTRIBUTION" and (traps_m.get("bull_trap") or rsi > 65.0) and not fast_bull_impulse)
    )
    intel_sell_ok = (not intel_avail) or (
        not (cvd_m.get("available") and cvd_m.get("selling_pressure_pct", 50.0) < 42.0)
        and not (fake_prob >= 65.0 and not fast_bear_impulse)
        and not (zone_m == "DISCOUNT" and rsi < 38.0 and not (fast_bear_impulse and base_sig.volume_ratio >= 1.35))
        and not (zone_m == "DISCOUNT" and th_i.get("wyckoff_phase") == "ACCUMULATION" and (traps_m.get("bear_trap") or rsi < 35.0) and not fast_bear_impulse)
    )

    vol_ok = base_sig.volume_ratio == 0.0 or base_sig.volume_ratio >= 0.85
    bull_ok = (not is_sideways_chop) and (hammer_bull_reversal or (
        allow_buy
        and htf_allow_buy
        and vol_ok
        and not inv_hammer_top
        and (adx >= eff_adx_min or (yash_eff_dir == 1 and adx >= max(adx_min, 15.0)))
        and ema_f > ema_s
        and ema_f_slope_up
        and (price > ema_macro or (adx >= 22.0 and yash_eff_dir == 1))
        and price > (ema_f - ema_tol)
        and 40.0 <= rsi <= max_trend_rsi_buy
        and (not use_macd or mh > 0)
        and (not use_vwap or price >= vwap)
        and bull_confirmed
        and trend_buy_room_ok
        and not_chasing_bull
        and intel_buy_ok
    ))
    bear_ok = (not is_sideways_chop) and (hammer_bear_reversal or (
        allow_sell
        and htf_allow_sell
        and vol_ok
        and not bull_hammer_bottom
        and (adx >= eff_adx_min or (yash_eff_dir == -1 and adx >= max(adx_min, 15.0)))
        and ema_f < ema_s
        and ema_f_slope_dn
        and (price < ema_macro or (yash_eff_dir == -1 and adx >= 22.0))
        and price < (ema_f + ema_tol)
        and min_trend_rsi_sell <= rsi <= 60.0
        and (not use_macd or mh < 0)
        and (not use_vwap or price <= vwap)
        and bear_confirmed
        and trend_sell_room_ok
        and not_chasing_bear
        and intel_sell_ok
    ))

    fake_pb = detect_fake_pullback_reversal(candles, atr, ema_f, adx, ema_s=ema_s)
    if (
        fake_pb is not None
        and not is_sideways_chop
        and adx >= 19.0
        and (base_sig.volume_ratio == 0.0 or base_sig.volume_ratio >= 1.05)
        and (base_sig.timeframe != "1m" or abs(price - ema_f) <= atr * 2.1)
    ):
        fp_act, fp_reason = fake_pb
        if (fp_act == "SELL" and allow_sell and not bull_hammer_bottom) or (fp_act == "BUY" and allow_buy and not inv_hammer_top):
            micro_buf = 10 ** -prec
            fp_entry = round(price + (micro_buf if fp_act == "SELL" else -micro_buf), prec)
            fp_sl, fp_tp1, fp_tp2, fp_tp3 = calibrate_custom_levels(
                fp_act, fp_entry, candles, atr, prec, base_sig.timeframe, sl_mult, tp_mult
            )
            fp_conf = min(95, max(89, int(87 + min(max(adx - 14.0, 0.0), 8.0))))
            fp_mk = {"ts": last_c.ts, "price": round(last_c.high if fp_act == "SELL" else last_c.low, prec), "text": f"YASH {fp_act}", "side": fp_act}
            fp_markers = list(base_sig.chart_markers or []) + [fp_mk]
            return _enrich(base_sig.model_copy(
                update={
                    "action": fp_act,
                    "confidence": fp_conf,
                    "entry_price": fp_entry,
                    "stop_loss": fp_sl,
                    "target_1": fp_tp1,
                    "target_2": fp_tp2,
                    "target_3": fp_tp3,
                    "chart_markers": fp_markers[-8:],
                    "reason": f"YASH Custom Strategy {fp_act} ({fp_reason})",
                }
            ))

    is_fakeout_rev = any(tag in base_sig.reason for tag in ("Fake Breakout", "Bull Trap", "Bear Trap", "Shooting Star", "Engulfing"))
    indecision_fakeout = "Indecision" in base_sig.reason
    major_fakeout_ok = (
        max(last_c.high - last_c.low, prev_c.high - prev_c.low) >= atr * 1.45
        and abs(last_c.close - last_c.open) >= atr * 0.45
        and adx >= 19.5
        and (base_sig.volume_ratio == 0.0 or base_sig.volume_ratio >= 1.25)
    )
    fakeout_buy_ok = (
        base_sig.action == "BUY"
        and allow_buy
        and htf_allow_buy
        and major_fakeout_ok
        and not inv_hammer_top
        and not (
            major_downtrend_bounce
            and yash_eff_dir != 1
            and (
                indecision_fakeout
                or (last_c.close <= ema_f and last_c.close <= prev_c.high and not has_lower_rejection(last_c, atr))
            )
        )
    )
    fakeout_sell_ok = (
        base_sig.action == "SELL"
        and allow_sell
        and htf_allow_sell
        and major_fakeout_ok
        and not bull_hammer_bottom
        and not (
            major_uptrend_pullback
            and yash_eff_dir != -1
            and (
                indecision_fakeout
                or (last_c.close >= ema_f and last_c.close >= prev_c.low and not has_upper_rejection(last_c, atr))
            )
        )
    )
    if base_sig.action in ("BUY", "SELL") and not is_sideways_chop and is_fakeout_rev:
        if fakeout_buy_ok or fakeout_sell_ok:
            return _enrich(base_sig)

    if base_sig.action in ("BUY", "SELL") and not is_sideways_chop and major_fakeout_ok and (
        "Resistance Rejection" in base_sig.reason or "Support Bounce" in base_sig.reason or "Liquidity Sweep" in base_sig.reason
    ):
        if base_sig.action == "BUY" and allow_buy and htf_allow_buy and not inv_hammer_top and (not major_downtrend_bounce or yash_eff_dir == 1) and not_chasing_bull and intel_buy_ok:
            return _enrich(base_sig)
        if base_sig.action == "SELL" and allow_sell and htf_allow_sell and not bull_hammer_bottom and (not major_uptrend_pullback or yash_eff_dir == -1) and not_chasing_bear and intel_sell_ok:
            return _enrich(base_sig)

    sma_20 = compute_sma(closes, 20)[-1] if use_sma else price
    bb_i = compute_bollinger_bands(closes, 20, 2.0) if use_bb else {}
    stoch_i = compute_stochastic(candles, 14, 3) if use_stoch else {}

    def _dynamic_score(side_dir: int) -> int:
        score = 72
        if adx >= 22.0:
            score += 6
        elif adx >= 18.0:
            score += 3
        if yash_eff_dir == side_dir:
            score += 5
        if base_sig.volume_ratio >= 1.2:
            score += 5
        elif base_sig.volume_ratio >= 0.85:
            score += 2
        if (side_dir == 1 and price > ema_macro) or (side_dir == -1 and price < ema_macro):
            score += 4
        if (side_dir == 1 and htf_bias == "BULLISH") or (side_dir == -1 and htf_bias == "BEARISH"):
            score += 3
        if (side_dir == 1 and (fast_bull_impulse or hammer_bull_reversal)) or (side_dir == -1 and (fast_bear_impulse or hammer_bear_reversal)):
            score += 5
        if intel_avail:
            traps_m = pt_i.get("traps_and_breakouts") or {}
            divs_m = pt_i.get("divergences_and_false_signals") or {}
            zones_m = ms_i.get("zones") or {}
            fib_m = ms_i.get("fibonacci") or {}
            if side_dir == 1:
                if th_i.get("wyckoff_spring") or traps_m.get("bear_trap"):
                    score += 6
                if ms_i.get("mss") == "BULLISH_MSS" or ms_i.get("bos") == "BULLISH":
                    score += 3
                if fib_m.get("in_bull_ote") or (ms_i.get("order_blocks", {}).get("bullish") and zones_m.get("active_zone") == "DISCOUNT"):
                    score += 3
                if vw_i.get("available") and vw_i.get("reclaim"):
                    score += 2
                if traps_m.get("bull_trap") or beh_i.get("fake_breakout_probability", 0) >= 75:
                    score -= 12
                if divs_m.get("rsi_divergence") == "BEARISH_RSI_DIVERGENCE" and divs_m.get("bb_false_breakout"):
                    score -= 10
                cvd_m = of_i.get("cvd_and_delta") or {}
                if cvd_m.get("available"):
                    if cvd_m.get("buying_pressure_pct", 50.0) >= 58.0:
                        score += 2
                    elif cvd_m.get("delta_divergence") == "BEARISH_CVD_DIVERGENCE" and traps_m.get("whipsaw"):
                        score -= 8
            else:
                if th_i.get("wyckoff_utad") or traps_m.get("bull_trap"):
                    score += 6
                if ms_i.get("mss") == "BEARISH_MSS" or ms_i.get("bos") == "BEARISH":
                    score += 3
                if fib_m.get("in_bear_ote") or (ms_i.get("order_blocks", {}).get("bearish") and zones_m.get("active_zone") == "PREMIUM"):
                    score += 3
                if vw_i.get("available") and vw_i.get("rejection"):
                    score += 2
                if traps_m.get("bear_trap") or beh_i.get("fake_breakout_probability", 0) >= 75:
                    score -= 12
                if divs_m.get("rsi_divergence") == "BULLISH_RSI_DIVERGENCE" and divs_m.get("bb_false_breakout"):
                    score -= 10
                cvd_m = of_i.get("cvd_and_delta") or {}
                if cvd_m.get("available"):
                    if cvd_m.get("selling_pressure_pct", 50.0) >= 58.0:
                        score += 2
                    elif cvd_m.get("delta_divergence") == "BULLISH_CVD_DIVERGENCE" and traps_m.get("whipsaw"):
                        score -= 8
        return max(40, min(97, score))

    # Optional explicit indicator/concept gates ONLY when explicitly demanded in custom rule text
    extra_bull_ok = (
        (not use_sma or price >= sma_20)
        and (not use_bb or (bb_i and price >= bb_i["middle"] and not (price > bb_i["upper"] and last_c.close < last_c.open)))
        and (not use_stoch or (stoch_i and stoch_i["k"] >= stoch_i["d"] and stoch_i["k"] < 85.0))
        and (not req_wyckoff or not intel_avail or th_i.get("wyckoff_phase") in ("ACCUMULATION", "ACCUMULATION_SPRING", "MARKUP", "REACCUMULATION_OR_RANGE"))
        and (not req_smc or not intel_avail or ms_i.get("bos") == "BULLISH" or ms_i.get("mss") == "BULLISH_MSS" or bool(ms_i.get("order_blocks", {}).get("bullish")) or ms_i.get("fibonacci", {}).get("in_bull_ote"))
        and (not req_flow or not intel_avail or not of_i.get("cvd_and_delta", {}).get("available") or of_i["cvd_and_delta"].get("buying_pressure_pct", 50.0) >= 48.0)
    )
    extra_bear_ok = (
        (not use_sma or price <= sma_20)
        and (not use_bb or (bb_i and price <= bb_i["middle"] and not (price < bb_i["lower"] and last_c.close > last_c.open)))
        and (not use_stoch or (stoch_i and stoch_i["k"] <= stoch_i["d"] and stoch_i["k"] > 15.0))
        and (not req_wyckoff or not intel_avail or th_i.get("wyckoff_phase") in ("DISTRIBUTION", "DISTRIBUTION_UTAD", "MARKDOWN", "REACCUMULATION_OR_RANGE"))
        and (not req_smc or not intel_avail or ms_i.get("bos") == "BEARISH" or ms_i.get("mss") == "BEARISH_MSS" or bool(ms_i.get("order_blocks", {}).get("bearish")) or ms_i.get("fibonacci", {}).get("in_bear_ote"))
        and (not req_flow or not intel_avail or not of_i.get("cvd_and_delta", {}).get("available") or of_i["cvd_and_delta"].get("selling_pressure_pct", 50.0) >= 48.0)
    )
    wyckoff_bull_rev = (
        intel_avail
        and allow_buy
        and htf_allow_buy
        and adx >= 16.0
        and last_c.close > last_c.open
        and not inv_hammer_top
        and trend_buy_room_ok
        and not_chasing_bull
        and intel_buy_ok
        and price >= (ema_f - atr * 0.85)
        and bool(th_i.get("wyckoff_spring"))
        and (yash_eff_dir == 1 or (not major_downtrend_bounce and base_sig.volume_ratio >= 1.15))
    )
    wyckoff_bear_rev = (
        intel_avail
        and allow_sell
        and htf_allow_sell
        and last_c.close < last_c.open
        and not bull_hammer_bottom
        and trend_sell_room_ok
        and not_chasing_bear
        and intel_sell_ok
        and price <= (ema_f + atr * 0.85)
        and bool(th_i.get("wyckoff_utad"))
        and (yash_eff_dir == -1 or (not major_uptrend_pullback and base_sig.volume_ratio >= 1.15))
    )

    micro_buf = 10 ** -prec
    if (bull_ok or wyckoff_bull_rev) and extra_bull_ok and yash_eff_dir != -1:
        ai_score = _dynamic_score(1)
        if ai_score >= 74:
            entry = round(price - micro_buf, prec)
            sl_px, tp1_px, tp2_px, tp3_px = calibrate_custom_levels(
                "BUY", entry, candles, atr, prec, base_sig.timeframe, sl_mult, tp_mult
            )
            markers = list(base_sig.chart_markers or []) + [{"ts": last_c.ts, "price": round(last_c.low, prec), "text": "YASH BUY", "side": "BUY"}]
            pro_tag = f" | {(intel or {}).get('confluence', {}).get('boosts', ['Pro Confluence'])[0]}" if (intel_avail and (intel or {}).get("confluence", {}).get("boosts")) else ""
            return _enrich(base_sig.model_copy(
                update={
                    "action": "BUY",
                    "confidence": ai_score,
                    "entry_price": entry,
                    "stop_loss": sl_px,
                    "target_1": tp1_px,
                    "target_2": tp2_px,
                    "target_3": tp3_px,
                    "chart_markers": markers[-8:],
                    "reason": f"YASH Custom Strategy BUY ({rule_text.strip()[:48]}{pro_tag})",
                }
            ))
    if (bear_ok or wyckoff_bear_rev) and extra_bear_ok and yash_eff_dir != 1:
        ai_score = _dynamic_score(-1)
        if ai_score >= 74:
            entry = round(price + micro_buf, prec)
            sl_px, tp1_px, tp2_px, tp3_px = calibrate_custom_levels(
                "SELL", entry, candles, atr, prec, base_sig.timeframe, sl_mult, tp_mult
            )
            markers = list(base_sig.chart_markers or []) + [{"ts": last_c.ts, "price": round(last_c.high, prec), "text": "YASH SELL", "side": "SELL"}]
            pro_tag = f" | {(intel or {}).get('confluence', {}).get('boosts', ['Pro Confluence'])[0]}" if (intel_avail and (intel or {}).get("confluence", {}).get("boosts")) else ""
            return _enrich(base_sig.model_copy(
                update={
                    "action": "SELL",
                    "confidence": ai_score,
                    "entry_price": entry,
                    "stop_loss": sl_px,
                    "target_1": tp1_px,
                    "target_2": tp2_px,
                    "target_3": tp3_px,
                    "chart_markers": markers[-8:],
                    "reason": f"YASH Custom Strategy SELL ({rule_text.strip()[:48]}{pro_tag})",
                }
            ))
    if not is_sideways_chop and "Sideways" not in (base_sig.reason or "") and base_sig.confidence >= 84 and vol_ok and adx >= eff_adx_min:
        if base_sig.action == "BUY" and allow_buy and htf_allow_buy and ema_f > ema_s and ema_f_slope_up and not inv_hammer_top and (not major_downtrend_bounce or yash_eff_dir == 1) and trend_buy_room_ok and not_chasing_bull and intel_buy_ok and extra_bull_ok:
            return _enrich(base_sig)
        if base_sig.action == "SELL" and allow_sell and htf_allow_sell and ema_f < ema_s and ema_f_slope_dn and not bull_hammer_bottom and (not major_uptrend_pullback or yash_eff_dir == -1) and trend_sell_room_ok and not_chasing_bear and intel_sell_ok and extra_bear_ok:
            return _enrich(base_sig)
    return _enrich(base_sig.model_copy(
        update={
            "action": "WAIT",
            "confidence": 45,
            "entry_price": None,
            "stop_loss": None,
            "target_1": None,
            "target_2": None,
            "target_3": None,
            "reason": f"YASH Custom Strategy WAIT (ADX {adx:.1f}, RSI {rsi:.1f})",
        }
    ))


def _yash_v2_custom_indicator(
    candles: list[Candle],
    ema_f: float,
    ema_s: float,
    ema_macro: float,
    vwap: float,
    mh: float,
    adx: float,
    smc: dict[str, Any],
    flow: dict[str, Any],
) -> dict[str, Any]:
    """Custom multi-factor institutional indicator for Yash Strategy V2 (Efficiency Ratio + Volume Pressure + SMC)."""
    closes = [c.close for c in candles[-20:]]
    net_move = abs(closes[-1] - closes[0]) if len(closes) >= 2 else 0.0
    total_path = sum(abs(closes[i] - closes[i - 1]) for i in range(1, len(closes))) or 1e-9
    efficiency_ratio = net_move / total_path

    vols = [max(0.0, c.volume) for c in candles[-15:-1]]
    avg_vol = (sum(vols) / len(vols)) if vols else 0.0
    cur_vol = max(0.0, candles[-1].volume)
    vol_pressure = (cur_vol / avg_vol) if avg_vol > 0 else 1.0

    bull_pillars = sum([
        1 if ema_f > ema_s and closes[-1] > ema_macro else 0,
        1 if closes[-1] > vwap and mh > 0 else 0,
        1 if adx >= 16.0 and efficiency_ratio >= 0.25 else 0,
        1 if vol_pressure >= 0.85 or flow.get("cvd_bias") == "BULL" else 0,
        1 if (smc.get("in_bull_ob") or smc.get("in_bull_fvg") or smc.get("bull_sweep")) else 0,
    ])
    bear_pillars = sum([
        1 if ema_f < ema_s and closes[-1] < ema_macro else 0,
        1 if closes[-1] < vwap and mh < 0 else 0,
        1 if adx >= 16.0 and efficiency_ratio >= 0.25 else 0,
        1 if vol_pressure >= 0.85 or flow.get("cvd_bias") == "BEAR" else 0,
        1 if (smc.get("in_bear_ob") or smc.get("in_bear_fvg") or smc.get("bear_sweep")) else 0,
    ])
    return {
        "er": round(efficiency_ratio, 2),
        "vol_pressure": round(vol_pressure, 2),
        "bull_pillars": bull_pillars,
        "bear_pillars": bear_pillars,
    }


def apply_yash_v2_strategy_signal(
    rule_text: str,
    base_sig: ScanSignal,
    candles: list[Candle],
    htf_bias: int | None = None,
    intel: dict[str, Any] | None = None,
) -> ScanSignal:
    """Isolated Yash Strategy V2 subsystem: pinpoint trend projection, auto Entry/SL/TP1-3, pullback immunity."""
    if len(candles) < 35:
        return base_sig

    low = (rule_text or "").lower()
    ema_nums = re.findall(r"ema\s*\(?\s*(\d+)\s*,\s*(\d+)", low)
    ema_fast_p = int(ema_nums[0][0]) if ema_nums else 9
    ema_slow_p = int(ema_nums[0][1]) if ema_nums else 21
    adx_m = re.search(r"adx\s*>\s*(\d+)", low)
    sl_m = re.search(r"sl\s*([\d.]+)", low)
    tp_m = re.search(r"tp\s*([\d.]+)", low)
    adx_min = float(adx_m.group(1)) if adx_m else 16.0
    sl_mult = max(1.2, float(sl_m.group(1))) if sl_m else 2.15
    tp_mult = max(2.0, float(tp_m.group(1))) if tp_m else 3.0
    allow_buy = "only sell" not in low and "sell only" not in low
    allow_sell = "only buy" not in low and "buy only" not in low

    closes = [c.close for c in candles]
    ema_f = compute_ema(closes, ema_fast_p)[-1]
    ema_s_series = compute_ema(closes, ema_slow_p)
    ema_s = ema_s_series[-1]
    ema_s_prev = ema_s_series[-4] if len(ema_s_series) >= 4 else ema_s_series[0]
    ema_macro = compute_ema(closes, min(len(closes), 50))[-1]
    rsi = compute_rsi(closes, 14)[-1]
    atr = max(compute_atr(candles, 14), base_sig.price * (0.00035 if base_sig.timeframe == "1m" else 0.0009))
    adx = compute_adx(candles[-40:], 14)
    _, _, mh = compute_macd(closes, 12, 26, 9)
    vwap = compute_vwap(candles[-25:])
    price = closes[-1]
    prec = price_precision(base_sig.symbol, base_sig.dhan_segment, price)
    last_c = candles[-1]
    prev_c = candles[-2] if len(candles) >= 2 else last_c

    # Structural swing high/low & trend slope
    swing_high_45 = max(c.high for c in candles[-45:])
    swing_low_45 = min(c.low for c in candles[-45:])
    recent_low_12 = min(c.low for c in candles[-20:])
    recent_high_12 = max(c.high for c in candles[-20:])
    ema_slope_up = ema_s > ema_s_prev
    ema_slope_dn = ema_s < ema_s_prev
    ema_spread_ok = abs(ema_f - ema_s) >= atr * 0.015

    # Custom indicators integration (Market Structure, Order Block, FVG, Liquidity Sweep, Order Flow CVD)
    intel_data = intel
    if intel_data is None:
        try:
            from .market_intelligence import analyze_market_intelligence
            intel_data = analyze_market_intelligence(candles, price, atr)
        except Exception:
            intel_data = None
    smc = (intel_data or {}).get("smc") or {}
    flow = (intel_data or {}).get("order_flow") or {}
    bull_confluence = bool(smc.get("in_bull_ob") or smc.get("in_bull_fvg") or smc.get("bull_sweep") or flow.get("cvd_bias") == "BULL")
    bear_confluence = bool(smc.get("in_bear_ob") or smc.get("in_bear_fvg") or smc.get("bear_sweep") or flow.get("cvd_bias") == "BEAR")
    opposing_bear_wall = bool(smc.get("in_bear_ob") and flow.get("cvd_bias") == "BEAR")
    opposing_bull_wall = bool(smc.get("in_bull_ob") and flow.get("cvd_bias") == "BULL")
    v2_ind = _yash_v2_custom_indicator(candles, ema_f, ema_s, ema_macro, vwap, mh, adx, smc, flow)
    is_crypto = base_sig.dhan_segment == "CRYPTO" or "USDT" in (base_sig.symbol or "").upper() or "-USD" in (base_sig.symbol or "").upper()
    v2_er_ok = v2_ind["er"] >= (0.28 if is_crypto else 0.25)
    bar_rng = max(1e-9, last_c.high - last_c.low)
    crypto_bull_body = (not is_crypto) or (
        ((last_c.close - last_c.open) >= atr * 0.14 or last_c.close > prev_c.close)
        and (last_c.close - last_c.low) / bar_rng >= 0.50
        and v2_ind["vol_pressure"] >= 0.80
    )
    crypto_bear_body = (not is_crypto) or (
        ((last_c.open - last_c.close) >= atr * 0.14 or last_c.close < prev_c.close)
        and (last_c.high - last_c.close) / bar_rng >= 0.50
        and v2_ind["vol_pressure"] >= 0.80
    )
    v2_bull_gate = (v2_ind["bull_pillars"] >= 4) or (v2_ind["bull_pillars"] >= 3 and adx >= 19.0 and v2_ind["er"] >= 0.27)
    v2_bear_gate = (v2_ind["bear_pillars"] >= 4) or (v2_ind["bear_pillars"] >= 3 and adx >= 19.0 and v2_ind["er"] >= 0.27)

    # Primary trend alignment (prevents flipping on minor pullbacks)
    primary_bull_trend = ema_f > ema_s and (price > ema_macro or ema_s >= ema_macro) and adx >= 14.0
    primary_bear_trend = ema_f < ema_s and (price < ema_macro or ema_s <= ema_macro) and adx >= 14.0
    minor_pullback_in_bull = primary_bull_trend and last_c.close < last_c.open and last_c.close >= (ema_s - atr * 0.45)
    minor_pullback_in_bear = primary_bear_trend and last_c.close > last_c.open and last_c.close <= (ema_s + atr * 0.45)

    # Pinpoint trend-following entry conditions (direct & responsive)
    bull_momentum = (
        (last_c.close > last_c.open and last_c.close > ema_f)
        or (last_c.close >= prev_c.close and price > ema_s and mh > 0)
    )
    bear_momentum = (
        (last_c.close < last_c.open and last_c.close < ema_f)
        or (last_c.close <= prev_c.close and price < ema_s and mh < 0)
    )

    # High-probability TP3 entry filter (avoid exhaustion chasing, require trend room)
    not_overextended_bull = (price - ema_f) <= atr * 2.2
    not_overextended_bear = (ema_f - price) <= atr * 2.2
    rsi_bull_max = 82.0 if adx >= 26.0 else 74.0
    rsi_bear_min = 18.0 if adx >= 26.0 else 26.0
    bull_setup = (
        allow_buy
        and not minor_pullback_in_bear
        and not opposing_bear_wall
        and v2_er_ok
        and v2_bull_gate
        and crypto_bull_body
        and ema_f > ema_s
        and ema_spread_ok
        and (ema_slope_up or (price > ema_macro and mh > 0))
        and price >= vwap - atr * 0.25
        and 40.0 <= rsi <= rsi_bull_max
        and not_overextended_bull
        and (adx >= 18.5 or (adx >= 16.5 and mh > 0 and v2_ind["er"] >= 0.30))
        and bull_momentum
        and (htf_bias is None or htf_bias >= 0 or adx >= 24.0)
    )
    bear_setup = (
        allow_sell
        and not minor_pullback_in_bull
        and not opposing_bull_wall
        and v2_er_ok
        and v2_bear_gate
        and crypto_bear_body
        and ema_f < ema_s
        and ema_spread_ok
        and (ema_slope_dn or (price < ema_macro and mh < 0))
        and price <= vwap + atr * 0.25
        and rsi_bear_min <= rsi <= 60.0
        and not_overextended_bear
        and (adx >= 18.5 or (adx >= 16.5 and mh < 0 and v2_ind["er"] >= 0.30))
        and bear_momentum
        and (htf_bias is None or htf_bias <= 0 or adx >= 24.0)
    )

    # Trend-strength dynamic scoring & auto Entry / SL / TP1 / TP2 / TP3 projection
    def _v2_score(side_dir: int) -> int:
        sc = 74
        if adx >= 22.0:
            sc += 7
        elif adx >= 17.0:
            sc += 4
        if (side_dir == 1 and price > vwap and mh > 0) or (side_dir == -1 and price < vwap and mh < 0):
            sc += 6
        if (side_dir == 1 and price > ema_macro) or (side_dir == -1 and price < ema_macro):
            sc += 5
        if (side_dir == 1 and ema_slope_up) or (side_dir == -1 and ema_slope_dn):
            sc += 3
        if (side_dir == 1 and bull_confluence) or (side_dir == -1 and bear_confluence):
            sc += 4
        return max(50, min(96, sc))

    def _v2_levels(side_name: str, entry_px: float) -> tuple[float, float, float, float]:
        is_fx = base_sig.dhan_segment == "FOREX" or any(
            fx in (base_sig.symbol or "").upper() for fx in ("EUR", "GBP", "JPY", "CHF", "AUD", "CAD")
        )
        min_pct_floor = entry_px * (0.0010 if is_fx else (0.0020 if is_crypto else 0.0016))
        sl_atr_min = atr * (3.0 if is_crypto else 2.8)
        sl_atr_max = atr * (4.6 if is_crypto else 4.4)
        if side_name == "BUY":
            struct_dist = max(0.0, entry_px - (recent_low_12 - atr * 0.85))
            eff_risk = max(min(struct_dist, sl_atr_max), sl_atr_min, min_pct_floor)
            sl_px = round(entry_px - eff_risk, prec)
            tp1 = round(entry_px + eff_risk * 0.65, prec)
            tp2 = round(entry_px + eff_risk * 1.25, prec)
            tp3 = round(entry_px + eff_risk * 2.0, prec)
            return sl_px, tp1, tp2, tp3
        struct_dist = max(0.0, (recent_high_12 + atr * 0.85) - entry_px)
        eff_risk = max(min(struct_dist, sl_atr_max), sl_atr_min, min_pct_floor)
        sl_px = round(entry_px + eff_risk, prec)
        tp1 = round(entry_px - eff_risk * 0.65, prec)
        tp2 = round(entry_px - eff_risk * 1.25, prec)
        tp3 = round(entry_px - eff_risk * 2.0, prec)
        return sl_px, tp1, tp2, tp3

    micro_buf = 10 ** -prec
    if bull_setup and not bear_setup:
        score = _v2_score(1)
        # Pinpoint entry: slight pullback toward EMA9 if extended, capped within 0.12*ATR of live price
        raw_entry = price - min(max(0.0, price - ema_f) * 0.2, atr * 0.12) - micro_buf
        entry = round(raw_entry, prec)
        sl_px, tp1_px, tp2_px, tp3_px = _v2_levels("BUY", entry)
        markers = list(base_sig.chart_markers or []) + [{"ts": last_c.ts, "price": round(last_c.low, prec), "text": "V2 BUY", "side": "BUY"}]
        return base_sig.model_copy(
            update={
                "action": "BUY",
                "confidence": score,
                "entry_price": entry,
                "stop_loss": sl_px,
                "target_1": tp1_px,
                "target_2": tp2_px,
                "target_3": tp3_px,
                "chart_markers": markers[-8:],
                "reason": f"Yash Strategy V2 BUY (ADX {adx:.1f}, EMA{ema_fast_p}>{ema_slow_p}, Auto-Trend R:R)",
            }
        )

    if bear_setup and not bull_setup:
        score = _v2_score(-1)
        raw_entry = price + min(max(0.0, ema_f - price) * 0.2, atr * 0.12) + micro_buf
        entry = round(raw_entry, prec)
        sl_px, tp1_px, tp2_px, tp3_px = _v2_levels("SELL", entry)
        markers = list(base_sig.chart_markers or []) + [{"ts": last_c.ts, "price": round(last_c.high, prec), "text": "V2 SELL", "side": "SELL"}]
        return base_sig.model_copy(
            update={
                "action": "SELL",
                "confidence": score,
                "entry_price": entry,
                "stop_loss": sl_px,
                "target_1": tp1_px,
                "target_2": tp2_px,
                "target_3": tp3_px,
                "chart_markers": markers[-8:],
                "reason": f"Yash Strategy V2 SELL (ADX {adx:.1f}, EMA{ema_fast_p}<{ema_slow_p}, Auto-Trend R:R)",
            }
        )

    return base_sig.model_copy(
        update={
            "action": "WAIT",
            "confidence": 48,
            "entry_price": None,
            "stop_loss": None,
            "target_1": None,
            "target_2": None,
            "target_3": None,
            "reason": f"Yash Strategy V2 WAIT (Pullback/Trend Filter: ADX {adx:.1f}, RSI {rsi:.1f})",
        }
    )
