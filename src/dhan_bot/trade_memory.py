"""Persistent trade memory, SL post-mortem diagnosis, and adaptive self-correction rules."""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from dhan_bot.scanner import ScanSignal, price_precision


class TradeSnapshot(BaseModel):
    """Market & indicator context captured when a trade opens."""

    trade_id: str
    symbol: str
    side: Literal["BUY", "SELL"]
    source: str = "paper"
    timeframe: str = "1m"
    entry_price: float
    stop_loss: float
    target_1: float = 0.0
    target_2: float = 0.0
    target_3: float = 0.0
    adx: float = 0.0
    rsi: float = 50.0
    atr: float = 0.0
    ema_fast: float = 0.0
    ema_slow: float = 0.0
    vwap: float = 0.0
    volume_ratio: float = 1.0
    candle_pattern: str = "Neutral"
    market_regime: str = "Ranging"
    htf_bias: str | None = None
    reason: str = ""
    opened_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class LearnedRule(BaseModel):
    """Adaptive self-correction rule generated from SL loss diagnostics."""

    id: str
    symbol: str
    cause: str
    title: str
    description: str
    enabled: bool = True
    sl_hits: int = 1
    wins_after: int = 0
    avoided_count: int = 0
    min_adx: float = 0.0
    atr_sl_boost: float = 0.0
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class MemoryLesson(BaseModel):
    """Recorded post-mortem lesson for a closed trade."""

    id: str
    symbol: str
    side: Literal["BUY", "SELL"]
    source: str
    timeframe: str
    entry_price: float
    exit_price: float
    pnl: float
    outcome: Literal["WIN", "LOSS_SL", "LOSS"]
    causes: list[str] = Field(default_factory=list)
    diagnosis_hi: str
    diagnosis_en: str
    correction_applied: str
    closed_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class MemoryState(BaseModel):
    """Persisted self-learning memory store."""

    total_wins: int = 0
    total_sl_losses: int = 0
    consecutive_wins: int = 0
    adaptive_adx_floor: float = 18.0
    adaptive_sl_boost: float = 0.0
    open_snapshots: dict[str, TradeSnapshot] = Field(default_factory=dict)
    rules: list[LearnedRule] = Field(default_factory=list)
    lessons: list[MemoryLesson] = Field(default_factory=list)


_CAUSE_TEMPLATES: dict[str, tuple[str, str, float, float]] = {
    "CROSS_PAIR_SPIKE": (
        "Cross-Pair Macro / News Spike Guard",
        "Widens SL (+0.25x ATR) & blocks chasing sudden macro/news spike candles across all pairs",
        0.0,
        0.25,
    ),
    "COUNTER_HTF": (
        "Block Counter-HTF Entries",
        "Blocks entries fighting higher-timeframe bias unless conviction >= 90%",
        0.0,
        0.0,
    ),
    "LOW_ADX_CHOP": (
        "Minimum ADX 22 Chop Filter",
        "Skips weak-trend setups when ADX < 22 to avoid sideways whipsaws",
        22.0,
        0.0,
    ),
    "RSI_CHASE": (
        "Prevent Overbought/Oversold Chase",
        "Blocks BUY when RSI > 66 or SELL when RSI < 34 after exhausted move",
        0.0,
        0.0,
    ),
    "COUNTER_VWAP": (
        "Enforce VWAP Institutional Alignment",
        "Requires BUY >= VWAP and SELL <= VWAP on entries",
        0.0,
        0.0,
    ),
    "EXTENDED_FROM_EMA": (
        "Prevent Overextended EMA Chase",
        "Blocks entries stretched > 1.2x ATR away from fast EMA",
        0.0,
        0.0,
    ),
    "TIGHT_SL_WICK": (
        "Widen SL Against Liquidity Wicks (+0.35x ATR)",
        "Automatically expands SL by +0.35x ATR so normal wick noise does not stop out good setups",
        0.0,
        0.35,
    ),
}


class TradeMemoryEngine:
    """Learns from Stop-Loss failures and auto-corrects future signals cleanly."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.state_file = data_dir / "learned_rules.json"
        self.journal_file = data_dir / "trade_memory.jsonl"
        self.state = self._load()

    def _load(self) -> MemoryState:
        if not self.state_file.exists():
            return MemoryState()
        try:
            return MemoryState.model_validate(json.loads(self.state_file.read_text(encoding="utf-8")))
        except Exception:
            return MemoryState()

    def save(self) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(self.state.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(self.state_file)

    def _append_journal(self, event: str, payload: dict[str, Any]) -> None:
        self.journal_file.parent.mkdir(parents=True, exist_ok=True)
        entry = {"timestamp": datetime.now(timezone.utc).isoformat(), "event": event, **payload}
        with self.journal_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, default=str) + "\n")

    def record_entry(
        self,
        trade_id: str,
        symbol: str,
        side: Literal["BUY", "SELL"],
        source: str,
        entry_price: float,
        stop_loss: float,
        signal: ScanSignal | None = None,
        htf_bias: str | None = None,
    ) -> TradeSnapshot:
        """Capture signal indicator metrics when a trade is opened."""
        snap = TradeSnapshot(
            trade_id=str(trade_id),
            symbol=symbol.upper(),
            side=side,
            source=source,
            timeframe=signal.timeframe if signal else "1m",
            entry_price=entry_price,
            stop_loss=stop_loss,
            target_1=signal.target_1 or 0.0 if signal else 0.0,
            target_2=signal.target_2 or 0.0 if signal else 0.0,
            target_3=signal.target_3 or 0.0 if signal else 0.0,
            adx=signal.adx if signal else 0.0,
            rsi=signal.rsi if signal else 50.0,
            atr=signal.atr if signal else 0.0,
            ema_fast=signal.ema_fast if signal else entry_price,
            ema_slow=signal.ema_slow if signal else entry_price,
            vwap=signal.vwap if signal else entry_price,
            volume_ratio=signal.volume_ratio if signal else 1.0,
            candle_pattern=signal.candle_pattern if signal else "Neutral",
            market_regime=signal.market_regime if signal else "Unknown",
            htf_bias=htf_bias,
            reason=signal.reason if signal else "",
        )
        self.state.open_snapshots[str(trade_id)] = snap
        self.state.open_snapshots[f"LATEST:{symbol.upper()}"] = snap
        self.save()
        return snap

    def _diagnose_sl_causes(self, snap: TradeSnapshot | None, side: str, entry: float, sl: float) -> tuple[list[str], str, str]:
        if snap is None:
            return (
                ["TIGHT_SL_WICK"],
                "SL हिट हुआ (पुराने स्नैपशॉट के बिना); अगले सेटअप पर SL थोड़ा सुरक्षित (+0.35x ATR) रखा गया है।",
                "Stop-Loss hit without full telemetry; widening future SL buffer by +0.35x ATR.",
            )

        causes: list[str] = []
        hi_parts: list[str] = []
        en_parts: list[str] = []

        if (side == "BUY" and snap.htf_bias == "BEAR") or (side == "SELL" and snap.htf_bias == "BULL"):
            causes.append("COUNTER_HTF")
            hi_parts.append(f"बड़े टाइमफ़्रेम ({snap.htf_bias}) के खिलाफ़ एंट्री ली गई थी")
            en_parts.append(f"Entered {side} against HTF bias ({snap.htf_bias})")

        if 0 < snap.adx < 21.0:
            causes.append("LOW_ADX_CHOP")
            hi_parts.append(f"कमज़ोर ट्रेंड (ADX {snap.adx:.1f} < 21) में व्हिपसॉ हुआ")
            en_parts.append(f"Weak trend chop (ADX {snap.adx:.1f} < 21)")

        if (side == "BUY" and snap.rsi > 67.0) or (side == "SELL" and 0 < snap.rsi < 33.0):
            causes.append("RSI_CHASE")
            hi_parts.append(f"एक्सट्रीम RSI ({snap.rsi:.1f}) पर देर से एंट्री की गई")
            en_parts.append(f"Chased stretched momentum (RSI {snap.rsi:.1f})")

        if snap.vwap > 0 and ((side == "BUY" and entry < snap.vwap * 0.999) or (side == "SELL" and entry > snap.vwap * 1.001)):
            causes.append("COUNTER_VWAP")
            hi_parts.append(f"कीमत VWAP ({snap.vwap}) के विपरीत साइड थी")
            en_parts.append(f"Price opposed VWAP anchor ({snap.vwap})")

        if snap.atr > 0 and snap.ema_fast > 0 and abs(entry - snap.ema_fast) > snap.atr * 1.25:
            causes.append("EXTENDED_FROM_EMA")
            hi_parts.append("एंट्री फास्ट EMA से बहुत दूर खिंची हुई थी")
            en_parts.append("Entry overextended >1.25x ATR away from fast EMA")

        sl_dist = abs(entry - sl) if sl > 0 else 0.0
        if snap.atr > 0 and 0 < sl_dist < max(snap.atr * 1.25, entry * 0.0022):
            causes.append("TIGHT_SL_WICK")
            hi_parts.append("SL बहुत पास होने से सामान्य कैंडल विक में कट गया")
            en_parts.append("SL too tight relative to ATR and swept by candle wick")

        if not causes:
            causes.append("TIGHT_SL_WICK")
            hi_parts.append(f"बाज़ार रिवर्सल या विक स्पाइक ({snap.market_regime}) के कारण SL हिट हुआ")
            en_parts.append(f"Sudden reversal / volatility spike in {snap.market_regime}")

        return causes, " • ".join(hi_parts), "; ".join(en_parts)

    def _activate_rule(self, symbol: str, cause: str) -> str:
        title, desc, min_adx, atr_boost = _CAUSE_TEMPLATES.get(
            cause,
            (f"Guard: {cause}", f"Auto-protection learned from {cause}", 0.0, 0.35),
        )
        existing = next((r for r in self.state.rules if r.symbol == symbol and r.cause == cause), None)
        if existing is not None:
            existing.sl_hits += 1
            existing.enabled = True
            existing.updated_at = datetime.now(timezone.utc).isoformat()
            return existing.title

        rule = LearnedRule(
            id=f"{symbol.lower().replace('-', '')}_{cause.lower()}_{uuid.uuid4().hex[:4]}",
            symbol=symbol,
            cause=cause,
            title=f"{symbol}: {title}",
            description=desc,
            enabled=True,
            sl_hits=1,
            min_adx=min_adx,
            atr_sl_boost=atr_boost,
        )
        self.state.rules.insert(0, rule)
        self.state.rules = self.state.rules[:40]
        return rule.title

    def record_close(
        self,
        trade_id: str,
        symbol: str,
        side: Literal["BUY", "SELL"],
        source: str,
        entry_price: float,
        exit_price: float,
        pnl: float,
        reason: str,
    ) -> MemoryLesson:
        """Analyze closed trade outcome, diagnose any SL hit, and update self-correction rules."""
        sym_u = symbol.upper()
        snap = self.state.open_snapshots.pop(str(trade_id), None)
        if snap is None:
            snap = self.state.open_snapshots.pop(f"LATEST:{sym_u}", None)

        reason_low = reason.lower()
        is_sl_loss = pnl < 0 and ("stop-loss" in reason_low or "sl" in reason_low or pnl < -1e-6)
        outcome: Literal["WIN", "LOSS_SL", "LOSS"] = (
            "WIN" if pnl >= 0 else ("LOSS_SL" if is_sl_loss else "LOSS")
        )

        if outcome == "WIN":
            self.state.total_wins += 1
            self.state.consecutive_wins += 1
            if self.state.consecutive_wins >= 3:
                self.state.adaptive_adx_floor = round(max(18.0, self.state.adaptive_adx_floor - 0.5), 1)
                self.state.adaptive_sl_boost = round(max(0.0, self.state.adaptive_sl_boost - 0.05), 2)
            for r in self.state.rules:
                if r.symbol == sym_u and r.enabled:
                    r.wins_after += 1
            lesson = MemoryLesson(
                id=uuid.uuid4().hex[:8],
                symbol=sym_u,
                side=side,
                source=source,
                timeframe=snap.timeframe if snap else "1m",
                entry_price=entry_price,
                exit_price=exit_price,
                pnl=round(pnl, 2),
                outcome="WIN",
                causes=[],
                diagnosis_hi=f"{sym_u} {side} मुनाफ़े में बंद (+{round(pnl, 2)}) — वर्तमान सेटअप नियम सफल रहा।",
                diagnosis_en=f"{sym_u} {side} closed in profit (+{round(pnl, 2)}); reinforcing setup rules.",
                correction_applied="Strategy validated (+1 win)",
            )
        else:
            self.state.total_sl_losses += 1
            self.state.consecutive_wins = 0
            sl_val = snap.stop_loss if snap else exit_price
            causes, diag_hi, diag_en = self._diagnose_sl_causes(snap, side, entry_price, sl_val)
            activated = [self._activate_rule(sym_u, c) for c in causes]
            if "LOW_ADX_CHOP" in causes:
                self.state.adaptive_adx_floor = round(min(25.0, self.state.adaptive_adx_floor + 1.5), 1)
            if "TIGHT_SL_WICK" in causes:
                self.state.adaptive_sl_boost = round(min(0.50, self.state.adaptive_sl_boost + 0.15), 2)
            distinct_sl_syms = {l.symbol for l in self.state.lessons if l.outcome in ("LOSS_SL", "LOSS")} | {sym_u}
            if len(distinct_sl_syms) >= 2 or "TIGHT_SL_WICK" in causes:
                cross_title = self._activate_rule("ALL", "CROSS_PAIR_SPIKE")
                if cross_title not in activated:
                    activated.append(cross_title)
            lesson = MemoryLesson(
                id=uuid.uuid4().hex[:8],
                symbol=sym_u,
                side=side,
                source=source,
                timeframe=snap.timeframe if snap else "1m",
                entry_price=entry_price,
                exit_price=exit_price,
                pnl=round(pnl, 2),
                outcome=outcome,
                causes=causes,
                diagnosis_hi=diag_hi,
                diagnosis_en=diag_en,
                correction_applied=", ".join(activated),
            )

        self.state.lessons.insert(0, lesson)
        self.state.lessons = self.state.lessons[:100]
        self.save()
        self._append_journal("trade_lesson", lesson.model_dump())
        return lesson

    def apply_rules(self, sig: ScanSignal, htf_bias: str | None = None) -> tuple[ScanSignal, list[str]]:
        """Apply learned self-correction rules to prevent repeated losing entries."""
        if sig.action not in ("BUY", "SELL"):
            return sig, []

        sym_u = sig.symbol.upper()
        active_rules = [r for r in self.state.rules if r.enabled and r.symbol in (sym_u, "ALL")]
        notes: list[str] = []
        blocked_reasons: list[str] = []
        sl_boost_atr = self.state.adaptive_sl_boost
        yash_aligned = (sig.action == "BUY" and sig.qptp_dir == 1) or (sig.action == "SELL" and sig.qptp_dir == -1)
        strong_breakout = yash_aligned and sig.adx >= 15.5 and sig.confidence >= 74

        if self.state.adaptive_adx_floor > 18.0 and sig.adx < self.state.adaptive_adx_floor and not strong_breakout:
            blocked_reasons.append(f"Self-Tuned ADX Floor ({sig.adx:.1f} < {self.state.adaptive_adx_floor:.1f})")

        for r in active_rules:
            if r.cause == "COUNTER_HTF" and (
                (sig.action == "BUY" and htf_bias == "BEAR")
                or (sig.action == "SELL" and htf_bias == "BULL")
            ) and sig.confidence < 86 and not strong_breakout:
                r.avoided_count += 1
                blocked_reasons.append(f"Memory Rule blocked Counter-HTF {sig.action} (HTF={htf_bias})")
            elif r.cause == "LOW_ADX_CHOP" and r.min_adx > 0 and sig.adx < r.min_adx and not strong_breakout and sig.confidence < 84:
                r.avoided_count += 1
                blocked_reasons.append(f"Memory Rule blocked low ADX ({sig.adx:.1f} < {r.min_adx:.0f})")
            elif r.cause == "RSI_CHASE":
                rsi_hi = 78.0 if strong_breakout else 74.0
                rsi_lo = 22.0 if strong_breakout else 26.0
                if (sig.action == "BUY" and sig.rsi > rsi_hi) or (sig.action == "SELL" and sig.rsi < rsi_lo):
                    r.avoided_count += 1
                    blocked_reasons.append(f"Memory Rule blocked stretched RSI ({sig.rsi:.1f})")
            elif r.cause == "COUNTER_VWAP" and sig.vwap > 0 and not strong_breakout and (
                (sig.action == "BUY" and sig.price < sig.vwap * 0.999)
                or (sig.action == "SELL" and sig.price > sig.vwap * 1.001)
            ):
                r.avoided_count += 1
                blocked_reasons.append(f"Memory Rule blocked counter-VWAP {sig.action}")
            elif r.cause == "EXTENDED_FROM_EMA" and sig.atr > 0:
                if strong_breakout or (yash_aligned and sig.confidence >= 70) or sig.confidence >= 80:
                    continue
                if abs(sig.price - sig.ema_fast) > sig.atr * 1.85:
                    r.avoided_count += 1
                    blocked_reasons.append("Memory Rule blocked overextended EMA chase")
            elif r.cause == "TIGHT_SL_WICK" and r.atr_sl_boost > 0:
                sl_boost_atr = max(sl_boost_atr, r.atr_sl_boost)
            elif r.cause == "CROSS_PAIR_SPIKE":
                sl_boost_atr = max(sl_boost_atr, r.atr_sl_boost or 0.25)
                if not yash_aligned and sig.atr > 0 and abs(sig.price - sig.ema_fast) > sig.atr * 1.45 and sig.confidence < 88:
                    r.avoided_count += 1
                    blocked_reasons.append("Cross-Pair Macro/News Spike Guard blocked overextended spike chase")

        if blocked_reasons:
            self.save()
            updated_factors = list(sig.ai_factors) + [f"Self-Correction Guard: {b}" for b in blocked_reasons]
            return (
                sig.model_copy(
                    update={
                        "action": "WAIT",
                        "confidence": min(sig.confidence, 44),
                        "entry_price": None,
                        "stop_loss": None,
                        "target_1": None,
                        "target_2": None,
                        "target_3": None,
                        "ai_factors": updated_factors,
                        "reason": f"{blocked_reasons[0]} (preventing past SL mistake)",
                    }
                ),
                blocked_reasons,
            )

        if sl_boost_atr > 0 and sig.entry_price is not None and sig.stop_loss is not None and sig.atr > 0:
            prec = price_precision(sig.symbol, sig.dhan_segment, sig.price)
            orig_risk = abs(sig.entry_price - sig.stop_loss)
            new_risk = round(orig_risk + sig.atr * sl_boost_atr, prec)
            sign = 1 if sig.action == "BUY" else -1
            tp_mults = (0.55, 0.95, 1.40) if sig.timeframe == "1m" else (1.0, 1.85, 2.75)
            notes.append(f"Memory Guard: Widened SL +{sl_boost_atr:.2f}x ATR against wick stop-outs")
            sig = sig.model_copy(
                update={
                    "stop_loss": round(sig.entry_price - sign * new_risk, prec),
                    "target_1": round(sig.entry_price + sign * new_risk * tp_mults[0], prec),
                    "target_2": round(sig.entry_price + sign * new_risk * tp_mults[1], prec),
                    "target_3": round(sig.entry_price + sign * new_risk * tp_mults[2], prec),
                    "ai_factors": list(sig.ai_factors) + notes,
                }
            )
            self.save()

        return sig, notes

    def toggle_rule(self, rule_id: str) -> LearnedRule:
        match = next((r for r in self.state.rules if r.id == rule_id), None)
        if match is None:
            raise KeyError(f"Rule '{rule_id}' not found.")
        match.enabled = not match.enabled
        match.updated_at = datetime.now(timezone.utc).isoformat()
        self.save()
        return match

    def reset_memory(self) -> None:
        self.state = MemoryState()
        self.save()

    def summary(self) -> dict[str, Any]:
        avoided_total = sum(r.avoided_count for r in self.state.rules)
        return {
            "total_wins": self.state.total_wins,
            "total_sl_losses": self.state.total_sl_losses,
            "consecutive_wins": self.state.consecutive_wins,
            "auto_tuned": {
                "adx_floor": self.state.adaptive_adx_floor,
                "sl_boost_atr": self.state.adaptive_sl_boost,
            },
            "active_rules_count": sum(1 for r in self.state.rules if r.enabled),
            "avoided_mistakes_count": avoided_total,
            "rules": [r.model_dump() for r in self.state.rules],
            "recent_lessons": [l.model_dump() for l in self.state.lessons[:20]],
        }
