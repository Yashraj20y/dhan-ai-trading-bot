"""Local paper trading portfolio, SL/T1/T2/T3 exit tracking, and JSONL trade audit log."""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class PaperPosition(BaseModel):
    """Open simulated trade created from a scanner signal."""

    id: str
    symbol: str
    side: Literal["BUY", "SELL"]
    quantity: int
    entry_price: float
    stop_loss: float
    target_1: float
    target_2: float
    target_3: float
    opened_at: str


class ClosedTrade(BaseModel):
    """Completed paper trade record."""

    id: str
    symbol: str
    side: Literal["BUY", "SELL"]
    quantity: int
    entry_price: float
    exit_price: float
    pnl_inr: float
    reason: str
    closed_at: str


class PaperState(BaseModel):
    """Persisted paper portfolio state."""

    capital_inr: float = 100_000.0
    realized_pnl_inr: float = 0.0
    open_positions: list[PaperPosition] = Field(default_factory=list)
    closed_trades: list[ClosedTrade] = Field(default_factory=list)


class PaperStore:
    """Reads/writes paper positions and trade audit logs."""

    def __init__(self, state_file: Path, log_file: Path, initial_capital: float = 100_000.0) -> None:
        self.state_file = state_file
        self.log_file = log_file
        self.initial_capital = initial_capital
        self.state = self._load()

    def _load(self) -> PaperState:
        if not self.state_file.exists():
            return PaperState(capital_inr=self.initial_capital)
        try:
            return PaperState.model_validate(json.loads(self.state_file.read_text(encoding="utf-8")))
        except Exception:
            return PaperState(capital_inr=self.initial_capital)

    def save(self) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(self.state.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(self.state_file)

    def audit(self, event: str, payload: dict[str, object]) -> None:
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            **payload,
        }
        with self.log_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, default=str) + "\n")

    def open_position(
        self,
        symbol: str,
        side: Literal["BUY", "SELL"],
        quantity: int,
        entry_price: float,
        stop_loss: float,
        target_1: float,
        target_2: float,
        target_3: float,
    ) -> PaperPosition:
        prec = 4 if abs(entry_price) < 10 else (3 if abs(entry_price) < 200 and (symbol.upper().endswith("JPY") or symbol.upper().endswith("INR")) else 2)
        pos = PaperPosition(
            id=uuid.uuid4().hex[:8],
            symbol=symbol.upper(),
            side=side,
            quantity=quantity,
            entry_price=round(entry_price, prec),
            stop_loss=round(stop_loss, prec),
            target_1=round(target_1, prec),
            target_2=round(target_2, prec),
            target_3=round(target_3, prec),
            opened_at=datetime.now(timezone.utc).isoformat(),
        )
        self.state.open_positions.append(pos)
        self.save()
        self.audit("paper_trade_opened", pos.model_dump())
        return pos

    def close_position(self, position_id: str, exit_price: float, reason: str) -> ClosedTrade:
        match = next((p for p in self.state.open_positions if p.id == position_id), None)
        if match is None:
            raise KeyError(f"Position '{position_id}' not found.")

        direction = 1.0 if match.side == "BUY" else -1.0
        pnl = round((exit_price - match.entry_price) * match.quantity * direction, 2)
        self.state.open_positions = [p for p in self.state.open_positions if p.id != position_id]
        self.state.realized_pnl_inr = round(self.state.realized_pnl_inr + pnl, 2)
        self.state.capital_inr = round(self.state.capital_inr + pnl, 2)

        exit_prec = 4 if abs(exit_price) < 10 else (3 if abs(exit_price) < 200 and (match.symbol.endswith("JPY") or match.symbol.endswith("INR")) else 2)
        closed = ClosedTrade(
            id=match.id,
            symbol=match.symbol,
            side=match.side,
            quantity=match.quantity,
            entry_price=match.entry_price,
            exit_price=round(exit_price, exit_prec),
            pnl_inr=pnl,
            reason=reason,
            closed_at=datetime.now(timezone.utc).isoformat(),
        )
        self.state.closed_trades.insert(0, closed)
        self.state.closed_trades = self.state.closed_trades[:50]
        self.save()
        self.audit("paper_trade_closed", closed.model_dump())
        return closed

    def evaluate_auto_exits(self, price_map: dict[str, float]) -> tuple[list[ClosedTrade], list[str]]:
        """Auto-trail SL on T1/T2 and close paper positions when SL or Target 3 hits.

        Returns (closed_trades, milestone_messages).
        """
        closed: list[ClosedTrade] = []
        events: list[str] = []
        trailed = False
        for pos in list(self.state.open_positions):
            price = price_map.get(pos.symbol)
            if price is None:
                continue
            if pos.side == "BUY":
                if price >= pos.target_3:
                    closed.append(self.close_position(pos.id, price, "Target 3 Hit"))
                elif price <= pos.stop_loss:
                    lbl = "Trailing SL Hit (Profit/BE Locked)" if pos.stop_loss >= pos.entry_price else "Stop-Loss Hit"
                    closed.append(self.close_position(pos.id, price, lbl))
                elif price >= pos.target_2 and pos.stop_loss < pos.target_1:
                    pos.stop_loss = pos.target_1
                    trailed = True
                    self.audit("trailing_sl_moved", {"symbol": pos.symbol, "new_sl": pos.stop_loss, "stage": "T2->T1"})
                    events.append(f"📌 <b>ADJUST THE TRAIL: {pos.symbol}</b>\nTarget 2 Hit — SL moved to T1 (<b>{pos.stop_loss}</b>)")
                elif price >= pos.target_1 and pos.stop_loss < pos.entry_price:
                    pos.stop_loss = pos.entry_price
                    trailed = True
                    self.audit("trailing_sl_moved", {"symbol": pos.symbol, "new_sl": pos.stop_loss, "stage": "T1->Entry"})
                    events.append(f"📌 <b>ADJUST THE TRAIL: {pos.symbol}</b>\nTarget 1 Hit — SL moved to Breakeven (<b>{pos.stop_loss}</b>)")
            else:
                if price <= pos.target_3:
                    closed.append(self.close_position(pos.id, price, "Target 3 Hit"))
                elif price >= pos.stop_loss:
                    lbl = "Trailing SL Hit (Profit/BE Locked)" if pos.stop_loss <= pos.entry_price else "Stop-Loss Hit"
                    closed.append(self.close_position(pos.id, price, lbl))
                elif price <= pos.target_2 and pos.stop_loss > pos.target_1:
                    pos.stop_loss = pos.target_1
                    trailed = True
                    self.audit("trailing_sl_moved", {"symbol": pos.symbol, "new_sl": pos.stop_loss, "stage": "T2->T1"})
                    events.append(f"📌 <b>ADJUST THE TRAIL: {pos.symbol}</b>\nTarget 2 Hit — SL moved to T1 (<b>{pos.stop_loss}</b>)")
                elif price <= pos.target_1 and pos.stop_loss > pos.entry_price:
                    pos.stop_loss = pos.entry_price
                    trailed = True
                    self.audit("trailing_sl_moved", {"symbol": pos.symbol, "new_sl": pos.stop_loss, "stage": "T1->Entry"})
                    events.append(f"📌 <b>ADJUST THE TRAIL: {pos.symbol}</b>\nTarget 1 Hit — SL moved to Breakeven (<b>{pos.stop_loss}</b>)")
        if trailed:
            self.save()
        return closed, events
