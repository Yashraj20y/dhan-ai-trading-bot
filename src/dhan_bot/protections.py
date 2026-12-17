"""Freqtrade-inspired Protection Guards, ROI Time-Decay, and Quantitative Performance Metrics."""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence


@dataclass
class ProtectionConfig:
    enabled: bool = True
    stoploss_guard_limit: int = 3
    stoploss_lookback_minutes: int = 120
    stoploss_lock_minutes: int = 30
    cooldown_minutes: int = 10
    cooldown_1m_minutes: int = 4
    max_drawdown_pct: float = 6.0
    max_drawdown_lookback_minutes: int = 240
    low_profit_min_trades: int = 4
    low_profit_threshold_pct: float = -2.0


DEFAULT_ROI_TABLE: dict[int, float] = {
    0: 0.025,    # 2.5% immediate ROI target
    15: 0.015,   # 1.5% after 15 mins
    45: 0.008,   # 0.8% after 45 mins
    90: 0.003,   # 0.3% after 90 mins
}


def evaluate_roi_target(
    entry_price: float,
    current_price: float,
    side: str,
    minutes_open: float,
    roi_table: Mapping[int, float] | None = None,
) -> dict[str, Any]:
    """Check Freqtrade-style time-decaying minimal_roi target for an open trade."""
    if entry_price <= 0 or current_price <= 0:
        return {"hit": False, "profit_pct": 0.0, "target_pct": 0.0}
    table = dict(roi_table or DEFAULT_ROI_TABLE)
    direction = 1.0 if side.upper() == "BUY" else -1.0
    profit_ratio = ((current_price - entry_price) / entry_price) * direction
    applicable_keys = [k for k in sorted(table.keys()) if minutes_open >= k]
    target_ratio = table[applicable_keys[-1]] if applicable_keys else table[min(table.keys())]
    return {
        "hit": profit_ratio >= target_ratio,
        "profit_pct": round(profit_ratio * 100.0, 3),
        "target_pct": round(target_ratio * 100.0, 3),
    }


def compute_pro_metrics(
    pnls: Sequence[float],
    starting_balance: float = 10000.0,
    days_period: int = 30,
) -> dict[str, float]:
    """Compute Freqtrade-style Sharpe, Sortino, Calmar, Expectancy, Profit Factor & Max Drawdown."""
    n = len(pnls)
    if n == 0 or starting_balance <= 0:
        return {
            "sharpe": 0.0,
            "sortino": 0.0,
            "calmar": 0.0,
            "expectancy": 0.0,
            "expectancy_ratio": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_pct": 0.0,
        }

    returns = [float(p) / starting_balance for p in pnls]
    total_ret = sum(returns)
    days = max(1, int(days_period))
    mean_daily = total_ret / days

    mean_r = sum(returns) / n
    var_all = sum((r - mean_r) ** 2 for r in returns) / n
    stdev_all = math.sqrt(var_all) if var_all > 0 else 0.0
    sharpe = (mean_daily / stdev_all) * math.sqrt(365.0) if stdev_all > 1e-12 else 0.0

    neg_returns = [r for r in returns if r < 0]
    if neg_returns:
        neg_mean = sum(neg_returns) / len(neg_returns)
        down_var = sum((r - neg_mean) ** 2 for r in neg_returns) / len(neg_returns)
        down_stdev = math.sqrt(down_var) if down_var > 0 else 0.0
        sortino = (mean_daily / down_stdev) * math.sqrt(365.0) if down_stdev > 1e-12 else 0.0
    else:
        sortino = round(sharpe * 1.35, 2) if sharpe > 0 else 0.0

    # Max drawdown on cumulative equity curve
    equity = starting_balance
    peak = starting_balance
    max_dd = 0.0
    for p in pnls:
        equity += float(p)
        if equity > peak:
            peak = equity
        if peak > 0:
            dd = (peak - equity) / peak
            if dd > max_dd:
                max_dd = dd

    calmar = ((total_ret / days) * 365.0) / max_dd if max_dd > 1e-9 else 0.0

    wins = [float(p) for p in pnls if float(p) > 0]
    losses = [abs(float(p)) for p in pnls if float(p) < 0]
    win_rate = len(wins) / n
    loss_rate = len(losses) / n
    avg_win = (sum(wins) / len(wins)) if wins else 0.0
    avg_loss = (sum(losses) / len(losses)) if losses else 0.0
    expectancy = (win_rate * avg_win) - (loss_rate * avg_loss)
    expectancy_ratio = (expectancy / avg_loss) if avg_loss > 0 else (1.0 if expectancy > 0 else 0.0)
    profit_factor = (sum(wins) / sum(losses)) if losses and sum(losses) > 0 else (9.99 if wins else 0.0)

    return {
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "calmar": round(calmar, 2),
        "expectancy": round(expectancy, 2),
        "expectancy_ratio": round(expectancy_ratio, 2),
        "profit_factor": round(min(profit_factor, 99.9), 2),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
    }


class ProtectionManager:
    """Freqtrade-style multi-layer protection engine (StoplossGuard, Cooldown, MaxDrawdown, LowProfitPairs)."""

    def __init__(self, config: ProtectionConfig | None = None) -> None:
        self.config = config or ProtectionConfig()
        self._closed_events: list[dict[str, Any]] = []

    def record_trade_close(
        self,
        symbol: str,
        pnl: float,
        pnl_pct: float = 0.0,
        reason: str = "",
        timeframe: str = "5m",
        ts: float | None = None,
    ) -> None:
        self._closed_events.append(
            {
                "symbol": symbol.upper(),
                "pnl": float(pnl),
                "pnl_pct": float(pnl_pct),
                "reason": reason.upper(),
                "timeframe": timeframe,
                "ts": float(ts if ts is not None else time.time()),
            }
        )
        if len(self._closed_events) > 500:
            self._closed_events = self._closed_events[-500:]

    def evaluate(
        self,
        symbol: str,
        timeframe: str = "5m",
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        now = float(now_ts if now_ts is not None else time.time())
        sym = symbol.upper()
        if not self.config.enabled:
            return {
                "blocked": False,
                "reason": "Protections disabled",
                "guards": {
                    "stoploss_guard": "OFF",
                    "cooldown": "OFF",
                    "max_drawdown": "OFF",
                    "low_profit_pairs": "OFF",
                },
            }

        # 1. CooldownPeriod (per pair)
        cd_mins = self.config.cooldown_1m_minutes if timeframe == "1m" else self.config.cooldown_minutes
        cd_cutoff = now - cd_mins * 60.0
        recent_sym = [e for e in self._closed_events if e["symbol"] == sym and e["ts"] >= cd_cutoff]
        cooldown_active = bool(recent_sym) and recent_sym[-1]["pnl"] <= 0

        # 2. StoplossGuard (per pair & global)
        sl_cutoff = now - self.config.stoploss_lookback_minutes * 60.0
        sl_events = [
            e for e in self._closed_events
            if e["ts"] >= sl_cutoff and ("SL" in e["reason"] or e["pnl"] < 0)
        ]
        sl_sym = [e for e in sl_events if e["symbol"] == sym]
        sl_guard_active = len(sl_sym) >= self.config.stoploss_guard_limit

        # 3. MaxDrawdownProtection (global)
        dd_cutoff = now - self.config.max_drawdown_lookback_minutes * 60.0
        dd_events = [e for e in self._closed_events if e["ts"] >= dd_cutoff]
        cum_pct = sum(e["pnl_pct"] for e in dd_events)
        dd_active = cum_pct <= -abs(self.config.max_drawdown_pct)

        # 4. LowProfitPairs (per pair)
        pair_hist = [e for e in self._closed_events if e["symbol"] == sym][-self.config.low_profit_min_trades :]
        low_profit_active = (
            len(pair_hist) >= self.config.low_profit_min_trades
            and sum(e["pnl_pct"] for e in pair_hist) <= self.config.low_profit_threshold_pct
        )

        reasons: list[str] = []
        if dd_active:
            reasons.append(f"MaxDrawdown ({cum_pct:.1f}% <= -{self.config.max_drawdown_pct:.1f}%)")
        if sl_guard_active:
            reasons.append(f"StoplossGuard ({len(sl_sym)} SLs in {self.config.stoploss_lookback_minutes}m)")
        if cooldown_active:
            reasons.append(f"Cooldown ({cd_mins}m after loss)")
        if low_profit_active:
            reasons.append(f"LowProfitPair ({sym})")

        return {
            "blocked": bool(reasons),
            "reason": " | ".join(reasons) if reasons else "All Freqtrade guards clear",
            "guards": {
                "stoploss_guard": "LOCKED" if sl_guard_active else "OK",
                "cooldown": "ACTIVE" if cooldown_active else "OK",
                "max_drawdown": "BREACH" if dd_active else "OK",
                "low_profit_pairs": "WARN" if low_profit_active else "OK",
            },
            "recent_sl_count": len(sl_sym),
            "window_pnl_pct": round(cum_pct, 2),
        }

    def status(self, now_ts: float | None = None) -> dict[str, Any]:
        now = float(now_ts if now_ts is not None else time.time())
        pro = compute_pro_metrics([e["pnl"] for e in self._closed_events])
        return {
            "config": asdict(self.config),
            "total_tracked_closes": len(self._closed_events),
            "metrics": pro,
            "roi_table": DEFAULT_ROI_TABLE,
            "global": self.evaluate("GLOBAL", now_ts=now),
        }
