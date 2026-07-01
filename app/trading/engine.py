from __future__ import annotations

from dataclasses import dataclass

from app.domain.enums import TradeSide
from app.trading.risk import RiskManager


@dataclass(frozen=True)
class EntryDecision:
    should_enter: bool
    side: TradeSide | None = None
    size: float = 0.0
    margin_required: float = 0.0
    entry_fee: float = 0.0
    reason: str | None = None


@dataclass(frozen=True)
class ExitDecision:
    should_exit: bool
    reason: str | None = None


@dataclass(frozen=True)
class TradeState:
    side: TradeSide
    entry_datetime: str
    entry_price: float
    size: float
    entry_fee: float
    margin_required: float
    notional: float


class TradingEngine:
    def __init__(self, risk: RiskManager, impact_threshold: float) -> None:
        self.risk = risk
        self.impact_threshold = impact_threshold

    def entry_decision(
        self,
        impact_score: float,
        direction_num: int,
        close: float,
        available_cash: float,
    ) -> EntryDecision:
        if impact_score < self.impact_threshold:
            return EntryDecision(should_enter=False, reason="impact_below_threshold")
        if direction_num == 0:
            return EntryDecision(should_enter=False, reason="neutral_signal")

        margin_required = self.risk.margin_required()
        entry_fee = self.risk.entry_fee()
        if available_cash < margin_required + entry_fee:
            return EntryDecision(should_enter=False, reason="insufficient_cash")

        side = TradeSide.LONG if direction_num > 0 else TradeSide.SHORT
        return EntryDecision(
            should_enter=True,
            side=side,
            size=self.risk.position_size(close),
            margin_required=margin_required,
            entry_fee=entry_fee,
        )

    def entry_state(
        self,
        side: TradeSide,
        entry_datetime: str,
        entry_price: float,
        size: float,
    ) -> TradeState:
        return TradeState(
            side=side,
            entry_datetime=entry_datetime,
            entry_price=entry_price,
            size=size,
            entry_fee=self.risk.entry_fee(),
            margin_required=self.risk.margin_required(),
            notional=self.risk.position_notional,
        )

    def exit_decision(self, trade: TradeState, high: float, low: float) -> ExitDecision:
        reason = self.risk.exit_signal(
            side=trade.side,
            entry_price=trade.entry_price,
            high=high,
            low=low,
        )
        return ExitDecision(should_exit=reason is not None, reason=reason)

    def exit_record(
        self,
        trade: TradeState,
        exit_datetime: str,
        exit_price: float,
        exit_reason: str,
    ) -> dict:
        exit_notional = exit_price * trade.size
        exit_fee = self.risk.exit_fee(exit_notional)
        gross_pnl = self.gross_pnl(
            side=trade.side,
            entry_price=trade.entry_price,
            exit_price=exit_price,
            size=trade.size,
        )
        net_pnl = gross_pnl - trade.entry_fee - exit_fee
        return {
            "side": trade.side.value,
            "entry_datetime": trade.entry_datetime,
            "exit_datetime": exit_datetime,
            "entry_price": trade.entry_price,
            "exit_price": exit_price,
            "size": trade.size,
            "notional": trade.notional,
            "margin_required": trade.margin_required,
            "entry_fee": trade.entry_fee,
            "exit_fee": exit_fee,
            "gross_pnl": gross_pnl,
            "net_pnl": net_pnl,
            "exit_reason": exit_reason,
        }

    def gross_pnl(self, side: TradeSide, entry_price: float, exit_price: float, size: float) -> float:
        if side == TradeSide.LONG:
            return (exit_price - entry_price) * size
        return (entry_price - exit_price) * size
