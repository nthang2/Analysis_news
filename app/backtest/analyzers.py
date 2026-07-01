from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TradeStats:
    number_of_trades: int
    win_rate: float
    profit_factor: float
    average_win: float
    average_loss: float


class TradeStatsAnalyzer:
    def analyze(self, trades: list[dict]) -> TradeStats:
        if not trades:
            return TradeStats(0, 0.0, 0.0, 0.0, 0.0)

        pnls = [float(trade["net_pnl"]) for trade in trades]
        wins = [pnl for pnl in pnls if pnl > 0]
        losses = [pnl for pnl in pnls if pnl < 0]
        gross_profit = sum(wins)
        gross_loss = abs(sum(losses))

        return TradeStats(
            number_of_trades=len(trades),
            win_rate=len(wins) / len(trades),
            profit_factor=(gross_profit / gross_loss) if gross_loss else float("inf") if wins else 0.0,
            average_win=(sum(wins) / len(wins)) if wins else 0.0,
            average_loss=(sum(losses) / len(losses)) if losses else 0.0,
        )
