import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from app.backtest.analyzers import TradeStatsAnalyzer


class ReportBuilder:
    def build(
        self,
        initial_capital: float,
        final_value: float,
        drawdown_analysis: dict[str, Any],
        sharpe_analysis: dict[str, Any],
        trades: list[dict],
    ) -> dict[str, Any]:
        trade_stats = TradeStatsAnalyzer().analyze(trades)
        max_drawdown = float(drawdown_analysis.get("max", {}).get("drawdown", 0.0) or 0.0)
        sharpe = sharpe_analysis.get("sharperatio")

        return {
            "initial_capital": initial_capital,
            "final_portfolio_value": final_value,
            "total_return": (final_value - initial_capital) / initial_capital,
            "max_drawdown": max_drawdown,
            "number_of_trades": trade_stats.number_of_trades,
            "win_rate": trade_stats.win_rate,
            "profit_factor": self._json_float(trade_stats.profit_factor),
            "average_win": trade_stats.average_win,
            "average_loss": trade_stats.average_loss,
            "sharpe_ratio": sharpe,
        }

    def save(self, report: dict[str, Any], trades: list[dict], report_path: Path, trades_path: Path) -> None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        trades_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
        pd.DataFrame(trades).to_csv(trades_path, index=False)

    def _json_float(self, value: float) -> float | str:
        if math.isinf(value):
            return "inf"
        return value
