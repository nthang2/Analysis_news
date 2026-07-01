from __future__ import annotations

from pathlib import Path
from typing import Any

import backtrader as bt
import matplotlib.pyplot as plt
import pandas as pd

from app.backtest.reports import ReportBuilder
from app.config import Settings
from app.datafeed.backtrader_feeds import NewsFeaturePandasData
from app.strategies.news_event_strategy import NewsEventStrategy


class BacktestEngine:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def run(
        self,
        feed_path: Path | None = None,
        report_json: Path | None = None,
        trades_csv: Path | None = None,
        plot_png: Path | None = None,
        show_plot: bool = False,
    ) -> dict[str, Any]:
        feed_csv = feed_path or self.settings.backtest_feed_csv
        if not feed_csv.exists():
            raise FileNotFoundError(feed_csv)

        df = pd.read_csv(feed_csv)
        df["datetime"] = pd.to_datetime(df["datetime"])
        df = df.sort_values("datetime").set_index("datetime")

        cerebro = bt.Cerebro()
        cerebro.broker.setcash(self.settings.initial_capital)
        cerebro.broker.setcommission(commission=0.0, leverage=self.settings.leverage)
        data = NewsFeaturePandasData(dataname=df)
        cerebro.adddata(data)
        cerebro.addstrategy(
            NewsEventStrategy,
            impact_threshold=self.settings.impact_threshold,
            position_notional=self.settings.position_notional,
            leverage=self.settings.leverage,
            take_profit_pct=self.settings.take_profit_pct,
            stop_loss_pct=self.settings.stop_loss_pct,
            fee_rate=self.settings.fee_rate,
        )
        cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
        cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name="sharpe")

        results = cerebro.run()
        strategy = results[0]
        final_value = float(cerebro.broker.getvalue())
        trades = strategy.trade_records
        report = ReportBuilder().build(
            initial_capital=self.settings.initial_capital,
            final_value=final_value,
            drawdown_analysis=strategy.analyzers.drawdown.get_analysis(),
            sharpe_analysis=strategy.analyzers.sharpe.get_analysis(),
            trades=trades,
        )
        ReportBuilder().save(
            report,
            trades,
            report_json or self.settings.report_json,
            trades_csv or self.settings.trades_csv,
        )
        self._save_plot(cerebro, plot_png or self.settings.plot_png, show_plot=show_plot)
        return report

    def _save_plot(self, cerebro, output_path: Path, show_plot: bool = False) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figures = cerebro.plot(
            style="candlestick",
            show=show_plot,
        )
        figure = figures[0][0]
        figure.savefig(output_path, dpi=140, bbox_inches="tight")
        plt.close(figure)
