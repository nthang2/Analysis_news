import os
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field


ROOT_DIR = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class BacktestOutputPaths:
    report_json: Path
    trades_csv: Path
    plot_png: Path


class Settings(BaseModel):
    initial_capital: float = Field(default=10_000)
    position_notional: float = Field(default=100_000)
    leverage: float = Field(default=100)
    timeframe: str = Field(default="1m")
    take_profit_pct: float = Field(default=0.02)
    stop_loss_pct: float = Field(default=0.005)
    fee_rate: float = Field(default=0.0005)
    impact_threshold: float = Field(default=0.7)
    default_asset: str = Field(default="BTCUSD")
    openai_api_key: str | None = Field(default=None)
    openai_model: str = Field(default="gpt-4.1-mini")
    data_dir: Path = Field(default=ROOT_DIR / "data")
    raw_dir: Path = Field(default=ROOT_DIR / "data" / "raw")
    processed_dir: Path = Field(default=ROOT_DIR / "data" / "processed")
    reports_dir: Path = Field(default=ROOT_DIR / "data" / "reports")
    price_csv: Path = Field(default=ROOT_DIR / "data" / "raw" / "price_1m.csv")
    news_csv: Path = Field(default=ROOT_DIR / "data" / "raw" / "news_events.csv")
    economic_events_csv: Path = Field(default=ROOT_DIR / "data" / "raw" / "economic_events.csv")
    economic_events_labeling_csv: Path = Field(
        default=ROOT_DIR / "data" / "raw" / "economic_events_for_labeling.csv"
    )
    labeled_events_csv: Path = Field(default=ROOT_DIR / "data" / "raw" / "economic_events_btc_labeled.csv")
    scored_events_csv: Path = Field(default=ROOT_DIR / "data" / "processed" / "scored_events.csv")
    backtest_feed_csv: Path = Field(default=ROOT_DIR / "data" / "processed" / "backtest_feed.csv")
    score_cache_path: Path = Field(default=ROOT_DIR / "data" / "processed" / "scoring_cache.json")
    report_json: Path = Field(default=ROOT_DIR / "data" / "reports" / "backtest_report.json")
    trades_csv: Path = Field(default=ROOT_DIR / "data" / "reports" / "backtest_trades.csv")
    plot_png: Path = Field(default=ROOT_DIR / "data" / "reports" / "cerebro_plot.png")

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(ROOT_DIR / ".env")

        def env_float(name: str, default: float) -> float:
            value = os.getenv(name)
            return default if value is None else float(value)

        return cls(
            initial_capital=env_float("INITIAL_CAPITAL", 10_000),
            position_notional=env_float("POSITION_NOTIONAL", 100_000),
            leverage=env_float("LEVERAGE", 100),
            take_profit_pct=env_float("TAKE_PROFIT_PCT", 0.02),
            stop_loss_pct=env_float("STOP_LOSS_PCT", 0.005),
            fee_rate=env_float("FEE_RATE", 0.0005),
            impact_threshold=env_float("IMPACT_THRESHOLD", 0.7),
            default_asset=os.getenv("DEFAULT_ASSET", "BTCUSD"),
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        )

    def ensure_directories(self) -> None:
        for path in (self.raw_dir, self.processed_dir, self.reports_dir):
            path.mkdir(parents=True, exist_ok=True)

    def price_csv_for_timeframe(self, timeframe: str | None = None) -> Path:
        resolved_timeframe = timeframe or self.timeframe
        return self.raw_dir / f"price_{resolved_timeframe}.csv"

    def backtest_feed_csv_for_timeframe(self, timeframe: str | None = None) -> Path:
        resolved_timeframe = timeframe or self.timeframe
        return self.processed_dir / f"backtest_feed_{resolved_timeframe}.csv"

    def next_report_paths_for_timeframe(self, timeframe: str | None = None) -> BacktestOutputPaths:
        resolved_timeframe = timeframe or self.timeframe
        index = self._next_report_index(resolved_timeframe)
        return BacktestOutputPaths(
            report_json=self.reports_dir / f"backtest_report_{resolved_timeframe}_{index}.json",
            trades_csv=self.reports_dir / f"backtest_trades_{resolved_timeframe}_{index}.csv",
            plot_png=self.reports_dir / f"cerebro_plot_{resolved_timeframe}_{index}.png",
        )

    def _next_report_index(self, timeframe: str) -> int:
        if not self.reports_dir.exists():
            return 1
        pattern = re.compile(
            rf"^(?:backtest_report|backtest_trades|cerebro_plot)_{re.escape(timeframe)}_(\d+)\."
        )
        max_index = 0
        for path in self.reports_dir.iterdir():
            match = pattern.match(path.name)
            if match:
                max_index = max(max_index, int(match.group(1)))
        return max_index + 1
