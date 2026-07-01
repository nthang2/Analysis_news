import argparse
import logging
from pathlib import Path
import sys
from typing import Any

import pandas as pd

from app.backtest.engine import BacktestEngine
from app.collectors.ccxt_price_collector import CCXTPriceCollector, PriceCollectionResult
from app.collectors.csv_news_collector import CSVNewsCollector
from app.collectors.csv_price_collector import CSVPriceCollector
from app.collectors.economic_calendar_collector import (
    EconomicCalendarCollector,
    EconomicCalendarFetchError,
    EconomicCalendarResult,
)
from app.config import Settings
from app.datafeed.feature_builder import FeatureBuilder
from app.domain.models import NewsEvent, ScoredNewsEvent
from app.repositories.csv_repository import CSVRepository
from app.scoring.base import NewsScorer
from app.scoring.openai_news_scorer import OpenAINewsScorer
from app.scoring.rule_based_scorer import RuleBasedScorer
from app.utils.logging import configure_logging

logger = logging.getLogger(__name__)


def make_scorer(settings: Settings) -> NewsScorer:
    if settings.openai_api_key:
        logger.info("Using OpenAINewsScorer with Responses API structured output")
        return OpenAINewsScorer(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            cache_path=settings.score_cache_path,
        )
    logger.info("OPENAI_API_KEY not found; using RuleBasedScorer fallback")
    return RuleBasedScorer(default_asset=settings.default_asset)


def score_news(settings: Settings) -> pd.DataFrame:
    settings.ensure_directories()
    news_df = CSVNewsCollector(settings.news_csv).collect()
    scorer = make_scorer(settings)
    scored_rows = []

    for row in news_df.to_dict(orient="records"):
        event = NewsEvent.model_validate(_clean_row(row))
        payload = scorer.score(event)
        scored = ScoredNewsEvent(
            datetime=event.datetime,
            source=event.source,
            event_type=event.event_type,
            title=event.title,
            asset=payload.asset,
            sentiment_score=payload.sentiment_score,
            impact_score=payload.impact_score,
            confidence=payload.confidence,
            direction=payload.direction,
            reason=payload.reason,
        )
        scored_rows.append(scored.model_dump(mode="json"))

    scored_df = pd.DataFrame(scored_rows)
    CSVRepository().save(scored_df, settings.scored_events_csv)
    logger.info("Saved scored events to %s", settings.scored_events_csv)
    return scored_df


def build_backtest_feed(settings: Settings) -> pd.DataFrame:
    settings.ensure_directories()
    price_df = CSVPriceCollector(settings.price_csv).collect()
    if settings.scored_events_csv.exists():
        scored_df = CSVRepository().load(settings.scored_events_csv)
    else:
        scored_df = score_news(settings)
    feed_df = FeatureBuilder().build(price_df, scored_df)
    CSVRepository().save(feed_df, settings.backtest_feed_csv)
    logger.info("Saved backtest feed to %s", settings.backtest_feed_csv)
    return feed_df


def build_labeled_feed(
    settings: Settings,
    events_path: Path | None = None,
    price_path: Path | None = None,
    output_path: Path | None = None,
    timeframe: str | None = None,
) -> pd.DataFrame:
    settings.ensure_directories()
    resolved_timeframe = timeframe or settings.timeframe
    price_df = CSVPriceCollector(price_path or settings.price_csv_for_timeframe(resolved_timeframe)).collect()
    labeled_path = events_path or settings.labeled_events_csv
    if not labeled_path.exists():
        raise FileNotFoundError(labeled_path)
    labeled_df = CSVRepository().load(labeled_path)
    feed_df = FeatureBuilder().build(price_df, labeled_df)
    destination = output_path or settings.backtest_feed_csv_for_timeframe(resolved_timeframe)
    CSVRepository().save(feed_df, destination)
    logger.info("Saved labeled backtest feed to %s", destination)
    print(f"Saved labeled backtest feed to {destination}")
    return feed_df


def run_backtest(
    settings: Settings,
    timeframe: str | None = None,
    show_plot: bool = False,
) -> dict[str, Any]:
    settings.ensure_directories()
    resolved_timeframe = timeframe or settings.timeframe
    feed_path = settings.backtest_feed_csv_for_timeframe(resolved_timeframe)
    if not feed_path.exists():
        build_labeled_feed(settings, output_path=feed_path, timeframe=resolved_timeframe)
    output_paths = settings.next_report_paths_for_timeframe(resolved_timeframe)
    report = BacktestEngine(settings).run(
        feed_path=feed_path,
        report_json=output_paths.report_json,
        trades_csv=output_paths.trades_csv,
        plot_png=output_paths.plot_png,
        show_plot=show_plot,
    )
    print_summary(report)
    return report


def full_pipeline(settings: Settings) -> dict[str, Any]:
    settings.ensure_directories()
    CSVPriceCollector(settings.price_csv).collect()
    score_news(settings)
    build_backtest_feed(settings)
    return run_backtest(settings)


def collect_prices(
    settings: Settings,
    exchange: str = "binance",
    symbol: str = "BTC/USDT",
    timeframe: str = "1m",
    since: str = "2022-01-01",
    until: str | None = None,
    output: Path | None = None,
    limit: int = 1000,
    overwrite: bool = False,
    backfill: bool = False,
) -> PriceCollectionResult:
    settings.ensure_directories()
    output_path = output or settings.price_csv_for_timeframe(timeframe)
    collector = CCXTPriceCollector(
        exchange_id=exchange,
        symbol=symbol,
        timeframe=timeframe,
        since=since,
        until=until,
        output_path=output_path,
        limit=limit,
        overwrite=overwrite,
        backfill=backfill,
    )
    result = collector.collect()
    logger.info("Appended %s price candles to %s", result.rows_written, output_path)
    print(f"Appended {result.rows_written} candles to {output_path}")
    return result


def collect_economic_events(
    settings: Settings,
    since: str = "2022-01-01",
    until: str | None = None,
    countries: list[str] | None = None,
    importance: int = 3,
    output: Path | None = None,
    labeling_output: Path | None = None,
    chunk_months: int = 1,
    overwrite: bool = False,
) -> EconomicCalendarResult:
    settings.ensure_directories()
    output_path = output or settings.economic_events_csv
    labeling_output_path = labeling_output or settings.economic_events_labeling_csv
    collector = EconomicCalendarCollector(
        since=since,
        until=until,
        countries=countries or ["US", "JP", "EU Zone"],
        importance=importance,
        output_path=output_path,
        labeling_output_path=labeling_output_path,
        chunk_months=chunk_months,
        overwrite=overwrite,
    )
    result = collector.collect()
    logger.info("Appended %s economic events to %s", result.rows_written, output_path)
    print(f"Appended {result.rows_written} economic events to {output_path}")
    print(f"Labeling template: {labeling_output_path}")
    return result


def print_summary(report: dict[str, Any]) -> None:
    print("Backtest summary")
    print(f"Final portfolio value: {report['final_portfolio_value']:.2f}")
    print(f"Total return: {report['total_return']:.2%}")
    print(f"Max drawdown: {report['max_drawdown']:.2f}%")
    print(f"Number of trades: {report['number_of_trades']}")
    print(f"Win rate: {report['win_rate']:.2%}")
    print(f"Profit factor: {report['profit_factor']}")
    print(f"Average win: {report['average_win']:.4f}")
    print(f"Average loss: {report['average_loss']:.4f}")
    print(f"Sharpe ratio: {report['sharpe_ratio']}")


def _clean_row(row: dict[str, Any]) -> dict[str, Any]:
    cleaned = {}
    for key, value in row.items():
        if pd.isna(value):
            cleaned[key] = None
        else:
            cleaned[key] = value
    return cleaned


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="trading-news-bot")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("score-news", help="Score news/events from the raw CSV")
    build_labeled_feed_parser = subparsers.add_parser(
        "build-labeled-feed",
        help="Build Backtrader feed from manually labeled economic events",
    )
    build_labeled_feed_parser.add_argument("--events", type=Path, default=None)
    build_labeled_feed_parser.add_argument("--price", type=Path, default=None)
    build_labeled_feed_parser.add_argument("--timeframe", default="1m")
    build_labeled_feed_parser.add_argument("--output", type=Path, default=None)
    run_backtest_parser = subparsers.add_parser(
        "run-backtest",
        help="Run Backtrader using the processed feed",
    )
    run_backtest_parser.add_argument(
        "--show-plot",
        action="store_true",
        help="Display Backtrader's plot and save the same figure",
    )
    run_backtest_parser.add_argument("--timeframe", default="1m")
    subparsers.add_parser("full-pipeline", help="Score news, build feed, and run backtest")

    collect_prices_parser = subparsers.add_parser(
        "collect-prices",
        help="Download historical OHLCV data with ccxt",
    )
    collect_prices_parser.add_argument("--exchange", default="binance")
    collect_prices_parser.add_argument("--symbol", default="BTC/USDT")
    collect_prices_parser.add_argument("--timeframe", default="1m")
    collect_prices_parser.add_argument("--since", default="2022-01-01")
    collect_prices_parser.add_argument("--until", default=None)
    collect_prices_parser.add_argument("--output", type=Path, default=None)
    collect_prices_parser.add_argument("--limit", type=int, default=1000)
    collect_prices_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete the output file before downloading",
    )
    collect_prices_parser.add_argument(
        "--backfill",
        action="store_true",
        help="Download data before the first existing candle and prepend it to the output CSV",
    )

    collect_events_parser = subparsers.add_parser(
        "collect-economic-events",
        help="Download high-impact economic calendar events from Investing.com",
    )
    collect_events_parser.add_argument("--since", default="2022-01-01")
    collect_events_parser.add_argument("--until", default=None)
    collect_events_parser.add_argument("--countries", nargs="+", default=["US", "JP", "EU Zone"])
    collect_events_parser.add_argument("--importance", type=int, default=3)
    collect_events_parser.add_argument("--output", type=Path, default=None)
    collect_events_parser.add_argument("--labeling-output", type=Path, default=None)
    collect_events_parser.add_argument("--chunk-months", type=int, default=1)
    collect_events_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete output files before downloading",
    )
    return parser


def main() -> None:
    configure_logging()
    parser = build_parser()
    args = parser.parse_args()
    settings = Settings.from_env()

    try:
        if args.command == "score-news":
            score_news(settings)
        elif args.command == "build-labeled-feed":
            build_labeled_feed(
                settings,
                events_path=args.events,
                price_path=args.price,
                output_path=args.output,
                timeframe=args.timeframe,
            )
        elif args.command == "run-backtest":
            run_backtest(settings, timeframe=args.timeframe, show_plot=args.show_plot)
        elif args.command == "full-pipeline":
            full_pipeline(settings)
        elif args.command == "collect-prices":
            collect_prices(
                settings=settings,
                exchange=args.exchange,
                symbol=args.symbol,
                timeframe=args.timeframe,
                since=args.since,
                until=args.until,
                output=args.output,
                limit=args.limit,
                overwrite=args.overwrite,
                backfill=args.backfill,
            )
        elif args.command == "collect-economic-events":
            collect_economic_events(
                settings=settings,
                since=args.since,
                until=args.until,
                countries=args.countries,
                importance=args.importance,
                output=args.output,
                labeling_output=args.labeling_output,
                chunk_months=args.chunk_months,
                overwrite=args.overwrite,
            )
    except EconomicCalendarFetchError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
