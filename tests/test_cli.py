import pytest

from app.collectors.economic_calendar_collector import EconomicCalendarFetchError
import app.main as main_module
from app.main import build_parser


def test_collect_prices_cli_defaults_to_btc_from_2022() -> None:
    args = build_parser().parse_args(["collect-prices"])

    assert args.command == "collect-prices"
    assert args.exchange == "binance"
    assert args.symbol == "BTC/USDT"
    assert args.timeframe == "1m"
    assert args.since == "2022-01-01"
    assert args.until is None
    assert args.overwrite is False


def test_collect_prices_cli_supports_overwrite() -> None:
    args = build_parser().parse_args(["collect-prices", "--overwrite"])

    assert args.overwrite is True


def test_collect_prices_cli_supports_backfill() -> None:
    args = build_parser().parse_args(["collect-prices", "--backfill"])

    assert args.backfill is True


def test_collect_prices_uses_timeframe_default_output_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    captured = {}

    class FakeCollector:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def collect(self):
            return main_module.PriceCollectionResult(
                output_path=captured["output_path"],
                rows_written=0,
                last_datetime=None,
            )

    monkeypatch.setattr(main_module, "CCXTPriceCollector", FakeCollector)
    settings = main_module.Settings(raw_dir=tmp_path)

    main_module.collect_prices(settings, timeframe="15m", backfill=True)

    assert captured["output_path"] == tmp_path / "price_15m.csv"
    assert captured["backfill"] is True


def test_collect_economic_events_cli_defaults_to_high_impact_target_countries() -> None:
    args = build_parser().parse_args(["collect-economic-events"])

    assert args.command == "collect-economic-events"
    assert args.since == "2022-01-01"
    assert args.until is None
    assert args.countries == ["US", "JP", "EU Zone"]
    assert args.importance == 3
    assert args.overwrite is False


def test_build_labeled_feed_cli_uses_labeled_economic_events_path() -> None:
    args = build_parser().parse_args(["build-labeled-feed"])

    assert args.command == "build-labeled-feed"
    assert args.events is None
    assert args.price is None
    assert args.output is None
    assert args.timeframe == "1m"


def test_build_labeled_feed_cli_accepts_15m_and_30m_timeframes() -> None:
    args_15m = build_parser().parse_args(["build-labeled-feed", "--timeframe", "15m"])
    args_30m = build_parser().parse_args(["build-labeled-feed", "--timeframe", "30m"])

    assert args_15m.timeframe == "15m"
    assert args_30m.timeframe == "30m"


def test_run_backtest_cli_supports_show_plot_option() -> None:
    default_args = build_parser().parse_args(["run-backtest"])
    show_args = build_parser().parse_args(["run-backtest", "--show-plot", "--timeframe", "15m"])

    assert default_args.show_plot is False
    assert default_args.timeframe == "1m"
    assert show_args.show_plot is True
    assert show_args.timeframe == "15m"


def test_run_backtest_builds_missing_timeframe_feed_and_uses_versioned_outputs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    calls = {}

    class FakeEngine:
        def __init__(self, settings):
            self.settings = settings

        def run(self, **kwargs):
            calls["engine_kwargs"] = kwargs
            return {
                "final_portfolio_value": 10_000,
                "total_return": 0,
                "max_drawdown": 0,
                "number_of_trades": 0,
                "win_rate": 0,
                "profit_factor": 0,
                "average_win": 0,
                "average_loss": 0,
                "sharpe_ratio": None,
            }

    def fake_build_labeled_feed(settings, events_path=None, price_path=None, output_path=None, timeframe=None):
        calls["build_timeframe"] = timeframe
        output_path.write_text("datetime,open,high,low,close,volume,sentiment_score,impact_score,confidence,direction_num\n")

    monkeypatch.setattr(main_module, "BacktestEngine", FakeEngine)
    monkeypatch.setattr(main_module, "build_labeled_feed", fake_build_labeled_feed)
    settings = main_module.Settings(
        processed_dir=tmp_path / "processed",
        reports_dir=tmp_path / "reports",
    )

    main_module.run_backtest(settings, timeframe="15m", show_plot=True)

    assert calls["build_timeframe"] == "15m"
    assert calls["engine_kwargs"]["feed_path"] == tmp_path / "processed" / "backtest_feed_15m.csv"
    assert calls["engine_kwargs"]["report_json"] == tmp_path / "reports" / "backtest_report_15m_1.json"
    assert calls["engine_kwargs"]["trades_csv"] == tmp_path / "reports" / "backtest_trades_15m_1.csv"
    assert calls["engine_kwargs"]["plot_png"] == tmp_path / "reports" / "cerebro_plot_15m_1.png"
    assert calls["engine_kwargs"]["show_plot"] is True


def test_main_prints_clean_error_for_economic_calendar_fetch_failure(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail_collect(*args: object, **kwargs: object) -> None:
        raise EconomicCalendarFetchError("Investing.com request failed")

    monkeypatch.setattr(main_module, "collect_economic_events", fail_collect)
    monkeypatch.setattr(main_module.Settings, "from_env", lambda: main_module.Settings())
    monkeypatch.setattr(
        "sys.argv",
        ["trading-news-bot", "collect-economic-events", "--since", "2022-01-01"],
    )

    with pytest.raises(SystemExit) as exc:
        main_module.main()

    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert captured.err == "Investing.com request failed\n"
