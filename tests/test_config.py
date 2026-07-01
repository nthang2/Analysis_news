from pathlib import Path

from app.config import Settings


def test_settings_resolves_price_csv_by_timeframe(tmp_path: Path) -> None:
    settings = Settings(raw_dir=tmp_path)

    assert settings.price_csv_for_timeframe("1m") == tmp_path / "price_1m.csv"
    assert settings.price_csv_for_timeframe("15m") == tmp_path / "price_15m.csv"
    assert settings.price_csv_for_timeframe("30m") == tmp_path / "price_30m.csv"
    assert settings.price_csv_for_timeframe("1h") == tmp_path / "price_1h.csv"


def test_settings_resolves_backtest_feed_by_timeframe(tmp_path: Path) -> None:
    settings = Settings(processed_dir=tmp_path)

    assert settings.backtest_feed_csv_for_timeframe("1m") == tmp_path / "backtest_feed_1m.csv"
    assert settings.backtest_feed_csv_for_timeframe("15m") == tmp_path / "backtest_feed_15m.csv"
    assert settings.backtest_feed_csv_for_timeframe("30m") == tmp_path / "backtest_feed_30m.csv"


def test_settings_resolves_next_report_paths_by_timeframe(tmp_path: Path) -> None:
    settings = Settings(reports_dir=tmp_path)
    (tmp_path / "backtest_report_15m_1.json").write_text("{}")
    (tmp_path / "backtest_trades_15m_2.csv").write_text("")
    (tmp_path / "cerebro_plot_15m_2.png").write_text("")

    paths = settings.next_report_paths_for_timeframe("15m")

    assert paths.report_json == tmp_path / "backtest_report_15m_3.json"
    assert paths.trades_csv == tmp_path / "backtest_trades_15m_3.csv"
    assert paths.plot_png == tmp_path / "cerebro_plot_15m_3.png"
