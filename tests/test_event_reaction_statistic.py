from pathlib import Path

import pandas as pd
import pytest

from statistic import plots
from statistic.event_reaction import (
    POST_EVENT_HORIZONS,
    PRE_EVENT_HORIZONS,
    build_event_reaction_features,
    build_event_type_summary,
    compare_values,
    parse_economic_value,
)
from statistic.plots import write_event_reaction_report


def test_parse_economic_values_with_suffixes_and_percentages() -> None:
    assert parse_economic_value("807K") == pytest.approx(807_000)
    assert parse_economic_value("10.562M") == pytest.approx(10_562_000)
    assert parse_economic_value("1.2B") == pytest.approx(1_200_000_000)
    assert parse_economic_value("-0.5%") == pytest.approx(-0.5)
    assert pd.isna(parse_economic_value(""))


def test_compare_values_classifies_greater_less_equal_and_unknown() -> None:
    assert compare_values(2, 1) == "gt"
    assert compare_values(1, 2) == "lt"
    assert compare_values(1, 1) == "eq"
    assert compare_values(pd.NA, 1) == "unknown"


def test_event_reaction_features_use_pre_post_1h_1d_1w_windows_only() -> None:
    prices = pd.DataFrame(
        [
            {"datetime": "2022-01-24 14:45:00", "open": 90, "high": 92, "low": 89, "close": 90, "volume": 1},
            {"datetime": "2022-01-25 14:45:00", "open": 90, "high": 96, "low": 88, "close": 94, "volume": 1},
            {"datetime": "2022-01-30 14:45:00", "open": 94, "high": 99, "low": 93, "close": 95, "volume": 1},
            {"datetime": "2022-01-31 13:45:00", "open": 95, "high": 98, "low": 94, "close": 96, "volume": 1},
            {"datetime": "2022-01-31 14:45:00", "open": 99, "high": 101, "low": 99, "close": 100, "volume": 1},
            {"datetime": "2022-01-31 15:00:00", "open": 100, "high": 112, "low": 98, "close": 110, "volume": 1},
            {"datetime": "2022-01-31 15:45:00", "open": 110, "high": 125, "low": 105, "close": 120, "volume": 1},
            {"datetime": "2022-02-01 14:45:00", "open": 120, "high": 130, "low": 80, "close": 90, "volume": 1},
            {"datetime": "2022-02-07 14:45:00", "open": 90, "high": 150, "low": 70, "close": 140, "volume": 1},
        ]
    )
    events = pd.DataFrame(
        [
            {
                "datetime": "2022-01-31 15:00:00",
                "country": "US",
                "category": "inflation",
                "event_type": "CPI",
                "event_des": "CPI MoM",
                "importance": 3,
                "actual": "0.5%",
                "forecast": "0.4%",
                "previous": "0.3%",
                "direction": "must-not-be-used",
                "sentiment_score": 1,
            },
        ]
    )

    features = build_event_reaction_features(events, prices, timeframe="15m")
    event = features.iloc[0]

    assert "direction" not in features.columns
    assert "sentiment_score" not in features.columns
    assert "change_15m" not in features.columns
    assert "high_change_1h" not in features.columns

    assert event["base_time"] == pd.Timestamp("2022-01-31 14:45:00")
    assert event["base_close"] == 100
    assert event["post_1h_change"] == pytest.approx(0.20)
    assert event["post_1h_high_change"] == pytest.approx(0.25)
    assert event["post_1h_low_change"] == pytest.approx(-0.02)
    assert event["post_1d_change"] == pytest.approx(-0.10)
    assert event["post_1d_high_change"] == pytest.approx(0.30)
    assert event["post_1d_low_change"] == pytest.approx(-0.20)
    assert event["post_1w_change"] == pytest.approx(0.40)
    assert event["post_1w_high_change"] == pytest.approx(0.50)
    assert event["post_1w_low_change"] == pytest.approx(-0.30)

    assert event["pre_1h_change"] == pytest.approx(100 / 96 - 1)
    assert event["pre_1h_high_change"] == pytest.approx(101 / 96 - 1)
    assert event["pre_1h_low_change"] == pytest.approx(94 / 96 - 1)
    assert event["pre_1d_change"] == pytest.approx(100 / 95 - 1)
    assert event["pre_1d_high_change"] == pytest.approx(101 / 95 - 1)
    assert event["pre_1d_low_change"] == pytest.approx(93 / 95 - 1)
    assert event["pre_1w_change"] == pytest.approx(100 / 90 - 1)
    assert event["pre_1w_high_change"] == pytest.approx(101 / 90 - 1)
    assert event["pre_1w_low_change"] == pytest.approx(88 / 90 - 1)


def _feature_row(event_des: str, event_time: str = "2022-01-31 15:00:00") -> dict:
    return {
        "event_time": pd.Timestamp(event_time),
        "event_type": "CPI",
        "event_des": event_des,
        "actual_vs_previous": "gt",
        "actual_vs_forecast": "lt",
        "previous_vs_forecast": "eq",
        "actual_value": 0.5,
        "forecast_value": 0.4,
        "previous_value": 0.3,
        "post_1h_change": 0.02,
        "post_1h_high_change": 0.03,
        "post_1h_low_change": -0.01,
        "post_1d_change": -0.03,
        "post_1d_high_change": 0.05,
        "post_1d_low_change": -0.04,
        "post_1w_change": 0.04,
        "post_1w_high_change": 0.06,
        "post_1w_low_change": -0.05,
        "pre_1h_change": 0.01,
        "pre_1h_high_change": 0.02,
        "pre_1h_low_change": -0.01,
        "pre_1d_change": -0.02,
        "pre_1d_high_change": 0.04,
        "pre_1d_low_change": -0.03,
        "pre_1w_change": 0.12,
        "pre_1w_high_change": 0.16,
        "pre_1w_low_change": -0.08,
    }


def test_report_splits_same_event_type_by_event_description(tmp_path: Path) -> None:
    features = pd.DataFrame(
        [
            _feature_row("CPI MoM"),
            _feature_row("CPI YoY"),
        ]
    )

    summary = build_event_type_summary(features)
    outputs = write_event_reaction_report(features, summary, tmp_path, POST_EVENT_HORIZONS, PRE_EVENT_HORIZONS)

    assert outputs["features_csv"].exists()
    assert outputs["summary_csv"].exists()
    assert (tmp_path / "CPI" / "CPI_MoM" / "post_event_with_values.png").exists()
    assert (tmp_path / "CPI" / "CPI_MoM" / "pre_event_with_values.png").exists()
    assert (tmp_path / "CPI" / "CPI_YoY" / "post_event_with_values.png").exists()
    assert (tmp_path / "CPI" / "CPI_YoY" / "pre_event_with_values.png").exists()
    assert not (tmp_path / "CPI" / "CPI_MoM" / "post_event_reaction_with_values.png").exists()
    assert not (tmp_path / "CPI" / "CPI_MoM" / "pre_event_1w_with_values.png").exists()
    assert len(summary) == 2
    assert set(summary["event_des"]) == {"CPI MoM", "CPI YoY"}


def test_charts_draw_three_touching_bars_for_pre_and_post(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured = []
    original_bar = plots.plt.Axes.bar

    def spy_bar(self, x, height, *args, **kwargs):
        if kwargs.get("label") in {"1h", "1d", "1w"}:
            captured.append((kwargs["label"], tuple(x), kwargs.get("width")))
        return original_bar(self, x, height, *args, **kwargs)

    monkeypatch.setattr(plots.plt.Axes, "bar", spy_bar)
    features = pd.DataFrame([_feature_row("CPI MoM"), _feature_row("CPI MoM", "2022-02-10 15:00:00")])

    write_event_reaction_report(
        features,
        build_event_type_summary(features),
        tmp_path,
        POST_EVENT_HORIZONS,
        PRE_EVENT_HORIZONS,
    )

    first_chart_calls = captured[:3]
    assert [label for label, _x, _width in first_chart_calls] == ["1h", "1d", "1w"]
    first_event_positions = [x_values[0] for _label, x_values, _width in first_chart_calls]
    bar_widths = [width for _label, _x, width in first_chart_calls]
    assert first_event_positions == sorted(first_event_positions)
    assert bar_widths == [plots.EVENT_BAR_WIDTH, plots.EVENT_BAR_WIDTH, plots.EVENT_BAR_WIDTH]
    assert first_event_positions[1] - first_event_positions[0] == pytest.approx(plots.EVENT_BAR_WIDTH)
    assert first_event_positions[2] - first_event_positions[1] == pytest.approx(plots.EVENT_BAR_WIDTH)


def test_charts_draw_previous_forecast_actual_lines_on_secondary_axis(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    plotted_labels = []
    original_plot = plots.plt.Axes.plot

    def spy_plot(self, *args, **kwargs):
        if kwargs.get("label") in {"previous", "forecast", "actual"}:
            plotted_labels.append(kwargs["label"])
        return original_plot(self, *args, **kwargs)

    monkeypatch.setattr(plots.plt.Axes, "plot", spy_plot)
    features = pd.DataFrame([_feature_row("CPI MoM"), _feature_row("CPI MoM", "2022-02-10 15:00:00")])

    write_event_reaction_report(
        features,
        build_event_type_summary(features),
        tmp_path,
        POST_EVENT_HORIZONS,
        PRE_EVENT_HORIZONS,
    )

    assert plotted_labels.count("previous") == 2
    assert plotted_labels.count("forecast") == 2
    assert plotted_labels.count("actual") == 2


def test_pre_and_post_charts_use_thirty_percent_y_axis(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured_limits = []
    original_set_ylim = plots.plt.Axes.set_ylim

    def spy_set_ylim(self, *args, **kwargs):
        if len(args) >= 2:
            captured_limits.append((args[0], args[1]))
        return original_set_ylim(self, *args, **kwargs)

    monkeypatch.setattr(plots.plt.Axes, "set_ylim", spy_set_ylim)
    features = pd.DataFrame([_feature_row("CPI MoM")])

    write_event_reaction_report(
        features,
        build_event_type_summary(features),
        tmp_path,
        POST_EVENT_HORIZONS,
        PRE_EVENT_HORIZONS,
    )

    assert captured_limits.count((-30, 30)) == 2
    assert (-10, 10) not in captured_limits
    assert (-20, 20) not in captured_limits
