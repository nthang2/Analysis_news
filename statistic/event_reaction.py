from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd

from statistic.plots import write_event_reaction_report


POST_EVENT_HORIZONS: dict[str, pd.Timedelta] = {
    "1h": pd.Timedelta(hours=1),
    "1d": pd.Timedelta(days=1),
    "1w": pd.Timedelta(weeks=1),
}

PRE_EVENT_HORIZONS: dict[str, pd.Timedelta] = {
    "1h": pd.Timedelta(hours=1),
    "1d": pd.Timedelta(days=1),
    "1w": pd.Timedelta(weeks=1),
}

ECONOMIC_EVENT_COLUMNS = [
    "datetime",
    "country",
    "category",
    "event_type",
    "event_des",
    "importance",
    "actual",
    "forecast",
    "previous",
]


def parse_economic_value(value: Any) -> float:
    if value is None or pd.isna(value):
        return math.nan
    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip()
    if not text or text in {"-", "--", "N/A", "nan"}:
        return math.nan

    multiplier = 1.0
    upper_text = text.upper()
    if upper_text.endswith("%"):
        upper_text = upper_text[:-1]
    elif upper_text.endswith("K"):
        multiplier = 1_000.0
        upper_text = upper_text[:-1]
    elif upper_text.endswith("M"):
        multiplier = 1_000_000.0
        upper_text = upper_text[:-1]
    elif upper_text.endswith("B"):
        multiplier = 1_000_000_000.0
        upper_text = upper_text[:-1]
    elif upper_text.endswith("T"):
        multiplier = 1_000_000_000_000.0
        upper_text = upper_text[:-1]

    cleaned = re.sub(r"[^0-9.+-]", "", upper_text)
    if not cleaned:
        return math.nan
    try:
        return float(cleaned) * multiplier
    except ValueError:
        return math.nan


def compare_values(left: Any, right: Any) -> str:
    left_value = parse_economic_value(left)
    right_value = parse_economic_value(right)
    if math.isnan(left_value) or math.isnan(right_value):
        return "unknown"
    if left_value > right_value:
        return "gt"
    if left_value < right_value:
        return "lt"
    return "eq"


def build_event_reaction_features(
    events: pd.DataFrame,
    prices: pd.DataFrame,
    timeframe: str = "15m",
) -> pd.DataFrame:
    prepared_events = _prepare_events(events)
    prepared_prices = _prepare_prices(prices, timeframe)
    rows = []

    for event_index, event in prepared_events.iterrows():
        event_time = event["event_time"]
        base_index = prepared_prices["_close_time"].searchsorted(event_time, side="right") - 1
        if base_index < 0:
            continue

        base_candle = prepared_prices.iloc[base_index]
        base_close = float(base_candle["close"])
        if base_close == 0:
            continue

        row = {
            "event_id": event_index,
            "event_time": event_time,
            "base_time": base_candle["datetime"],
            "base_close": base_close,
            "country": event["country"],
            "category": event["category"],
            "event_type": event["event_type"],
            "event_des": event["event_des"],
            "importance": event["importance"],
            "actual": event["actual"],
            "forecast": event["forecast"],
            "previous": event["previous"],
            "actual_value": parse_economic_value(event["actual"]),
            "forecast_value": parse_economic_value(event["forecast"]),
            "previous_value": parse_economic_value(event["previous"]),
            "actual_vs_previous": compare_values(event["actual"], event["previous"]),
            "actual_vs_forecast": compare_values(event["actual"], event["forecast"]),
            "previous_vs_forecast": compare_values(event["previous"], event["forecast"]),
        }

        for label, horizon in POST_EVENT_HORIZONS.items():
            target_candle = _find_candle_at_or_after_close(prepared_prices, event_time + horizon)
            if target_candle is None:
                row[f"post_{label}_change"] = pd.NA
                row[f"post_{label}_time"] = pd.NaT
            else:
                row[f"post_{label}_change"] = float(target_candle["close"]) / base_close - 1
                row[f"post_{label}_time"] = target_candle["datetime"]

            horizon_window = _window_after_event(prepared_prices, event_time, horizon)
            if horizon_window.empty:
                row[f"post_{label}_high_change"] = pd.NA
                row[f"post_{label}_low_change"] = pd.NA
            else:
                row[f"post_{label}_high_change"] = float(horizon_window["high"].max()) / base_close - 1
                row[f"post_{label}_low_change"] = float(horizon_window["low"].min()) / base_close - 1

        for label, horizon in PRE_EVENT_HORIZONS.items():
            pre_base = _find_candle_at_or_before_close(prepared_prices, event_time - horizon)
            if pre_base is None or float(pre_base["close"]) == 0:
                row[f"pre_{label}_time"] = pd.NaT
                row[f"pre_{label}_close"] = pd.NA
                row[f"pre_{label}_change"] = pd.NA
                row[f"pre_{label}_high_change"] = pd.NA
                row[f"pre_{label}_low_change"] = pd.NA
            else:
                pre_close = float(pre_base["close"])
                row[f"pre_{label}_time"] = pre_base["datetime"]
                row[f"pre_{label}_close"] = pre_close
                row[f"pre_{label}_change"] = base_close / pre_close - 1
                pre_event_window = _window_before_event(prepared_prices, pre_base["_close_time"], event_time)
                if pre_event_window.empty:
                    row[f"pre_{label}_high_change"] = pd.NA
                    row[f"pre_{label}_low_change"] = pd.NA
                else:
                    row[f"pre_{label}_high_change"] = float(pre_event_window["high"].max()) / pre_close - 1
                    row[f"pre_{label}_low_change"] = float(pre_event_window["low"].min()) / pre_close - 1

        rows.append(row)

    return pd.DataFrame(rows)


def build_event_type_summary(features: pd.DataFrame) -> pd.DataFrame:
    if features.empty:
        return pd.DataFrame()

    rows = []
    for (event_type, event_des), group in features.groupby(["event_type", "event_des"], dropna=False):
        row = {
            "event_type": event_type,
            "event_des": event_des,
            "event_count": int(len(group)),
        }
        for label in POST_EVENT_HORIZONS:
            row[f"mean_post_{label}_change"] = pd.to_numeric(group[f"post_{label}_change"], errors="coerce").mean()
            row[f"mean_post_{label}_high_change"] = pd.to_numeric(
                group[f"post_{label}_high_change"], errors="coerce"
            ).mean()
            row[f"mean_post_{label}_low_change"] = pd.to_numeric(
                group[f"post_{label}_low_change"], errors="coerce"
            ).mean()
        for label in PRE_EVENT_HORIZONS:
            row[f"mean_pre_{label}_change"] = pd.to_numeric(group[f"pre_{label}_change"], errors="coerce").mean()
            row[f"mean_pre_{label}_high_change"] = pd.to_numeric(
                group[f"pre_{label}_high_change"], errors="coerce"
            ).mean()
            row[f"mean_pre_{label}_low_change"] = pd.to_numeric(
                group[f"pre_{label}_low_change"], errors="coerce"
            ).mean()
        for column in ("actual_vs_previous", "actual_vs_forecast", "previous_vs_forecast"):
            counts = group[column].value_counts(dropna=False)
            for label in ("gt", "lt", "eq", "unknown"):
                row[f"{column}_{label}_count"] = int(counts.get(label, 0))
        rows.append(row)

    return pd.DataFrame(rows).sort_values(
        by=["event_count", "event_type"],
        ascending=[False, True],
    )


def build_event_reaction_report(
    events_path: Path,
    prices_path: Path,
    output_dir: Path,
    timeframe: str = "15m",
) -> dict[str, Path]:
    events = pd.read_csv(events_path)
    prices = pd.read_csv(prices_path)
    features = build_event_reaction_features(events, prices, timeframe=timeframe)
    summary = build_event_type_summary(features)
    return write_event_reaction_report(
        features=features,
        summary=summary,
        output_dir=output_dir,
        post_event_horizons=POST_EVENT_HORIZONS,
        pre_event_horizons=PRE_EVENT_HORIZONS,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="event-reaction-statistic",
        description="Build event reaction statistics from economic events and OHLCV candles.",
    )
    parser.add_argument("--events", type=Path, default=Path("data/raw/economic_events.csv"))
    parser.add_argument("--prices", type=Path, default=Path("data/raw/price_15m.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/reports/statistic"))
    parser.add_argument("--timeframe", default="15m")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    outputs = build_event_reaction_report(
        events_path=args.events,
        prices_path=args.prices,
        output_dir=args.output_dir,
        timeframe=args.timeframe,
    )
    print(f"Saved event reaction report to {args.output_dir}")
    for name, path in outputs.items():
        print(f"{name}: {path}")


def _prepare_events(events: pd.DataFrame) -> pd.DataFrame:
    missing = set(ECONOMIC_EVENT_COLUMNS).difference(events.columns)
    if missing:
        raise ValueError(f"events dataframe missing columns: {sorted(missing)}")

    prepared = events[ECONOMIC_EVENT_COLUMNS].copy()
    prepared["event_time"] = pd.to_datetime(prepared["datetime"])
    return prepared.sort_values("event_time").reset_index(drop=True)


def _prepare_prices(prices: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    required_columns = {"datetime", "open", "high", "low", "close"}
    missing = required_columns.difference(prices.columns)
    if missing:
        raise ValueError(f"prices dataframe missing columns: {sorted(missing)}")

    prepared = prices.copy()
    timeframe_delta = _parse_timeframe(timeframe)
    prepared["datetime"] = pd.to_datetime(prepared["datetime"])
    prepared = prepared.sort_values("datetime").reset_index(drop=True)
    for column in ("open", "high", "low", "close"):
        prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
    prepared = prepared.dropna(subset=["datetime", "open", "high", "low", "close"])
    prepared["_close_time"] = prepared["datetime"] + timeframe_delta
    return prepared


def _find_candle_at_or_after_close(prices: pd.DataFrame, close_time: pd.Timestamp) -> pd.Series | None:
    index = prices["_close_time"].searchsorted(close_time, side="left")
    if index >= len(prices):
        return None
    return prices.iloc[index]


def _find_candle_at_or_before_close(prices: pd.DataFrame, close_time: pd.Timestamp) -> pd.Series | None:
    index = prices["_close_time"].searchsorted(close_time, side="right") - 1
    if index < 0:
        return None
    return prices.iloc[index]


def _window_after_event(prices: pd.DataFrame, event_time: pd.Timestamp, horizon: pd.Timedelta) -> pd.DataFrame:
    return prices[
        (prices["_close_time"] > event_time)
        & (prices["_close_time"] <= event_time + horizon)
    ]


def _window_before_event(prices: pd.DataFrame, start_close_time: pd.Timestamp, event_time: pd.Timestamp) -> pd.DataFrame:
    return prices[
        (prices["_close_time"] >= start_close_time)
        & (prices["_close_time"] <= event_time)
    ]


def _parse_timeframe(timeframe: str) -> pd.Timedelta:
    unit = timeframe[-1]
    try:
        value = int(timeframe[:-1])
    except ValueError as exc:
        raise ValueError(f"Unsupported timeframe: {timeframe}") from exc

    if unit == "m":
        return pd.Timedelta(minutes=value)
    if unit == "h":
        return pd.Timedelta(hours=value)
    if unit == "d":
        return pd.Timedelta(days=value)
    raise ValueError(f"Unsupported timeframe: {timeframe}")


if __name__ == "__main__":
    main()
