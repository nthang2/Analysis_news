import pandas as pd

from app.datafeed.feature_builder import FeatureBuilder


def test_feature_builder_merges_price_and_scored_events_by_minute() -> None:
    prices = pd.DataFrame(
        [
            {
                "datetime": "2026-01-01 00:00:00",
                "open": 100,
                "high": 102,
                "low": 99,
                "close": 101,
                "volume": 10,
            },
            {
                "datetime": "2026-01-01 00:01:00",
                "open": 101,
                "high": 103,
                "low": 100,
                "close": 102,
                "volume": 11,
            },
        ]
    )
    events = pd.DataFrame(
        [
            {
                "datetime": "2026-01-01 00:01:15",
                "source": "calendar",
                "event_type": "cpi",
                "title": "CPI surprise",
                "asset": "BTCUSD",
                "sentiment_score": -0.6,
                "impact_score": 0.9,
                "confidence": 0.8,
                "direction": "bearish",
                "reason": "Hot inflation",
            }
        ]
    )

    feed = FeatureBuilder().build(prices, events)

    assert list(feed["impact_score"]) == [0.0, 0.9]
    assert list(feed["sentiment_score"]) == [0.0, -0.6]
    assert list(feed["direction_num"]) == [0, -1]


def test_feature_builder_defaults_missing_events_to_zero() -> None:
    prices = pd.DataFrame(
        [
            {
                "datetime": "2026-01-01 00:00:00",
                "open": 100,
                "high": 101,
                "low": 99,
                "close": 100,
                "volume": 10,
            }
        ]
    )

    feed = FeatureBuilder().build(prices, pd.DataFrame())

    assert feed.loc[0, "sentiment_score"] == 0.0
    assert feed.loc[0, "impact_score"] == 0.0
    assert feed.loc[0, "confidence"] == 0.0
    assert feed.loc[0, "direction_num"] == 0


def test_feature_builder_uses_labeled_action_for_direction() -> None:
    prices = pd.DataFrame(
        [
            {
                "datetime": "2022-01-04 15:00:00",
                "open": 100,
                "high": 101,
                "low": 99,
                "close": 100,
                "volume": 10,
            },
            {
                "datetime": "2022-01-04 15:01:00",
                "open": 100,
                "high": 101,
                "low": 99,
                "close": 100,
                "volume": 10,
            },
        ]
    )
    events = pd.DataFrame(
        [
            {
                "datetime": "2022-01-04 15:00:10",
                "event_type": "PMI",
                "sentiment_score": 0.25,
                "impact": 0.31,
                "action": "none",
            },
            {
                "datetime": "2022-01-04 15:00:20",
                "event_type": "JOLTS",
                "sentiment_score": 0.31,
                "impact": 0.43,
                "action": "long",
            },
            {
                "datetime": "2022-01-04 15:01:00",
                "event_type": "ADP EMPLOYMENT",
                "sentiment_score": -0.68,
                "impact": 0.68,
                "action": "short",
            },
        ]
    )

    feed = FeatureBuilder().build(prices, events)

    assert list(feed["impact_score"]) == [0.43, 0.68]
    assert list(feed["sentiment_score"]) == [0.31, -0.68]
    assert list(feed["direction_num"]) == [1, -1]
