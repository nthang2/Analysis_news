from pathlib import Path

import pandas as pd
import pytest
import requests

from app.collectors.economic_calendar_collector import (
    EconomicCalendarCollector,
    EconomicCalendarFetchError,
)


class FakeResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, object]:
        return self.payload


class FakeHttpClient:
    def __init__(self, payloads: list[dict[str, object]]) -> None:
        self.payloads = payloads
        self.gets: list[dict[str, object]] = []

    def get(self, url: str, params: dict[str, object], headers: dict[str, str], timeout: int) -> FakeResponse:
        self.gets.append({"url": url, "params": params, "headers": headers, "timeout": timeout})
        return FakeResponse(self.payloads.pop(0))


def test_economic_calendar_collector_uses_json_api_pagination_and_classifies_events(
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "economic_events.csv"
    labeling_path = tmp_path / "economic_events_for_labeling.csv"
    http_client = FakeHttpClient(
        [
            {
                "events": [
                    {
                        "event_id": 1,
                        "country_id": 5,
                        "category": "interest_rates",
                        "event_translated": "Fed Interest Rate Decision",
                        "importance": "high",
                        "long_name": "Fed Interest Rate Decision",
                    },
                    {
                        "event_id": 2,
                        "country_id": 35,
                        "category": "consumption",
                        "event_translated": "Retail Sales (YoY)",
                        "importance": "medium",
                        "long_name": "Japan Retail Sales (YoY)",
                    },
                ],
                "occurrences": [
                    {
                        "event_id": 1,
                        "occurrence_time": "2022-01-26T19:00:00Z",
                        "actual": 0.25,
                        "forecast": 0.25,
                        "previous": 0.25,
                        "unit": "%",
                    },
                    {
                        "event_id": 2,
                        "occurrence_time": "2022-01-27T00:50:00Z",
                        "actual": 1.4,
                        "forecast": 1.2,
                        "previous": 1.0,
                        "unit": "%",
                    },
                ],
                "next_page_cursor": "cursor-2",
            },
            {
                "events": [
                    {
                        "event_id": 3,
                        "country_id": 72,
                        "category": "interest_rates",
                        "event_translated": "ECB Interest Rate Decision",
                        "importance": "high",
                        "long_name": "ECB Interest Rate Decision",
                    }
                ],
                "occurrences": [
                    {
                        "event_id": 3,
                        "occurrence_time": "2022-02-03T12:45:00Z",
                        "actual": 0.0,
                        "forecast": 0.0,
                        "previous": 0.0,
                        "unit": "%",
                    }
                ],
                "next_page_cursor": None,
            },
        ]
    )
    collector = EconomicCalendarCollector(
        since="2022-01-01",
        until="2022-02-28",
        output_path=output_path,
        labeling_output_path=labeling_path,
        http_client=http_client,
        sleep_seconds=0,
    )

    result = collector.collect()

    assert http_client.gets[0]["params"]["cursor"] is None
    assert http_client.gets[1]["params"]["cursor"] == "cursor-2"
    assert result.rows_written == 2
    saved = pd.read_csv(output_path)
    assert list(saved.columns) == EconomicCalendarCollector.columns
    assert saved.to_dict(orient="records") == [
        {
            "datetime": "2022-01-26 19:00:00",
            "country": "US",
            "category": "monetary_policy",
            "event_type": "FED RATE",
            "event_des": "Fed Interest Rate Decision",
            "importance": 3,
            "actual": "0.25%",
            "forecast": "0.25%",
            "previous": "0.25%",
        },
        {
            "datetime": "2022-02-03 12:45:00",
            "country": "EU Zone",
            "category": "monetary_policy",
            "event_type": "ECB RATE",
            "event_des": "ECB Interest Rate Decision",
            "importance": 3,
            "actual": "0.0%",
            "forecast": "0.0%",
            "previous": "0.0%",
        },
    ]

    labeling = pd.read_csv(labeling_path)
    assert list(labeling.columns) == [
        *EconomicCalendarCollector.columns,
        "sentiment_score",
        "impact",
        "action",
    ]


def test_economic_calendar_collector_resumes_from_existing_file(tmp_path: Path) -> None:
    output_path = tmp_path / "economic_events.csv"
    pd.DataFrame(
        [
            {
                "datetime": "2022-01-26 19:00:00",
                "country": "US",
                "category": "monetary_policy",
                "event_type": "FED RATE",
                "event_des": "Fed Interest Rate Decision",
                "importance": 3,
                "actual": "0.25%",
                "forecast": "0.25%",
                "previous": "0.25%",
            }
        ]
    ).to_csv(output_path, index=False)
    http_client = FakeHttpClient(
        [
            {
                "events": [
                    {
                        "event_id": 1,
                        "country_id": 5,
                        "category": "interest_rates",
                        "event_translated": "Fed Interest Rate Decision",
                        "importance": "high",
                    },
                    {
                        "event_id": 3,
                        "country_id": 72,
                        "category": "interest_rates",
                        "event_translated": "ECB Interest Rate Decision",
                        "importance": "high",
                    },
                ],
                "occurrences": [
                    {
                        "event_id": 1,
                        "occurrence_time": "2022-01-26T19:00:00Z",
                        "actual": 0.25,
                        "forecast": 0.25,
                        "previous": 0.25,
                        "unit": "%",
                    },
                    {
                        "event_id": 3,
                        "occurrence_time": "2022-02-03T12:45:00Z",
                        "actual": 0.0,
                        "forecast": 0.0,
                        "previous": 0.0,
                        "unit": "%",
                    },
                ],
                "next_page_cursor": None,
            }
        ]
    )
    collector = EconomicCalendarCollector(
        since="2022-01-01",
        until="2022-02-28",
        output_path=output_path,
        http_client=http_client,
        sleep_seconds=0,
    )

    result = collector.collect()

    assert result.rows_written == 1
    saved = pd.read_csv(output_path)
    assert list(saved["event_type"]) == ["FED RATE", "ECB RATE"]


def test_economic_calendar_collector_uses_timezone_naive_default_until(tmp_path: Path) -> None:
    output_path = tmp_path / "economic_events.csv"
    collector = EconomicCalendarCollector(
        since="2022-01-01",
        output_path=output_path,
        http_client=FakeHttpClient([{"events": [], "occurrences": [], "next_page_cursor": None}]),
        sleep_seconds=0,
    )

    result = collector.collect()

    assert result.rows_written == 0


def test_economic_calendar_collector_wraps_network_errors(tmp_path: Path) -> None:
    class FailingHttpClient:
        def get(self, *args: object, **kwargs: object) -> None:
            raise requests.ConnectionError("connection reset")

    collector = EconomicCalendarCollector(
        since="2022-01-01",
        output_path=tmp_path / "economic_events.csv",
        http_client=FailingHttpClient(),
        sleep_seconds=0,
    )

    with pytest.raises(EconomicCalendarFetchError, match="Investing.com request failed"):
        collector.collect()


@pytest.mark.parametrize(
    ("event_des", "category", "event_type"),
    [
        ("U.S. JOLTS Job Openings", "labor", "JOLTS"),
        ("U.S. ADP Nonfarm Employment Change", "labor", "ADP EMPLOYMENT"),
        ("Eurozone Interest Rate Decision", "monetary_policy", "ECB RATE"),
        ("European Central Bank Press Conference", "monetary_policy", "ECB PRESS CONFERENCE"),
    ],
)
def test_economic_calendar_event_type_classification(
    event_des: str,
    category: str,
    event_type: str,
) -> None:
    classification = EconomicCalendarCollector.classify_event(event_des)

    assert classification.category == category
    assert classification.event_type == event_type
