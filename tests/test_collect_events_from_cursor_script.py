import json
from pathlib import Path

import pandas as pd
import pytest

from app.collectors.economic_calendar_collector import EconomicCalendarFetchError
from scripts.collect_events_from_cursor import collect_from_cursor


class FakeResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, object]:
        return self.payload


class ObservingHttpClient:
    def __init__(self, payloads: list[dict[str, object]], output_path: Path) -> None:
        self.payloads = payloads
        self.output_path = output_path
        self.gets: list[dict[str, object]] = []

    def get(self, url: str, params: dict[str, object], headers: dict[str, str], timeout: int) -> FakeResponse:
        if len(self.gets) == 0:
            saved = pd.read_csv(self.output_path)
            assert list(saved["event_des"]) == ["U.S. Nonfarm Payrolls"]
        if len(self.gets) == 1:
            saved = pd.read_csv(self.output_path)
            assert list(saved["event_des"]) == [
                "U.S. Nonfarm Payrolls",
                "U.S. Unemployment Rate",
            ]
        self.gets.append({"url": url, "params": params, "headers": headers, "timeout": timeout})
        return FakeResponse(self.payloads.pop(0))


class FailingHttpClient:
    def __init__(self) -> None:
        self.gets: list[dict[str, object]] = []

    def get(self, url: str, params: dict[str, object], headers: dict[str, str], timeout: int) -> None:
        self.gets.append({"url": url, "params": params, "headers": headers, "timeout": timeout})
        raise EconomicCalendarFetchError("connection reset")


def test_collect_from_cursor_streams_each_page_and_uses_utc_params(tmp_path: Path) -> None:
    page1_path = tmp_path / "page1.json"
    output_path = tmp_path / "economic_events.csv"
    checkpoint_path = tmp_path / "economic_events.cursor"
    page1_path.write_text(json.dumps(_payload("U.S. Nonfarm Payrolls", 227, "2018-06-01T12:30:00Z")))
    http_client = ObservingHttpClient(
        [
            {
                **_payload("U.S. Unemployment Rate", 300, "2018-06-01T12:30:00Z"),
                "next_page_cursor": "cursor-3",
            },
            {**_payload("U.S. Core CPI (MoM)", 56, "2018-06-12T12:30:00Z"), "next_page_cursor": None},
        ],
        output_path,
    )

    result = collect_from_cursor(
        page1_path=page1_path,
        initial_cursor="cursor-2",
        output_path=output_path,
        checkpoint_path=checkpoint_path,
        countries=["US"],
        since="2018-01-01",
        until="2018-12-31",
        http_client=http_client,
        sleep_seconds=0,
        retries=1,
        sort_output=True,
    )

    assert result.rows_written == 3
    assert result.pages_written == 3
    assert result.next_cursor is None
    assert checkpoint_path.read_text().strip() == "DONE"
    assert http_client.gets[0]["params"]["cursor"] == "cursor-2"
    assert http_client.gets[0]["params"]["start_date"] == "2018-01-01T00:00:00.000Z"
    assert http_client.gets[0]["params"]["end_date"] == "2018-12-31T23:59:59.999Z"
    saved = pd.read_csv(output_path)
    assert list(saved["event_des"]) == [
        "U.S. Nonfarm Payrolls",
        "U.S. Unemployment Rate",
        "U.S. Core CPI (MoM)",
    ]


def test_collect_from_cursor_keeps_checkpoint_on_failed_page(tmp_path: Path) -> None:
    page1_path = tmp_path / "page1.json"
    output_path = tmp_path / "economic_events.csv"
    checkpoint_path = tmp_path / "economic_events.cursor"
    page1_path.write_text(json.dumps(_payload("U.S. Nonfarm Payrolls", 227, "2018-06-01T12:30:00Z")))
    http_client = FailingHttpClient()

    with pytest.raises(EconomicCalendarFetchError, match="connection reset"):
        collect_from_cursor(
            page1_path=page1_path,
            initial_cursor="cursor-2",
            output_path=output_path,
            checkpoint_path=checkpoint_path,
            countries=["US"],
            since="2018-01-01",
            until="2018-12-31",
            http_client=http_client,
            sleep_seconds=0,
            retries=1,
            sort_output=True,
        )

    assert checkpoint_path.read_text().strip() == "cursor-2"
    saved = pd.read_csv(output_path)
    assert list(saved["event_des"]) == ["U.S. Nonfarm Payrolls"]


def _payload(event_name: str, event_id: int, occurrence_time: str) -> dict[str, object]:
    return {
        "events": [
            {
                "event_id": event_id,
                "country_id": 5,
                "category": "employment",
                "importance": "high",
                "long_name": event_name,
            }
        ],
        "occurrences": [
            {
                "event_id": event_id,
                "occurrence_time": occurrence_time,
                "actual": 1,
                "forecast": 2,
                "previous": 3,
                "unit": "%",
            }
        ],
        "next_page_cursor": None,
    }
