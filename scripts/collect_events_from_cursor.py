from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.collectors.economic_calendar_collector import (
    CurlHttpClient,
    EconomicCalendarCollector,
    EconomicCalendarFetchError,
)


API_URL = "https://endpoints.investing.com/pd-instruments/v1/calendars/economic/events/occurrences"
DONE_CHECKPOINT = "DONE"
DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Origin": "https://www.investing.com",
    "Referer": "https://www.investing.com/economic-calendar/",
}


@dataclass(frozen=True)
class CursorCollectionResult:
    rows_written: int
    pages_written: int
    next_cursor: str | None
    last_datetime: str | None


def collect_from_cursor(
    page1_path: Path,
    initial_cursor: str,
    output_path: Path,
    checkpoint_path: Path | None = None,
    countries: list[str] | None = None,
    since: str = "2018-01-01",
    until: str | None = None,
    importance: int = 3,
    labeling_output_path: Path | None = None,
    http_client: Any | None = None,
    sleep_seconds: float = 1.0,
    retries: int = 5,
    retry_sleep_seconds: float = 2.0,
    timeout: int = 30,
    sort_output: bool = True,
) -> CursorCollectionResult:
    checkpoint_path = checkpoint_path or Path(f"{output_path}.cursor")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    if labeling_output_path:
        labeling_output_path.parent.mkdir(parents=True, exist_ok=True)

    collector = EconomicCalendarCollector(
        since=since,
        until=until,
        countries=countries or ["US"],
        importance=importance,
        output_path=output_path,
        labeling_output_path=labeling_output_path,
        http_client=http_client or CurlHttpClient(),
        sleep_seconds=0,
    )
    start = collector._date_boundary(since)
    end = collector._date_boundary(until) if until else collector._date_boundary(pd.Timestamp.utcnow())
    existing_keys = collector._existing_keys()

    rows_written = 0
    pages_written = 0
    last_datetime = collector._last_saved_datetime()

    page1_payload = _load_payload(page1_path)
    page_rows, page_last_datetime = _append_payload_page(
        collector=collector,
        payload=page1_payload,
        start=start,
        end=end,
        existing_keys=existing_keys,
    )
    rows_written += page_rows
    pages_written += 1
    last_datetime = page_last_datetime or last_datetime
    print(f"page 1 supplied: appended={page_rows} total_appended={rows_written}", flush=True)

    cursor = _read_checkpoint(checkpoint_path) or initial_cursor
    if cursor == DONE_CHECKPOINT:
        return CursorCollectionResult(
            rows_written=rows_written,
            pages_written=pages_written,
            next_cursor=None,
            last_datetime=last_datetime,
        )

    page_number = 2
    while cursor:
        _write_checkpoint(checkpoint_path, cursor)
        payload = _fetch_page_with_retries(
            collector=collector,
            start=start,
            end=end,
            cursor=cursor,
            retries=retries,
            retry_sleep_seconds=retry_sleep_seconds,
            timeout=timeout,
            page_number=page_number,
        )
        page_rows, page_last_datetime = _append_payload_page(
            collector=collector,
            payload=payload,
            start=start,
            end=end,
            existing_keys=existing_keys,
        )
        rows_written += page_rows
        pages_written += 1
        last_datetime = page_last_datetime or last_datetime
        cursor = payload.get("next_page_cursor")
        if cursor:
            _write_checkpoint(checkpoint_path, str(cursor))
        else:
            _write_checkpoint(checkpoint_path, DONE_CHECKPOINT)
        print(
            f"page {page_number}: appended={page_rows} total_appended={rows_written} next_cursor={cursor or ''}",
            flush=True,
        )
        page_number += 1
        if cursor and sleep_seconds > 0:
            time.sleep(sleep_seconds)

    if sort_output:
        _sort_event_csv(output_path)
        if labeling_output_path:
            _sort_event_csv(labeling_output_path)

    return CursorCollectionResult(
        rows_written=rows_written,
        pages_written=pages_written,
        next_cursor=None,
        last_datetime=last_datetime,
    )


def _fetch_page_with_retries(
    collector: EconomicCalendarCollector,
    start: pd.Timestamp,
    end: pd.Timestamp,
    cursor: str,
    retries: int,
    retry_sleep_seconds: float,
    timeout: int,
    page_number: int,
) -> dict[str, Any]:
    params = {
        "domain_id": 1,
        "limit": 200,
        "start_date": _api_datetime_utc(start, start_of_day=True),
        "end_date": _api_datetime_utc(end, start_of_day=False),
        "country_ids": ",".join(collector._country_ids()),
        "importance": collector._api_importance(),
        "cursor": cursor,
    }
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            response = collector.http_client.get(
                API_URL,
                params=params,
                headers=DEFAULT_HEADERS,
                timeout=timeout,
            )
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise EconomicCalendarFetchError("Investing.com returned an invalid economic calendar payload.")
            return payload
        except Exception as exc:
            last_error = exc
            print(f"page {page_number}: attempt {attempt} failed: {exc}", flush=True)
            if attempt < retries and retry_sleep_seconds > 0:
                time.sleep(retry_sleep_seconds * attempt)
    if isinstance(last_error, EconomicCalendarFetchError):
        raise last_error
    raise EconomicCalendarFetchError(f"Failed to fetch page {page_number}: {last_error}")


def _append_payload_page(
    collector: EconomicCalendarCollector,
    payload: dict[str, Any],
    start: pd.Timestamp,
    end: pd.Timestamp,
    existing_keys: set[tuple[str, str, str]],
) -> tuple[int, str | None]:
    rows = collector._payload_to_rows(payload)
    df = collector._rows_to_dataframe(rows, start, end, existing_keys)
    if df.empty:
        return 0, None
    collector._append_dataframe(collector.output_path, df)
    if collector.labeling_output_path:
        collector._append_labeling_dataframe(df)
    existing_keys.update(collector._row_key(row) for row in df.to_dict(orient="records"))
    return len(df), str(df["datetime"].iloc[-1])


def _sort_event_csv(path: Path) -> None:
    if not path.exists() or path.stat().st_size == 0:
        return
    df = pd.read_csv(path)
    if df.empty or "datetime" not in df.columns:
        return
    sort_columns = [column for column in ("datetime", "country", "event_type", "event_des") if column in df.columns]
    df = df.drop_duplicates(subset=["datetime", "country", "event_des"], keep="last")
    df = df.sort_values(sort_columns).reset_index(drop=True)
    df.to_csv(path, index=False)


def _load_payload(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise EconomicCalendarFetchError(f"Invalid page payload: {path}")
    return payload


def _read_checkpoint(path: Path) -> str | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    value = path.read_text().strip()
    return value or None


def _write_checkpoint(path: Path, cursor: str) -> None:
    path.write_text(f"{cursor}\n")


def _api_datetime_utc(value: pd.Timestamp, start_of_day: bool) -> str:
    time_part = "00:00:00.000" if start_of_day else "23:59:59.999"
    return f"{value.strftime('%Y-%m-%d')}T{time_part}Z"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="collect-events-from-cursor",
        description="Stream Investing.com economic events from a supplied page-1 payload and page-2 cursor.",
    )
    parser.add_argument("--page1", type=Path, required=True)
    parser.add_argument("--cursor", required=True)
    parser.add_argument("--output", type=Path, default=Path("data/raw/economic_events.csv"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--labeling-output", type=Path, default=None)
    parser.add_argument("--countries", nargs="+", default=["US"])
    parser.add_argument("--since", default="2018-01-01")
    parser.add_argument("--until", default=None)
    parser.add_argument("--importance", type=int, default=3)
    parser.add_argument("--sleep-seconds", type=float, default=1.0)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--retry-sleep-seconds", type=float, default=2.0)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--no-sort-output", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = collect_from_cursor(
        page1_path=args.page1,
        initial_cursor=args.cursor,
        output_path=args.output,
        checkpoint_path=args.checkpoint,
        countries=args.countries,
        since=args.since,
        until=args.until,
        importance=args.importance,
        labeling_output_path=args.labeling_output,
        sleep_seconds=args.sleep_seconds,
        retries=args.retries,
        retry_sleep_seconds=args.retry_sleep_seconds,
        timeout=args.timeout,
        sort_output=not args.no_sort_output,
    )
    print(f"rows_written={result.rows_written}")
    print(f"pages_written={result.pages_written}")
    print(f"next_cursor={result.next_cursor or ''}")
    print(f"last_datetime={result.last_datetime or ''}")


if __name__ == "__main__":
    main()
