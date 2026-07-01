from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
import time
from typing import Any
from urllib.parse import urlencode

import pandas as pd

from app.collectors.base import DataCollector


@dataclass(frozen=True)
class EconomicCalendarResult:
    output_path: Path
    labeling_output_path: Path | None
    rows_written: int
    last_datetime: str | None


@dataclass(frozen=True)
class EventClassification:
    category: str
    event_type: str


class EconomicCalendarFetchError(RuntimeError):
    pass


class EconomicCalendarCollector(DataCollector):
    columns = [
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
    label_columns = ["sentiment_score", "impact", "action"]

    country_id_map = {
        "US": "5",
        "JP": "35",
        "EU": "72",
        "EU Zone": "72",
    }
    country_by_id = {
        5: "US",
        35: "JP",
        72: "EU Zone",
    }
    country_name_map = {
        "United States": "US",
        "US": "US",
        "Japan": "JP",
        "JP": "JP",
        "Euro Zone": "EU Zone",
        "EU Zone": "EU Zone",
        "European Union": "EU Zone",
    }

    def __init__(
        self,
        since: str,
        output_path: Path,
        until: str | None = None,
        countries: list[str] | None = None,
        importance: int = 3,
        labeling_output_path: Path | None = None,
        http_client: Any | None = None,
        chunk_months: int = 1,
        sleep_seconds: float = 1.0,
        overwrite: bool = False,
    ) -> None:
        self.since = since
        self.until = until
        self.countries = countries or ["US", "JP", "EU Zone"]
        self.importance = importance
        self.output_path = output_path
        self.labeling_output_path = labeling_output_path
        self.http_client = http_client or self._make_http_client()
        self.chunk_months = chunk_months
        self.sleep_seconds = sleep_seconds
        self.overwrite = overwrite

    def collect(self) -> EconomicCalendarResult:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        if self.labeling_output_path:
            self.labeling_output_path.parent.mkdir(parents=True, exist_ok=True)
        if self.overwrite:
            self._unlink_if_exists(self.output_path)
            if self.labeling_output_path:
                self._unlink_if_exists(self.labeling_output_path)

        since = self._date_boundary(self.since)
        until = self._date_boundary(self.until) if self.until else self._date_boundary(pd.Timestamp.utcnow())
        existing_keys = self._existing_keys()
        rows_written = 0
        last_datetime = self._last_saved_datetime()
        cursor = None

        while True:
            payload = self._fetch_page(since, until, cursor)
            rows = self._payload_to_rows(payload)
            df = self._rows_to_dataframe(rows, since, until, existing_keys)
            if not df.empty:
                self._append_dataframe(self.output_path, df)
                if self.labeling_output_path:
                    self._append_labeling_dataframe(df)
                rows_written += len(df)
                last_datetime = str(df["datetime"].iloc[-1])
                existing_keys.update(self._row_key(row) for row in df.to_dict(orient="records"))
                print(
                    f"Downloaded economic events through {last_datetime}; "
                    f"appended={len(df)} total_appended={rows_written}"
                )
            cursor = payload.get("next_page_cursor")
            if not cursor:
                break
            self._sleep()

        return EconomicCalendarResult(
            output_path=self.output_path,
            labeling_output_path=self.labeling_output_path,
            rows_written=rows_written,
            last_datetime=last_datetime,
        )

    def _fetch_page(
        self,
        start: pd.Timestamp,
        end: pd.Timestamp,
        cursor: str | None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "domain_id": 1,
            "limit": 200,
            "start_date": self._api_datetime(start, start_of_day=True),
            "end_date": self._api_datetime(end, start_of_day=False),
            "country_ids": ",".join(self._country_ids()),
            "importance": self._api_importance(),
            "cursor": cursor,
        }
        try:
            response = self.http_client.get(
                "https://endpoints.investing.com/pd-instruments/v1/calendars/economic/events/occurrences",
                params=params,
                headers={
                    "User-Agent": (
                        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0 Safari/537.36"
                    ),
                    "Accept": "application/json",
                    "Accept-Language": "en-US,en;q=0.9",
                    "Origin": "https://www.investing.com",
                    "Referer": "https://www.investing.com/economic-calendar/",
                },
                timeout=30,
            )
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:
            raise EconomicCalendarFetchError(
                "Investing.com request failed. The site may be blocking this network/session; "
                "try running again later or from a normal browser network."
            ) from exc
        if not isinstance(payload, dict):
            raise EconomicCalendarFetchError("Investing.com returned an invalid economic calendar payload.")
        return payload

    def _api_importance(self) -> str:
        if self.importance == 3:
            return "high"
        if self.importance == 2:
            return "medium"
        if self.importance == 1:
            return "low"
        return str(self.importance)

    @staticmethod
    def _api_datetime(value: pd.Timestamp, start_of_day: bool) -> str:
        time_part = "00:00:00.000" if start_of_day else "23:59:59.999"
        return f"{value.strftime('%Y-%m-%d')}T{time_part}+07:00"

    def _country_ids(self) -> list[str]:
        ids = []
        for country in self.countries:
            if country not in self.country_id_map:
                raise ValueError(f"Unsupported country: {country}")
            ids.append(self.country_id_map[country])
        return ids

    def _payload_to_rows(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        events = {
            int(event["event_id"]): event
            for event in payload.get("events", [])
            if isinstance(event, dict) and event.get("event_id") is not None
        }
        rows = []
        for occurrence in payload.get("occurrences", []):
            if not isinstance(occurrence, dict):
                continue
            event = events.get(int(occurrence.get("event_id", -1)))
            if event is None:
                continue
            rows.append(self._occurrence_to_row(event, occurrence))
        return rows

    def _occurrence_to_row(self, event: dict[str, Any], occurrence: dict[str, Any]) -> dict[str, Any]:
        unit = occurrence.get("unit")
        return {
            "datetime": occurrence.get("occurrence_time", ""),
            "country": self.country_by_id.get(int(event.get("country_id", 0)), ""),
            "category": event.get("category", ""),
            "importance": 3 if event.get("importance") == "high" else 0,
            "event_des": self._event_description(event),
            "actual": self._format_value(occurrence.get("actual"), unit),
            "forecast": self._format_value(occurrence.get("forecast"), unit),
            "previous": self._format_value(occurrence.get("previous"), unit),
        }

    @staticmethod
    def _event_description(event: dict[str, Any]) -> str:
        for key in ("long_name", "event_translated", "short_name", "event_meta_title"):
            value = event.get(key)
            if value:
                return str(value)
        return "Economic Event"

    def _rows_to_dataframe(
        self,
        rows: list[dict[str, Any]],
        since: pd.Timestamp,
        until: pd.Timestamp,
        existing_keys: set[tuple[str, str, str]],
    ) -> pd.DataFrame:
        normalized = []
        allowed_countries = {self._normalize_country(country) for country in self.countries}
        for row in rows:
            timestamp = self._parse_datetime(str(row.get("datetime", "")))
            if timestamp is None or timestamp < since or timestamp > until + pd.Timedelta(days=1):
                continue
            country = self._normalize_country(str(row.get("country", "")))
            if country not in allowed_countries:
                continue
            importance = int(row.get("importance") or 0)
            if importance != self.importance:
                continue

            event_des = self._clean_text(str(row.get("event_des", "")))
            classification = self.classify_event(event_des)
            item = {
                "datetime": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "country": country,
                "category": classification.category,
                "event_type": classification.event_type,
                "event_des": event_des,
                "importance": importance,
                "actual": self._empty_dash(row.get("actual")),
                "forecast": self._empty_dash(row.get("forecast")),
                "previous": self._empty_dash(row.get("previous")),
            }
            key = self._row_key(item)
            if key in existing_keys:
                continue
            normalized.append(item)

        if not normalized:
            return pd.DataFrame(columns=self.columns)
        return pd.DataFrame(normalized, columns=self.columns).sort_values("datetime").reset_index(drop=True)

    @classmethod
    def classify_event(cls, event_des: str) -> EventClassification:
        text = cls._clean_text(event_des).lower()
        rules = [
            (r"\bfed\b.*interest rate|federal funds|fed interest rate", "monetary_policy", "FED RATE"),
            (r"\becb\b.*press conference|european central bank press conference", "monetary_policy", "ECB PRESS CONFERENCE"),
            (r"\becb\b.*interest rate|ecb interest rate|deposit facility|eurozone interest rate", "monetary_policy", "ECB RATE"),
            (r"\bboj\b.*interest rate|bank of japan.*rate", "monetary_policy", "BOJ RATE"),
            (r"\bfomc\b.*minutes|fed minutes", "monetary_policy", "FED MINUTES"),
            (r"\bfomc\b|fed chair|powell", "monetary_policy", "FED"),
            (r"nonfarm payrolls|nfp", "labor", "NFP"),
            (r"\bjolts\b", "labor", "JOLTS"),
            (r"\badp\b.*employment", "labor", "ADP EMPLOYMENT"),
            (r"unemployment rate", "labor", "UNEMPLOYMENT"),
            (r"jobless claims", "labor", "JOBLESS CLAIMS"),
            (r"average hourly earnings", "labor", "WAGES"),
            (r"core cpi", "inflation", "CORE CPI"),
            (r"\bcpi\b|consumer price index|inflation rate", "inflation", "CPI"),
            (r"\bpce\b", "inflation", "PCE"),
            (r"\bppi\b|producer price", "inflation", "PPI"),
            (r"\bgdp\b", "growth", "GDP"),
            (r"\bpmi\b|ism", "business_survey", "PMI"),
            (r"retail sales", "consumption", "RETAIL SALES"),
            (r"trade balance", "trade", "TRADE BALANCE"),
            (r"industrial production", "production", "INDUSTRIAL PRODUCTION"),
        ]
        for pattern, category, event_type in rules:
            if re.search(pattern, text):
                return EventClassification(category=category, event_type=event_type)

        fallback = re.sub(r"\([^)]*\)", "", cls._clean_text(event_des))
        fallback = re.sub(r"[^A-Za-z0-9 ]+", " ", fallback)
        fallback = re.sub(r"\s+", " ", fallback).strip().upper()
        return EventClassification(category="macro", event_type=fallback[:60] or "MACRO EVENT")

    def _append_dataframe(self, output_path: Path, df: pd.DataFrame) -> None:
        write_header = not output_path.exists() or output_path.stat().st_size == 0
        df.to_csv(output_path, mode="a", header=write_header, index=False)

    def _append_labeling_dataframe(self, df: pd.DataFrame) -> None:
        if self.labeling_output_path is None:
            return
        labeling_df = df.copy()
        for column in self.label_columns:
            labeling_df[column] = ""
        self._append_dataframe(self.labeling_output_path, labeling_df)

    def _existing_keys(self) -> set[tuple[str, str, str]]:
        if not self.output_path.exists() or self.output_path.stat().st_size == 0:
            return set()
        df = pd.read_csv(self.output_path)
        if df.empty:
            return set()
        return {self._row_key(row) for row in df.to_dict(orient="records")}

    def _last_saved_datetime(self) -> str | None:
        if not self.output_path.exists() or self.output_path.stat().st_size == 0:
            return None
        df = pd.read_csv(self.output_path, usecols=["datetime"])
        if df.empty:
            return None
        return str(df["datetime"].iloc[-1])

    def _sleep(self) -> None:
        if self.sleep_seconds > 0:
            time.sleep(self.sleep_seconds)

    @classmethod
    def _normalize_country(cls, country: str) -> str:
        clean = cls._clean_text(country)
        return cls.country_name_map.get(clean, clean)

    @staticmethod
    def _parse_datetime(value: str) -> pd.Timestamp | None:
        clean = value.strip()
        if not clean:
            return None
        timestamp = pd.Timestamp(clean)
        if pd.isna(timestamp):
            return None
        return EconomicCalendarCollector._to_timezone_naive(timestamp)

    @staticmethod
    def _date_boundary(value: str | pd.Timestamp) -> pd.Timestamp:
        return EconomicCalendarCollector._to_timezone_naive(pd.Timestamp(value)).normalize()

    @staticmethod
    def _to_timezone_naive(timestamp: pd.Timestamp) -> pd.Timestamp:
        return timestamp.tz_localize(None) if timestamp.tzinfo else timestamp

    @staticmethod
    def _row_key(row: dict[str, Any]) -> tuple[str, str, str]:
        return (str(row["datetime"]), str(row["country"]), str(row["event_des"]))

    @staticmethod
    def _empty_dash(value: Any) -> str:
        clean = EconomicCalendarCollector._clean_text("" if value is None else str(value))
        return "" if clean == "-" else clean

    @staticmethod
    def _format_value(value: Any, unit: Any) -> str:
        if value is None:
            return ""
        clean_value = EconomicCalendarCollector._clean_text(str(value))
        clean_unit = EconomicCalendarCollector._clean_text("" if unit is None else str(unit))
        return f"{clean_value}{clean_unit}" if clean_unit else clean_value

    @staticmethod
    def _clean_text(value: str) -> str:
        return re.sub(r"\s+", " ", value).strip()

    @staticmethod
    def _unlink_if_exists(path: Path) -> None:
        if path.exists():
            path.unlink()

    @staticmethod
    def _make_http_client() -> Any:
        return CurlHttpClient()


class CurlResponse:
    def __init__(self, body: str) -> None:
        self.body = body

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return json.loads(self.body)


class CurlHttpClient:
    def get(
        self,
        url: str,
        params: dict[str, Any],
        headers: dict[str, str],
        timeout: int,
    ) -> CurlResponse:
        filtered_params = {key: value for key, value in params.items() if value is not None}
        query = urlencode(filtered_params, safe=",")
        command = [
            "curl",
            "-sS",
            "-L",
            "--fail",
            "--max-time",
            str(timeout),
        ]
        for key, value in headers.items():
            command.extend(["-H", f"{key}: {value}"])
        command.append(f"{url}?{query}")
        try:
            completed = subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
            )
        except FileNotFoundError as exc:
            raise EconomicCalendarFetchError("curl is required for collect-economic-events.") from exc
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or exc.stdout or "").strip()
            raise EconomicCalendarFetchError(
                f"Investing.com request failed via curl: {detail}"
            ) from exc
        return CurlResponse(completed.stdout)
