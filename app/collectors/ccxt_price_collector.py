from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import re
import time

import pandas as pd

from app.collectors.base import DataCollector


ExchangeFactory = Callable[[str], object]


@dataclass(frozen=True)
class PriceCollectionResult:
    output_path: Path
    rows_written: int
    last_datetime: str | None


class CCXTPriceCollector(DataCollector):
    columns = ["datetime", "open", "high", "low", "close", "volume"]

    def __init__(
        self,
        exchange_id: str,
        symbol: str,
        timeframe: str,
        since: str,
        output_path: Path,
        until: str | None = None,
        limit: int = 1000,
        exchange_factory: ExchangeFactory | None = None,
        sleep_seconds: float | None = None,
        overwrite: bool = False,
        backfill: bool = False,
        progress: bool = True,
    ) -> None:
        self.exchange_id = exchange_id
        self.symbol = symbol
        self.timeframe = timeframe
        self.since = since
        self.until = until
        self.output_path = output_path
        self.limit = limit
        self.exchange_factory = exchange_factory or self._make_ccxt_exchange
        self.sleep_seconds = sleep_seconds
        self.overwrite = overwrite
        self.backfill = backfill
        self.progress = progress

    def collect(self) -> PriceCollectionResult:
        exchange = self.exchange_factory(self.exchange_id)
        since_ms = self._timestamp_ms(self.since)
        until_ms = self._timestamp_ms(self.until) if self.until else None
        timeframe_ms = self._timeframe_to_ms(self.timeframe)
        rows_written = 0
        last_datetime = None

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        if self.overwrite and self.output_path.exists():
            self.output_path.unlink()

        if self.backfill and self.output_path.exists() and self.output_path.stat().st_size > 0:
            return self._collect_backfill(exchange, since_ms, until_ms, timeframe_ms)

        last_saved_ms = self._last_saved_timestamp_ms()
        if last_saved_ms is not None:
            since_ms = max(since_ms, last_saved_ms + timeframe_ms)

        while True:
            if until_ms is not None and since_ms >= until_ms:
                break

            batch = exchange.fetch_ohlcv(
                self.symbol,
                self.timeframe,
                since=since_ms,
                limit=self.limit,
            )
            if not batch:
                break

            batch_df = self._to_dataframe(batch, until_ms, last_saved_ms)
            if not batch_df.empty:
                self._append_dataframe(batch_df)
                rows_written += len(batch_df)
                last_datetime = str(batch_df["datetime"].iloc[-1])
                last_saved_ms = self._timestamp_ms(last_datetime)
                if self.progress:
                    print(
                        f"Downloaded until {last_datetime}; "
                        f"appended={len(batch_df)} total_appended={rows_written}"
                    )

            last_ts = int(batch[-1][0])
            next_since_ms = last_ts + timeframe_ms
            if next_since_ms <= since_ms:
                next_since_ms = last_ts + 1
            since_ms = next_since_ms
            self._sleep(exchange)

        if last_datetime is None and last_saved_ms is not None:
            last_datetime = self._datetime_string(last_saved_ms)
        return PriceCollectionResult(
            output_path=self.output_path,
            rows_written=rows_written,
            last_datetime=last_datetime,
        )

    def _collect_backfill(
        self,
        exchange: object,
        since_ms: int,
        until_ms: int | None,
        timeframe_ms: int,
    ) -> PriceCollectionResult:
        first_saved_ms = self._first_saved_timestamp_ms()
        if first_saved_ms is None:
            return PriceCollectionResult(
                output_path=self.output_path,
                rows_written=0,
                last_datetime=None,
            )

        backfill_until_ms = first_saved_ms if until_ms is None else min(until_ms, first_saved_ms)
        if since_ms >= backfill_until_ms:
            return PriceCollectionResult(
                output_path=self.output_path,
                rows_written=0,
                last_datetime=self._last_saved_datetime(),
            )

        batches = []
        cursor_ms = since_ms
        total_downloaded = 0
        while cursor_ms < backfill_until_ms:
            batch = exchange.fetch_ohlcv(
                self.symbol,
                self.timeframe,
                since=cursor_ms,
                limit=self.limit,
            )
            if not batch:
                break

            batch_df = self._to_dataframe(batch, backfill_until_ms, None)
            if not batch_df.empty:
                batches.append(batch_df)
                total_downloaded += len(batch_df)
                if self.progress:
                    print(
                        f"Downloaded backfill until {batch_df['datetime'].iloc[-1]}; "
                        f"downloaded={len(batch_df)} total_downloaded={total_downloaded}"
                    )

            last_ts = int(batch[-1][0])
            next_cursor_ms = last_ts + timeframe_ms
            if next_cursor_ms <= cursor_ms:
                next_cursor_ms = last_ts + 1
            cursor_ms = next_cursor_ms

            if cursor_ms >= backfill_until_ms:
                break
            self._sleep(exchange)

        if not batches:
            return PriceCollectionResult(
                output_path=self.output_path,
                rows_written=0,
                last_datetime=self._last_saved_datetime(),
            )

        backfill_df = pd.concat(batches, ignore_index=True)
        rows_written = self._merge_backfill_dataframe(backfill_df)
        return PriceCollectionResult(
            output_path=self.output_path,
            rows_written=rows_written,
            last_datetime=self._last_saved_datetime(),
        )

    def _to_dataframe(
        self,
        rows: list[list[float]],
        until_ms: int | None,
        min_timestamp_ms: int | None,
    ) -> pd.DataFrame:
        if not rows:
            return pd.DataFrame(columns=self.columns)

        df = pd.DataFrame(
            rows,
            columns=["timestamp", "open", "high", "low", "close", "volume"],
        )
        df["timestamp"] = df["timestamp"].astype("int64")
        if until_ms is not None:
            df = df[df["timestamp"] < until_ms]
        if min_timestamp_ms is not None:
            df = df[df["timestamp"] > min_timestamp_ms]
        df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
        df["datetime"] = df["timestamp"].map(self._datetime_string)
        return df[self.columns].reset_index(drop=True)

    def _append_dataframe(self, df: pd.DataFrame) -> None:
        write_header = not self.output_path.exists() or self.output_path.stat().st_size == 0
        df.to_csv(self.output_path, mode="a", header=write_header, index=False)

    def _merge_backfill_dataframe(self, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        existing = pd.read_csv(self.output_path)
        existing_datetimes = set(existing["datetime"].astype(str))
        new_df = df.drop_duplicates(subset=["datetime"]).sort_values("datetime")
        rows_written = sum(str(value) not in existing_datetimes for value in new_df["datetime"])
        merged = pd.concat([new_df, existing], ignore_index=True)
        merged = merged.drop_duplicates(subset=["datetime"], keep="last").sort_values("datetime")
        merged = merged[self.columns].reset_index(drop=True)
        merged.to_csv(self.output_path, index=False)
        return rows_written

    def _last_saved_timestamp_ms(self) -> int | None:
        if not self.output_path.exists() or self.output_path.stat().st_size == 0:
            return None

        last_line = self._read_last_non_empty_line()
        if not last_line or last_line.startswith("datetime,"):
            return None
        datetime_value = last_line.split(",", maxsplit=1)[0]
        return self._timestamp_ms(datetime_value)

    def _first_saved_timestamp_ms(self) -> int | None:
        if not self.output_path.exists() or self.output_path.stat().st_size == 0:
            return None
        df = pd.read_csv(self.output_path, usecols=["datetime"], nrows=1)
        if df.empty:
            return None
        return self._timestamp_ms(str(df["datetime"].iloc[0]))

    def _last_saved_datetime(self) -> str | None:
        last_saved_ms = self._last_saved_timestamp_ms()
        if last_saved_ms is None:
            return None
        return self._datetime_string(last_saved_ms)

    def _read_last_non_empty_line(self) -> str | None:
        with self.output_path.open("rb") as file:
            file.seek(0, 2)
            position = file.tell()
            buffer = b""

            while position > 0:
                read_size = min(4096, position)
                position -= read_size
                file.seek(position)
                buffer = file.read(read_size) + buffer
                lines = [line for line in buffer.splitlines() if line.strip()]
                if len(lines) >= 2 or position == 0:
                    return lines[-1].decode("utf-8") if lines else None
        return None

    def _sleep(self, exchange: object) -> None:
        if self.sleep_seconds == 0:
            return
        if self.sleep_seconds is not None:
            time.sleep(self.sleep_seconds)
            return
        rate_limit_ms = getattr(exchange, "rateLimit", 0) or 0
        if rate_limit_ms > 0:
            time.sleep(rate_limit_ms / 1000)

    @staticmethod
    def _datetime_string(timestamp_ms: int) -> str:
        return pd.Timestamp(timestamp_ms, unit="ms", tz="UTC").strftime("%Y-%m-%d %H:%M:%S")

    @staticmethod
    def _timestamp_ms(value: str) -> int:
        timestamp = pd.Timestamp(value)
        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize("UTC")
        else:
            timestamp = timestamp.tz_convert("UTC")
        return int(timestamp.timestamp() * 1000)

    @staticmethod
    def _timeframe_to_ms(timeframe: str) -> int:
        match = re.fullmatch(r"(\d+)([mhdw])", timeframe)
        if not match:
            raise ValueError(f"Unsupported timeframe: {timeframe}")

        amount = int(match.group(1))
        unit = match.group(2)
        multipliers = {
            "m": 60 * 1000,
            "h": 60 * 60 * 1000,
            "d": 24 * 60 * 60 * 1000,
            "w": 7 * 24 * 60 * 60 * 1000,
        }
        return amount * multipliers[unit]

    @staticmethod
    def _make_ccxt_exchange(exchange_id: str) -> object:
        try:
            import ccxt
        except ImportError as exc:
            raise ImportError(
                "ccxt is required for collect-prices. Install dependencies with "
                "`.venv/bin/python -m pip install -r requirements.txt`."
            ) from exc

        exchange_class = getattr(ccxt, exchange_id)
        return exchange_class({"enableRateLimit": True})
