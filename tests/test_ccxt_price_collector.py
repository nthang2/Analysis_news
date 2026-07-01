from pathlib import Path

import pandas as pd

from app.collectors.ccxt_price_collector import CCXTPriceCollector


class FakeExchange:
    def __init__(self, output_path: Path | None = None) -> None:
        self.rateLimit = 0
        self.enableRateLimit = False
        self.calls: list[tuple[str, str, int | None, int]] = []
        self.output_path = output_path
        self.batches = [
            [
                [1640995200000, 100.0, 101.0, 99.0, 100.5, 10.0],
                [1640995260000, 100.5, 102.0, 100.0, 101.0, 11.0],
            ],
            [
                [1640995260000, 100.5, 102.0, 100.0, 101.0, 11.0],
                [1640995320000, 101.0, 103.0, 100.5, 102.0, 12.0],
            ],
            [],
        ]

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        since: int | None = None,
        limit: int = 1000,
    ) -> list[list[float]]:
        self.calls.append((symbol, timeframe, since, limit))
        if len(self.calls) == 2 and self.output_path is not None:
            saved = pd.read_csv(self.output_path)
            assert list(saved["datetime"]) == [
                "2022-01-01 00:00:00",
                "2022-01-01 00:01:00",
            ]
        return self.batches.pop(0)


def test_ccxt_price_collector_appends_each_batch_to_csv(tmp_path: Path) -> None:
    output_path = tmp_path / "price_1m.csv"
    exchange = FakeExchange(output_path)
    collector = CCXTPriceCollector(
        exchange_id="binance",
        symbol="BTC/USDT",
        timeframe="1m",
        since="2022-01-01",
        output_path=output_path,
        limit=2,
        exchange_factory=lambda _exchange_id: exchange,
        sleep_seconds=0,
    )

    result = collector.collect()

    assert exchange.calls == [
        ("BTC/USDT", "1m", 1640995200000, 2),
        ("BTC/USDT", "1m", 1640995320000, 2),
        ("BTC/USDT", "1m", 1640995380000, 2),
    ]
    assert result.rows_written == 3
    assert result.last_datetime == "2022-01-01 00:02:00"

    saved = pd.read_csv(output_path)
    assert list(saved.columns) == ["datetime", "open", "high", "low", "close", "volume"]
    assert list(saved["datetime"]) == [
        "2022-01-01 00:00:00",
        "2022-01-01 00:01:00",
        "2022-01-01 00:02:00",
    ]
    assert list(saved["close"]) == [100.5, 101.0, 102.0]


def test_ccxt_price_collector_resumes_from_existing_csv(tmp_path: Path) -> None:
    output_path = tmp_path / "price_1m.csv"
    pd.DataFrame(
        [
            {
                "datetime": "2022-01-01 00:00:00",
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.5,
                "volume": 10.0,
            }
        ]
    ).to_csv(output_path, index=False)
    exchange = FakeExchange()
    collector = CCXTPriceCollector(
        exchange_id="binance",
        symbol="BTC/USDT",
        timeframe="1m",
        since="2022-01-01",
        output_path=output_path,
        limit=2,
        exchange_factory=lambda _exchange_id: exchange,
        sleep_seconds=0,
    )

    result = collector.collect()

    assert exchange.calls[0] == ("BTC/USDT", "1m", 1640995260000, 2)
    assert result.rows_written == 2

    saved = pd.read_csv(output_path)
    assert list(saved["datetime"]) == [
        "2022-01-01 00:00:00",
        "2022-01-01 00:01:00",
        "2022-01-01 00:02:00",
    ]


def test_ccxt_price_collector_backfills_before_first_existing_row(tmp_path: Path) -> None:
    output_path = tmp_path / "price_1m.csv"
    pd.DataFrame(
        [
            {
                "datetime": "2022-01-01 00:02:00",
                "open": 102.0,
                "high": 104.0,
                "low": 101.0,
                "close": 103.0,
                "volume": 13.0,
            },
            {
                "datetime": "2022-01-01 00:03:00",
                "open": 103.0,
                "high": 105.0,
                "low": 102.0,
                "close": 104.0,
                "volume": 14.0,
            },
        ]
    ).to_csv(output_path, index=False)

    class BackfillExchange:
        rateLimit = 0

        def __init__(self) -> None:
            self.calls = []
            self.batches = [
                [
                    [1640995200000, 100.0, 101.0, 99.0, 100.5, 10.0],
                    [1640995260000, 100.5, 102.0, 100.0, 101.0, 11.0],
                ],
                [
                    [1640995320000, 101.0, 103.0, 100.5, 102.0, 12.0],
                ],
            ]

        def fetch_ohlcv(self, symbol: str, timeframe: str, since: int | None = None, limit: int = 1000):
            self.calls.append((symbol, timeframe, since, limit))
            return self.batches.pop(0)

    exchange = BackfillExchange()
    collector = CCXTPriceCollector(
        exchange_id="binance",
        symbol="BTC/USDT",
        timeframe="1m",
        since="2022-01-01 00:00:00",
        until="2022-01-01 00:05:00",
        output_path=output_path,
        limit=2,
        exchange_factory=lambda _exchange_id: exchange,
        sleep_seconds=0,
        backfill=True,
    )

    result = collector.collect()

    assert exchange.calls == [
        ("BTC/USDT", "1m", 1640995200000, 2),
    ]
    assert result.rows_written == 2
    assert result.last_datetime == "2022-01-01 00:03:00"
    saved = pd.read_csv(output_path)
    assert list(saved["datetime"]) == [
        "2022-01-01 00:00:00",
        "2022-01-01 00:01:00",
        "2022-01-01 00:02:00",
        "2022-01-01 00:03:00",
    ]
    assert list(saved["close"]) == [100.5, 101.0, 103.0, 104.0]
