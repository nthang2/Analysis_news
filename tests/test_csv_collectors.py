from pathlib import Path

import pytest

from app.collectors.csv_news_collector import CSVNewsCollector
from app.collectors.csv_price_collector import CSVPriceCollector


def test_price_collector_does_not_create_sample_when_file_is_missing(tmp_path: Path) -> None:
    price_path = tmp_path / "price_1m.csv"

    with pytest.raises(FileNotFoundError, match="Price CSV not found"):
        CSVPriceCollector(price_path).collect()

    assert not price_path.exists()


def test_news_collector_does_not_create_sample_when_file_is_missing(tmp_path: Path) -> None:
    news_path = tmp_path / "news_events.csv"

    with pytest.raises(FileNotFoundError, match="News CSV not found"):
        CSVNewsCollector(news_path).collect()

    assert not news_path.exists()
