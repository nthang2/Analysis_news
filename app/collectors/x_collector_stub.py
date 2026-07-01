import pandas as pd

from app.collectors.base import DataCollector


class XCollectorStub(DataCollector):
    """Stub for a future X/Twitter-like news source integration."""

    def collect(self) -> pd.DataFrame:
        return pd.DataFrame()
