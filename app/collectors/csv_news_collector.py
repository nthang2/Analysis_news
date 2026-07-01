from pathlib import Path

import pandas as pd

from app.collectors.base import DataCollector


class CSVNewsCollector(DataCollector):
    columns = [
        "datetime",
        "source",
        "event_type",
        "title",
        "body",
        "actual",
        "forecast",
        "previous",
        "asset_hint",
    ]

    def __init__(self, path: Path) -> None:
        self.path = path

    def collect(self) -> pd.DataFrame:
        if not self.path.exists():
            raise FileNotFoundError(
                f"News CSV not found: {self.path}. Provide a CSV file before scoring news."
            )
        df = pd.read_csv(self.path)
        missing = set(self.columns) - set(df.columns)
        if missing:
            raise ValueError(f"News CSV missing columns: {sorted(missing)}")
        return df[self.columns].copy()
