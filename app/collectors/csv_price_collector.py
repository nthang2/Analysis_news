from pathlib import Path

import pandas as pd

from app.collectors.base import DataCollector


class CSVPriceCollector(DataCollector):
    columns = ["datetime", "open", "high", "low", "close", "volume"]

    def __init__(self, path: Path) -> None:
        self.path = path

    def collect(self) -> pd.DataFrame:
        if not self.path.exists():
            raise FileNotFoundError(
                f"Price CSV not found: {self.path}. Run collect-prices or provide a CSV file."
            )
        df = pd.read_csv(self.path)
        missing = set(self.columns) - set(df.columns)
        if missing:
            raise ValueError(f"Price CSV missing columns: {sorted(missing)}")
        return df[self.columns].copy()
