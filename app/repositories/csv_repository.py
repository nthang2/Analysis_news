from pathlib import Path

import pandas as pd

from app.repositories.base import DataFrameRepository


class CSVRepository(DataFrameRepository):
    def load(self, path: Path) -> pd.DataFrame:
        if not path.exists():
            raise FileNotFoundError(path)
        return pd.read_csv(path)

    def save(self, df: pd.DataFrame, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
