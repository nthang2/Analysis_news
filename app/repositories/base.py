from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd


class DataFrameRepository(ABC):
    @abstractmethod
    def load(self, path: Path) -> pd.DataFrame:
        raise NotImplementedError

    @abstractmethod
    def save(self, df: pd.DataFrame, path: Path) -> None:
        raise NotImplementedError
