from abc import ABC, abstractmethod

import pandas as pd


class DataCollector(ABC):
    @abstractmethod
    def collect(self) -> pd.DataFrame:
        raise NotImplementedError
