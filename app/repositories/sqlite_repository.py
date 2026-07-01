import sqlite3
from pathlib import Path

import pandas as pd


class SQLiteRepository:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def save_table(self, df: pd.DataFrame, table_name: str) -> None:
        with sqlite3.connect(self.path) as conn:
            df.to_sql(table_name, conn, if_exists="replace", index=False)

    def load_table(self, table_name: str) -> pd.DataFrame:
        with sqlite3.connect(self.path) as conn:
            return pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
