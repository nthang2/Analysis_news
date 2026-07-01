import pandas as pd


class FeatureBuilder:
    feature_columns = ["sentiment_score", "impact_score", "confidence", "direction_num"]
    action_direction_map = {
        "long": 1,
        "buy": 1,
        "bullish": 1,
        "short": -1,
        "sell": -1,
        "bearish": -1,
        "none": 0,
        "hold": 0,
        "neutral": 0,
        "skip": 0,
        "": 0,
    }

    def build(self, prices: pd.DataFrame, scored_events: pd.DataFrame) -> pd.DataFrame:
        price_df = prices.copy()
        price_df["datetime"] = pd.to_datetime(price_df["datetime"]).dt.floor("min")
        price_df = price_df.sort_values("datetime")

        if scored_events.empty:
            for column in self.feature_columns:
                price_df[column] = 0.0 if column != "direction_num" else 0
            return price_df

        event_df = scored_events.copy()
        event_df["datetime"] = pd.to_datetime(event_df["datetime"]).dt.floor("min")
        event_df = self._normalize_event_features(event_df)
        event_df = (
            event_df.sort_values(["datetime", "impact_score"])
            .groupby("datetime", as_index=False)
            .tail(1)
        )

        merged = price_df.merge(
            event_df[["datetime", "sentiment_score", "impact_score", "confidence", "direction_num"]],
            on="datetime",
            how="left",
        )
        merged["sentiment_score"] = merged["sentiment_score"].fillna(0.0)
        merged["impact_score"] = merged["impact_score"].fillna(0.0)
        merged["confidence"] = merged["confidence"].fillna(0.0)
        merged["direction_num"] = merged["direction_num"].fillna(0).astype(int)
        return merged

    def _normalize_event_features(self, event_df: pd.DataFrame) -> pd.DataFrame:
        normalized = event_df.copy()
        if "impact_score" not in normalized.columns and "impact" in normalized.columns:
            normalized["impact_score"] = normalized["impact"]
        if "impact_score" not in normalized.columns:
            normalized["impact_score"] = 0.0

        if "sentiment_score" not in normalized.columns:
            normalized["sentiment_score"] = 0.0

        if "confidence" not in normalized.columns:
            normalized["confidence"] = 1.0

        if "action" in normalized.columns:
            normalized["direction_num"] = (
                normalized["action"]
                .fillna("")
                .astype(str)
                .str.strip()
                .str.lower()
                .map(self.action_direction_map)
                .fillna(0)
                .astype(int)
            )
        elif "direction" in normalized.columns:
            normalized["direction_num"] = normalized["direction"].map(
                {"bullish": 1, "bearish": -1, "neutral": 0}
            ).fillna(0)
        elif "direction_num" not in normalized.columns:
            normalized["direction_num"] = 0

        normalized["impact_score"] = pd.to_numeric(normalized["impact_score"], errors="coerce").fillna(0.0)
        normalized["sentiment_score"] = pd.to_numeric(
            normalized["sentiment_score"], errors="coerce"
        ).fillna(0.0)
        normalized["confidence"] = pd.to_numeric(normalized["confidence"], errors="coerce").fillna(1.0)
        return normalized
