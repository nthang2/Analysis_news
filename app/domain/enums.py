from enum import Enum


class Direction(str, Enum):
    BULLISH = "bullish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"


class TradeSide(str, Enum):
    LONG = "long"
    SHORT = "short"


class EventType(str, Enum):
    CPI = "cpi"
    NFP = "nfp"
    FOMC = "fomc"
    GDP = "gdp"
    OTHER = "other"
