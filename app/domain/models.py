from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.domain.enums import Direction


class PriceBar(BaseModel):
    model_config = ConfigDict(extra="forbid")

    datetime: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


class NewsEvent(BaseModel):
    model_config = ConfigDict(extra="allow")

    datetime: datetime
    source: str
    event_type: str
    title: str
    body: str = ""
    actual: str | float | None = None
    forecast: str | float | None = None
    previous: str | float | None = None
    asset_hint: str | None = None


class ScoredNewsEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    datetime: datetime
    source: str
    event_type: str
    title: str
    asset: str
    sentiment_score: float = Field(ge=-1, le=1)
    impact_score: float = Field(ge=0, le=1)
    confidence: float = Field(ge=0, le=1)
    direction: Direction
    reason: str
