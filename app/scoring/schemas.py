from pydantic import BaseModel, ConfigDict, Field

from app.domain.enums import Direction


class ScoredEventPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", use_enum_values=False)

    asset: str
    sentiment_score: float = Field(ge=-1, le=1)
    impact_score: float = Field(ge=0, le=1)
    confidence: float = Field(ge=0, le=1)
    direction: Direction
    reason: str = Field(min_length=1, max_length=280)


SCORED_EVENT_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "asset": {"type": "string"},
        "sentiment_score": {"type": "number", "minimum": -1, "maximum": 1},
        "impact_score": {"type": "number", "minimum": 0, "maximum": 1},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "direction": {"type": "string", "enum": ["bullish", "bearish", "neutral"]},
        "reason": {"type": "string", "maxLength": 280},
    },
    "required": [
        "asset",
        "sentiment_score",
        "impact_score",
        "confidence",
        "direction",
        "reason",
    ],
    "additionalProperties": False,
}
