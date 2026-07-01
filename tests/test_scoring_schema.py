from app.domain.enums import Direction
from app.scoring.schemas import ScoredEventPayload


def test_scored_event_payload_parses_valid_json() -> None:
    payload = ScoredEventPayload.model_validate(
        {
            "asset": "BTCUSD",
            "sentiment_score": 0.72,
            "impact_score": 0.88,
            "confidence": 0.81,
            "direction": "bullish",
            "reason": "Higher than forecast CPI surprise supports volatility.",
        }
    )

    assert payload.asset == "BTCUSD"
    assert payload.sentiment_score == 0.72
    assert payload.impact_score == 0.88
    assert payload.direction == Direction.BULLISH


def test_scored_event_payload_rejects_out_of_range_scores() -> None:
    try:
        ScoredEventPayload.model_validate(
            {
                "asset": "BTCUSD",
                "sentiment_score": 1.2,
                "impact_score": 0.5,
                "confidence": 0.5,
                "direction": "bullish",
                "reason": "invalid",
            }
        )
    except ValueError as exc:
        assert "sentiment_score" in str(exc)
    else:
        raise AssertionError("Expected validation error for sentiment_score")
