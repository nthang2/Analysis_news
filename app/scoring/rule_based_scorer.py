from app.domain.enums import Direction
from app.domain.models import NewsEvent
from app.scoring.base import NewsScorer
from app.scoring.schemas import ScoredEventPayload


class RuleBasedScorer(NewsScorer):
    positive_words = ("beat", "beats", "strong", "higher growth", "dovish", "cut")
    negative_words = ("miss", "misses", "hot inflation", "hawkish", "recession", "weak")

    def __init__(self, default_asset: str = "BTCUSD") -> None:
        self.default_asset = default_asset

    def score(self, event: NewsEvent) -> ScoredEventPayload:
        text = f"{event.title} {event.body} {event.event_type}".lower()
        surprise_score = self._numeric_surprise(event.actual, event.forecast)
        lexical_score = self._lexical_score(text)
        sentiment = max(-1.0, min(1.0, surprise_score + lexical_score))
        impact = self._impact_score(event.event_type, abs(sentiment), text)

        if sentiment > 0.05:
            direction = Direction.BULLISH
        elif sentiment < -0.05:
            direction = Direction.BEARISH
        else:
            sentiment = 0.0
            direction = Direction.NEUTRAL

        return ScoredEventPayload(
            asset=event.asset_hint or self.default_asset,
            sentiment_score=round(sentiment, 4),
            impact_score=round(impact, 4),
            confidence=0.65 if impact >= 0.7 else 0.5,
            direction=direction,
            reason="Rule-based fallback score from surprise and event text.",
        )

    def _numeric_surprise(self, actual: str | float | None, forecast: str | float | None) -> float:
        try:
            if actual in (None, "") or forecast in (None, ""):
                return 0.0
            actual_value = float(str(actual).replace("%", ""))
            forecast_value = float(str(forecast).replace("%", ""))
        except ValueError:
            return 0.0
        if forecast_value == 0:
            return 0.0
        surprise = (actual_value - forecast_value) / abs(forecast_value)
        return max(-0.6, min(0.6, surprise))

    def _lexical_score(self, text: str) -> float:
        score = 0.0
        if any(word in text for word in self.positive_words):
            score += 0.35
        if any(word in text for word in self.negative_words):
            score -= 0.35
        return score

    def _impact_score(self, event_type: str, sentiment_abs: float, text: str) -> float:
        high_impact_types = {"cpi", "nfp", "fomc", "rate_decision", "jobs"}
        base = 0.75 if event_type.lower() in high_impact_types else 0.45
        if any(term in text for term in ("surprise", "unexpected", "shock")):
            base += 0.15
        return max(0.0, min(1.0, base + sentiment_abs * 0.2))
