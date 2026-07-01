from abc import ABC, abstractmethod

from app.domain.models import NewsEvent
from app.scoring.schemas import ScoredEventPayload


class NewsScorer(ABC):
    @abstractmethod
    def score(self, event: NewsEvent) -> ScoredEventPayload:
        raise NotImplementedError
