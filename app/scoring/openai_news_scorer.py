import hashlib
import json
from pathlib import Path

from openai import OpenAI

from app.domain.models import NewsEvent
from app.scoring.base import NewsScorer
from app.scoring.prompts import SYSTEM_PROMPT, build_user_prompt
from app.scoring.schemas import SCORED_EVENT_JSON_SCHEMA, ScoredEventPayload


class OpenAINewsScorer(NewsScorer):
    def __init__(
        self,
        api_key: str,
        model: str,
        cache_path: Path,
    ) -> None:
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.cache_path = cache_path
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache = self._load_cache()

    def score(self, event: NewsEvent) -> ScoredEventPayload:
        event_hash = self._hash_event(event)
        if event_hash in self._cache:
            return ScoredEventPayload.model_validate(self._cache[event_hash])

        response = self.client.responses.create(
            model=self.model,
            input=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(event.model_dump_json())},
            ],
            text={
                "format": {
                    "type": "json_schema",
                    "name": "news_event_score",
                    "schema": SCORED_EVENT_JSON_SCHEMA,
                    "strict": True,
                }
            },
        )
        payload = ScoredEventPayload.model_validate(json.loads(response.output_text))
        self._cache[event_hash] = payload.model_dump(mode="json")
        self._save_cache()
        return payload

    def _hash_event(self, event: NewsEvent) -> str:
        raw = event.model_dump_json()
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _load_cache(self) -> dict[str, dict]:
        if not self.cache_path.exists():
            return {}
        with self.cache_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def _save_cache(self) -> None:
        with self.cache_path.open("w", encoding="utf-8") as handle:
            json.dump(self._cache, handle, indent=2)
