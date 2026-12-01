import json
import re
from typing import Any, Dict, Iterable

from person_searcher.domain.models import FashionTermInference
from person_searcher.storage.knowledge_dictionary import KnowledgeDictionary


STOP_WORDS = {
    "사람",
    "인물",
    "찾아",
    "찾아줘",
    "입은",
    "입고",
    "있는",
    "보이는",
    "상의",
    "하의",
    "가방",
    "신발",
    "모자",
    "파란",
    "파란색",
    "검은",
    "검은색",
    "빨간",
    "흰",
    "회색",
    "남색",
    "팬츠",
    "바지",
    "티",
    "반팔",
}


class UnknownFashionTermDetector:
    """Extract likely OOD fashion terms using dictionary membership."""

    def __init__(self, known_terms: Iterable[str]) -> None:
        self.known_terms = {term.lower() for term in known_terms}

    def detect(self, query: str) -> list[str]:
        candidates = re.findall(
            r"[가-힣]{2,}|[A-Za-z][A-Za-z0-9_-]*",
            query,
        )
        normalized_candidates: list[str] = []
        compound_tails = {"팬츠", "바지", "티", "반바지"}
        for candidate in candidates:
            normalized = candidate.lower()
            if normalized in STOP_WORDS:
                continue
            for suffix in (
                "으로",
                "에서",
                "부터",
                "까지",
                "로",
                "을",
                "를",
                "은",
                "는",
                "이",
                "가",
                "와",
                "과",
                "에",
                "의",
                "만",
            ):
                if normalized.endswith(suffix) and len(normalized) > len(suffix):
                    normalized = normalized[: -len(suffix)]
                    break
            if normalized in STOP_WORDS:
                if normalized not in compound_tails:
                    continue
            if normalized in self.known_terms and normalized not in compound_tails:
                continue
            if normalized not in normalized_candidates:
                normalized_candidates.append(normalized)

        found: list[str] = []
        index = 0
        while index < len(normalized_candidates):
            term = normalized_candidates[index]
            if index + 1 < len(normalized_candidates):
                next_term = normalized_candidates[index + 1]
                combined = f"{term} {next_term}"
                # A compound term followed by a known lower garment alias
                # is represented as one unknown term.
                if next_term in compound_tails and term not in self.known_terms:
                    found.append(combined)
                    index += 2
                    continue
            found.append(term)
            index += 1
        return found


class OllamaFashionTermResolver:
    """Infer and validate one unknown fashion term through Ollama."""

    def __init__(
        self,
        dictionary: KnowledgeDictionary,
        *,
        model: str = "qwen2.5:7b",
        threshold: float = 0.9,
        client: Any = None,
    ) -> None:
        self.dictionary = dictionary
        self.model = model
        self.threshold = threshold
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            import ollama
            self._client = ollama
        return self._client

    def resolve(self, term: str) -> Dict[str, object]:
        resolved = self.dictionary.resolve(term)
        if resolved is not None:
            return {
                **resolved,
                "learning_status": "verified",
                "cache_hit": True,
            }

        prompt = (
            "Map the unknown Korean fashion term to one canonical clothing "
            "attribute. Return only the requested JSON schema. "
            "Do not guess when uncertain; use confidence below 0.9. "
            # Examples must not overlap with the evaluation terms; the old
            # examples (크롭톱, 버뮤다 팬츠, ...) leaked answers into the 6-term run.
            "Examples: "
            "데님 재킷 -> denim_jacket, outerwear, 0.97. "
            "조거 팬츠 -> jogger_pants, lower_body, 0.97. "
            "체크 셔츠 -> checked_shirt, upper_body, 0.96. "
            "에코백 -> canvas_tote_bag, bag, 0.95. "
            "Use lowercase snake_case canonical_name and the category "
            "suggested by the term. "
            f"Unknown term: {term}"
        )
        response = self.client.chat(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": prompt,
                },
                {
                    "role": "user",
                    "content": f"What does '{term}' mean in clothing search?",
                },
            ],
            format=FashionTermInference.model_json_schema(),
            options={"temperature": 0.0},
        )
        try:
            payload = json.loads(response.message.content)
            inference = FashionTermInference.model_validate(payload)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Ollama returned an invalid mapping for term: {term}"
            ) from exc
        # Compare whitespace-insensitively: "미니스커트" vs "미니 스커트" used
        # to zero the confidence and was counted as a false negative.
        if "".join(inference.term.lower().split()) != "".join(term.lower().split()):
            inference = FashionTermInference(
                term=term,
                canonical_name=inference.canonical_name,
                category=inference.category,
                confidence=0.0,
                aliases=inference.aliases,
            )
        canonical_name = (
            inference.canonical_name.strip()
            .lower()
            .replace("-", "_")
            .replace(" ", "_")
        )
        aliases = [
            alias.strip()
            for alias in inference.aliases
            if alias.strip()
        ]
        if (
            not canonical_name
            or canonical_name in {"top", "wear", "pants", "bottom", "clothes"}
            or canonical_name.startswith("_")
            or not re.fullmatch(r"[a-z][a-z0-9_]*", canonical_name)
        ):
            inference = FashionTermInference(
                term=term,
                canonical_name="unknown",
                category=inference.category,
                confidence=0.0,
                aliases=aliases,
            )
        else:
            inference = FashionTermInference(
                term=term,
                canonical_name=canonical_name,
                category=inference.category,
                confidence=inference.confidence,
                aliases=list(dict.fromkeys([term, *aliases]))
                if aliases
                else [term],
            )

        result = self.dictionary.add_inferred(
            inference,
            threshold=self.threshold,
        )
        result["cache_hit"] = False
        return result
